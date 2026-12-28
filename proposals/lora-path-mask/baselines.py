"""Simple versions of existing ways to fight interference, for comparison.

These follow published ideas but are our own short versions, not the authors'
code. Read the numbers as "this idea", not "that paper".

日本語: 比べるために用意した、すでにある考え方の受信機です。
論文を書いた人のプログラムではなく、考え方をまねて短く作ったものです。
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from loratk.phy import base_chirp_cycles


def notch(r, p, limit=3.0, guard=101):
    """Zero the strong bins of one FFT over the whole packet, and their neighbours.

    `limit` and `guard` were tuned in this notch's favour on separate random packets.

    日本語: パケット全体を高さごとに分け、強すぎる高さと、そのすぐ近くを丸ごと消します。
    消し方の設定は、この方法がいちばん良くなるように、別の電波で試して選びました。
    """
    spectrum = np.fft.fft(r)
    power = np.abs(spectrum) ** 2
    band = np.abs(np.fft.fftfreq(r.size)) * p.osr < 0.47
    floor = np.median(power[band]) / np.log(2)
    strong = uniform_filter1d(power, 9, mode="wrap") > limit * floor
    return np.fft.ifft(spectrum * ~maximum_filter1d(strong, guard, mode="wrap"))


def blank(r, p, limit=3.0):
    """Zero the moments whose short-term power is high (pulse blanking).

    `limit`, over the quieter quarter of the packet, was tuned like the notch.

    日本語: 急に強くなった時間を、丸ごと消します。境目も、この方法に有利に選びました。
    """
    power = uniform_filter1d(np.abs(r) ** 2, 16)
    return r * (power < limit * np.quantile(power, 0.25))


def ideal_time(r, p, interference, noise):
    """Best weighting in time, told the true interference power at each moment.

    An optimistic stand-in for methods that keep the clean moments of a symbol.

    日本語: じゃまの本当の強さを「答え」として教えてもらい、時間ごとに弱めます。
    「きれいな時間だけを使う」方法が、うまくいった場合の目安です。
    """
    return r / (1 + uniform_filter1d(np.abs(interference) ** 2, 8) / noise)


def cancel_sf(r, p, sf):
    """Rebuild and subtract a LoRa interferer whose spreading factor is known.

    Follows Zhang et al. (arXiv 2204.06803): cut each interferer symbol length into
    d segments, take the strongest tone of each dechirped segment, subtract it.
    Tone frequencies are interpolated between FFT bins, and d may grow until a
    segment has four samples. Yields the result of every d; the experiment keeps
    the d with the fewest symbol errors per packet, which no real receiver can do.

    日本語: じゃまなLoRaのSFを教えてもらい、その電波をまねして作り、引き算します。
    チャープを短く分けて、それぞれのいちばん強い音を引きます。分け方を変えた結果を
    全部返します。実験では、間違いがいちばん少なかった分け方を、答えを見て選びます。
    本物の受信機にはできないことなので、この方法にとても有利な比べ方です。
    """
    n = 2**sf
    size = n * p.osr
    x = np.concatenate([r, np.zeros(-r.size % size)])
    u = np.arange(x.size) / p.osr % n
    down = np.exp(-2j * np.pi * base_chirp_cycles(u, n))
    length = size
    while length >= 4:
        w = (x * down).reshape(-1, length)
        pad = max(size, 4 * length)
        height = np.abs(np.fft.fft(w, pad))
        top, i = height.argmax(axis=1), np.arange(len(w))
        a, b, c = height[i, top - 1], height[i, top], height[i, (top + 1) % pad]
        bend = a - 2 * b + c
        # Top of the parabola through three bins. / 3点を通る山形の頂上
        offset = np.divide(0.5 * (a - c), bend, out=np.zeros(len(w)), where=bend != 0)
        tone = np.exp(2j * np.pi * ((top + offset) / pad)[:, None] * np.arange(length))
        rest = w - np.mean(w * tone.conj(), axis=1, keepdims=True) * tone
        yield (rest.reshape(-1) * down.conj())[: r.size]
        length //= 2
