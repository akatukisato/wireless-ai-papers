"""UniChirp (IEEE SECON 2026): phase-coherent dual-peak LoRa demodulation.

Written from the paper's description. Where the paper leaves a choice open, the
choice made here is marked "Choice:" and listed in the README.

Phase model
-----------
Dechirping a symbol h at a sampling rate above BW gives two tones: bin h before
the frequency wrap and bin h - N after it. If the received chirp is late by tau
chips and the transmitter adds a phase jump phi0 at the wrap, then

    angle(X[h - N] / X[h]) = phi0 + 2*pi*tau

which is the paper's Eq. (7) up to the sign convention. A clock error makes tau
drift linearly from symbol to symbol, which is Eq. (11).

日本語
------
このプロジェクトの主役、UniChirpという受信機のファイルです。
雑音にうもれた電波から、送られてきた数字を読み取ります。

チャープを読み取ると、折り返しの前と後の2つの山に分かれて見えます。2つを足せば
大きくなって見つけやすくなります。ただし波のタイミング（位相）がそろっていないと、
足したときに消えてしまいます。そこで次の順に進めます。

1. synchronize: 先頭の合図を使って、周波数と時刻のずれを測る
2. front_end: ずれを直し、余計な雑音を減らし、2つの山を取り出す
3. predict_phase: 2つの山のタイミングのずれを予想する
4. fuse_...: 2つの山を足して、いちばん大きいところを答えにする

論文に書かれておらず、こちらで決めたところには「Choice:」と書いてあります。
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, firwin

from loratk.fixedpoint import fft_fixed, quantize
from loratk.phy import base_chirp_cycles

# Number of phases tried by fuse_search. / fuse_searchで試すタイミングの数
SEARCH_PHASES = 8


@dataclass
class Sync:
    """Result of the synchroniser. / 日本語: 測った「ずれ」をまとめたもの。"""

    cfo_bins: float  # frequency offset in bins / 周波数のずれ
    ppm: float  # clock error / 時計の狂い（100万分のいくつか）
    shift: int  # whole-chip window correction / 時刻のずれのうち、整数の部分
    tau_ref: float  # residual delay in chips at time t_ref / 残った細かい時刻のずれ
    t_ref: float  # chips from the packet start / そのずれを測った時刻

    def tau(self, t):
        """Residual delay in chips at time t (chips from the packet start).

        日本語: 時刻tでの細かいずれ。時計が狂っているので、少しずつ変わります。
        """
        return self.tau_ref - self.ppm * 1e-6 * (t - self.t_ref)


def _windows(r, starts, p, osr, guard):
    """Cut one symbol-long window at each start time (in chips).

    日本語: 長い信号から、チャープ1本分ずつ切り出します。
    """
    first = np.round((np.asarray(starts) + guard) * osr).astype(int)
    return r[first[:, None] + np.arange(p.n * osr)]


def _peak_bin(windows, reference, max_bin, pad=8):
    """Fractional tone frequency, in bins, from the summed power of the windows.

    日本語: 何本かのチャープの強さを足し合わせ、山のてっぺんの位置を細かく求めます。
    """
    size = windows.shape[-1] * pad
    span = int(np.ceil(max_bin * pad))
    power = np.zeros(2 * span + 1)
    idx = np.arange(-span, span + 1)
    for w in windows:
        power += np.abs(np.fft.fft(w * reference, size)[idx]) ** 2
    k = int(np.clip(np.argmax(power), 1, power.size - 2))
    # Parabola through the top three points. / 上の3点を通る山形の曲線から頂上を求める
    a, b, c = power[k - 1 : k + 2]
    denom = a - 2 * b + c
    return (idx[k] + (0.5 * (a - c) / denom if denom else 0.0)) / pad


def synchronize(r, p, guard=4, max_ppm=10.0, max_timing=2.0):
    """Estimate CFO, timing and clock error from the preamble and the down-chirps.

    Choice: the paper does not describe packet detection. The packet is assumed
    to be located to within `max_timing` chips. Up-chirps measure cfo - tau and
    down-chirps cfo + tau; the clock error follows from the CFO because both
    come from the same crystal.

    日本語: 先頭の合図を使って、周波数・時刻・時計のずれを測ります。
    上りチャープと下りチャープでは、時刻のずれの見え方が反対になります。
    2つを比べると、周波数のずれと時刻のずれを分けられます。
    パケットのだいたいの位置は、もう分かっているものとします。
    """
    n = p.n
    ref = np.exp(-2j * np.pi * base_chirp_cycles(np.arange(n * p.osr) / p.osr, n))
    reach = max_ppm * 1e-6 * p.fc * n / p.bw + max_timing + 1
    limit = int(np.ceil(max_timing))  # keeps a failed estimate inside the guard / 測り間違えても余白からはみ出さない
    n_down = int(p.sfd)
    ups = _windows(r, np.arange(p.n_preamble) * n, p, p.osr, guard)
    downs = _windows(r, p.sfd_start + np.arange(n_down) * n, p, p.osr, guard)
    up, down = _peak_bin(ups, ref, reach), _peak_bin(downs, ref.conj(), reach)
    t_up = p.n_preamble * n / 2
    t_down = p.sfd_start + n_down * n / 2
    cfo = (up + down) / 2
    for _ in range(2):  # refine for the drift between the two measurement times / 測った時刻の差の分を直す
        ppm = cfo * p.bw / n / p.fc * 1e6
        cfo = (up + down + ppm * 1e-6 * (t_down - t_up)) / 2
    tau = cfo - up
    shift = int(np.clip(np.round(tau), -limit, limit))
    return Sync(cfo, ppm, shift, tau - shift, t_up)


@dataclass
class Spectra:
    """Dechirped spectra of one packet, before any peak fusion.

    日本語: 足し合わせる前の「2つの山」と、合図から測ったタイミングのずれ。
    """

    first: np.ndarray  # [payload symbol, h]: tone before the wrap / 折り返す前の山
    second: np.ndarray  # [payload symbol, h]: tone after the wrap / 折り返した後の山
    pair_phase: np.ndarray  # phase between the two tones in each preamble window / 合図で測った2つの山のずれ
    pair_time: np.ndarray  # time of the wrap in those windows, in chips / それを測った時刻
    wrap_time: np.ndarray  # [payload symbol, h]: time of the wrap, in chips / データ部で折り返す時刻


def channel_filter(p, chips=16):
    """Linear-phase low-pass with its -6 dB point at the band edge.

    Choice: the paper gives no filter order. `chips` sets the impulse response
    length, so the cost per second does not depend on the spreading factor.

    日本語: LoRaが使う周波数だけを通し、外側の雑音を減らす「ふるい」を作ります。
    """
    return firwin(chips * p.osr + 1, p.bw / 2, fs=p.fs)


def front_end(r, p, sync, filtered=True, guard=4, decimate=True, bits=None, fft_bits=None, filter_chips=16):
    """Correct offsets, optionally filter, dechirp, and read out both tones.

    With `bits` set, the input samples, filter taps, chirp table and twiddles use
    that many bits; the FFT data path uses `fft_bits` (default: the same).

    日本語: 受信した信号の下ごしらえです。周波数のずれを直し、ふるいで雑音を
    減らし、チャープを打ち消して、2つの山を取り出します。bitsを指定すると、
    小さなチップの目の粗い計算をまねします。
    """
    n, osr = p.n, p.osr
    if bits:
        rms = np.sqrt(np.mean(np.abs(r) ** 2) / 2)
        r = quantize(r / (4 * rms), bits)  # ideal AGC: full scale at 4 sigma per rail / 音量をちょうどよく調整
    t = np.arange(r.size) / osr - guard
    # Undo the frequency offset. / 周波数のずれを直す
    r = r * np.exp(-2j * np.pi * sync.cfo_bins * t / n)
    if bits:
        r = quantize(r, bits)
    if filtered:
        h = channel_filter(p, filter_chips)
        if bits:
            peak = np.abs(h).max()
            h = quantize(h / peak, bits) * peak
        r = fftconvolve(r, h, mode="same")
        # Fewer samples suffice once the out-of-band noise is gone.
        # 外側の雑音が減ったので、記録を間引いて計算を軽くする
        if decimate and osr > 2:
            r, osr = r[:: osr // 2], 2
        if bits:
            # Block scaling after the filter restores the full input range.
            # ふるいで小さくなった信号の音量を、もう一度調整する
            r = quantize(r / (4 * np.sqrt(np.mean(np.abs(r) ** 2) / 2)), bits)

    k = np.arange(n * osr) / osr

    def spectrum(starts):
        """Both tones for windows at `starts`. / 日本語: 切り出した区間の2つの山。"""
        # The window delay moves the tone by -tau bins; undo it so that peaks land on bins.
        # 時刻がずれると山の位置もずれるので、目盛りの上に来るように戻す
        tau = sync.tau(starts + n / 2)
        ref = np.exp(-2j * np.pi * (base_chirp_cycles(k, n) - tau[:, None] * k / n))
        w = _windows(r, starts + sync.shift, p, osr, guard)
        if bits:
            y = fft_fixed(quantize(w * quantize(ref, bits), bits), fft_bits or bits, bits)
        else:
            y = np.fft.fft(w * ref) / (n * osr)
        return y[:, :n], y[:, -n:]

    # Choice: an aligned preamble chirp holds no wrap, so its two tones cannot be
    # compared. Windows moved by half a symbol straddle the chirp boundary, where
    # the frequency makes the same +BW/2 -> -BW/2 jump as inside a data symbol.
    # 位置の合った合図のチャープには折り返しがなく、2つの山を比べられない。
    # そこで半分ずらして、チャープとチャープの境目をまたぐところを見る
    starts = (np.arange(p.n_preamble - 1) + 0.5) * n
    a, b = spectrum(starts)
    phase = np.angle(b[:, n // 2] * a[:, n // 2].conj())

    # Payload windows. / ここからデータ部
    starts = p.payload_start + np.arange(p.n_payload) * n
    first, second = spectrum(starts)
    wrap = starts[:, None] + n - np.arange(n)
    return Spectra(first, second, phase, (np.arange(p.n_preamble - 1) + 1.0) * n, wrap)


def predict_phase(s, sync, mode="fit", max_ppm=10.0):
    """Phase between the two tones at each candidate wrap time.

    "fit": the paper's Eq. (12), an unwrapped straight-line fit over the preamble.
    "bounded": the same line, with the slope limited to what a crystal within
        `max_ppm` can cause. Choice: our reading of the paper's "slope
        continuity constraints", which it does not define.
    "clock": slope fixed by the clock error found from the CFO; only the
        intercept comes from the preamble phases. This is an extension.

    日本語: 2つの山のタイミングのずれが、データ部でどう変わるかを予想します。
    合図で測った点に直線を引き、それを先へ延ばす考え方です。
    fit: 論文の方法。点に合うように、自由に直線を引く。
    bounded: 時計の狂いとしてありえる範囲の傾きだけを使う。
    clock: 傾きを周波数のずれから計算する。こちらで追加した方法。
    """
    if mode == "fit":
        slope, intercept = np.polyfit(s.pair_time, np.unwrap(s.pair_phase), 1)
    elif mode in ("bounded", "clock"):
        ppm = np.linspace(-max_ppm, max_ppm, 81) if mode == "bounded" else np.array([sync.ppm])
        slopes = -2 * np.pi * ppm * 1e-6
        match = np.exp(1j * (s.pair_phase - slopes[:, None] * s.pair_time)).sum(axis=1)
        best = np.argmax(np.abs(match))
        slope, intercept = slopes[best], np.angle(match[best])
    else:
        raise ValueError(f"unknown phase mode {mode!r}")
    return intercept + slope * s.wrap_time


def fuse_coherent(s, phase):
    """Rotate the second tone back by `phase`, add, and pick the largest.

    日本語: タイミングをそろえてから2つの山を足し、いちばん大きい候補を答えにします。
    """
    return np.argmax(np.abs(s.first + s.second * np.exp(-1j * phase)), axis=1)


def fuse_plain(s):
    """Add the tones as they are. Equals the classic FFT receiver sampled at BW.

    日本語: 何も直さずに2つの山を足します。タイミングが合わないと消えてしまいます。
    """
    return np.argmax(np.abs(s.first + s.second), axis=1)


def fuse_magnitude(s):
    """Add the magnitudes, ignoring phase.

    日本語: タイミングは見ないで、山の高さだけを足します。
    """
    return np.argmax(np.abs(s.first) + np.abs(s.second), axis=1)


def fuse_search(s, phases=SEARCH_PHASES):
    """Try a grid of phases for every symbol and keep the strongest peak.

    日本語: タイミングを何通りも試して、山がいちばん高くなるものを使います。
    """
    grid = np.exp(-2j * np.pi * np.arange(phases) / phases)
    best = np.max([np.abs(s.first + s.second * g) for g in grid], axis=0)
    return np.argmax(best, axis=1)
