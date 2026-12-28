"""Unit-power interfering signals of several kinds.

日本語: LoRaのじゃまをする電波を、コンピュータの中で作るファイルです。
どれも平均の強さを1（とぎれる電波は、出ている間の強さを1）にそろえています。
"""

import numpy as np

from loratk.phy import LoRaParams, base_chirp_cycles

KINDS = {
    "tone": ("Steady tone", "ずっと鳴り続ける、一定の音"),
    "hop": ("488 bit/s narrowband, hops every 50 ms", "細い電波。0.05秒ごとに高さが変わる"),
    "fsk": ("50 kbit/s FSK, 4 ms bursts", "少し太い電波。0.004秒ずつ、とぎれとぎれに出る"),
    "pulse": ("0.2 ms noise pulses, one per ms", "一瞬だけの、パチパチという雑音"),
    "sf": ("LoRa with another spreading factor", "SFがちがう、別のLoRa"),
    "same": ("LoRa with the same spreading factor", "SFが同じ、別のLoRa"),
}


def _fsk(size, p, rate, deviation, rng):
    """Two-level FSK with smoothed transitions. / 日本語: 2つの高さを行き来する電波。"""
    sps = p.fs / rate
    bits = rng.choice([-1.0, 1.0], int(size / sps) + 2)
    level = bits[(np.arange(size) / sps + rng.uniform()).astype(int)]
    shape = np.hanning(max(3, int(sps)))
    return np.exp(2j * np.pi * deviation / p.fs * np.cumsum(np.convolve(level, shape / shape.sum(), "same")))


def interferer(kind, size, p, rng):
    """One interfering waveform. / 日本語: 種類を選んで、じゃまな電波を1つ作ります。"""
    t = np.arange(size) / p.fs
    shift = np.exp(2j * np.pi * (rng.uniform(-0.5, 0.5) * p.bw * t + rng.uniform()))
    if kind == "tone":
        return shift
    if kind == "hop":
        dwell, offset = int(0.05 * p.fs), rng.integers(int(0.05 * p.fs))
        centre = rng.uniform(-0.48, 0.48, size // dwell + 2) * p.bw
        path = np.cumsum(centre[(np.arange(size) + offset) // dwell]) / p.fs
        return _fsk(size, p, 488, 122, rng) * np.exp(2j * np.pi * path)
    if kind == "fsk":
        on, start, length = np.zeros(size), -int(rng.uniform(0, 0.008) * p.fs), int(0.004 * p.fs)
        while start < size:
            on[max(start, 0) : max(start + length, 0)] = 1
            start += length + int(rng.exponential(0.006) * p.fs)
        return _fsk(size, p, 50e3, 25e3, rng) * shift * on
    if kind == "pulse":
        on = np.zeros(size)
        for start in rng.integers(0, size, int(t[-1] / 1e-3)):
            on[start : start + int(2e-4 * p.fs)] = 1
        return on * (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / np.sqrt(2)
    if kind in ("sf", "same"):
        step = 0 if kind == "same" else (2 if p.sf < 11 else -2)
        q = LoRaParams(sf=p.sf + step, osr=p.osr)
        u = t * p.bw + rng.uniform(0, q.n)
        h = rng.integers(0, q.n, int(u[-1] // q.n) + 1)[(u // q.n).astype(int)]
        v = u % q.n
        cycles = base_chirp_cycles(v, q.n) + h * v / q.n - (v >= q.n - h) * (v - (q.n - h))
        return np.exp(2j * np.pi * (cycles + rng.uniform()))
    raise ValueError(f"unknown interferer {kind!r}")
