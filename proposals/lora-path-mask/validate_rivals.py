"""Check our simulation and comparison methods against published results.

Writes results/validation.json. Each part repeats the conditions of one paper:

narrowband: Table II of arXiv 2512.01088, the strongest 600 Hz GMSK or white
    interference that causes no error in 10,000 symbols of a plain receiver.
cancel: Figs. 7 and 8 of Zhang et al., arXiv 2204.06803. Their steps are followed
    literally here: chip-rate samples, one peak per segment, zero padding to
    the interferer's symbol length, the d they state, ideal synchronisation.
clean_part: Sun et al. (PSR), arXiv 2109.03488, failures against the share of a
    symbol that is free of a strong wideband burst.

日本語: こちらで作った実験と「比べる相手」が、元の論文の結果と合うかを確かめるファイルです。
論文と同じ条件をコンピュータの中で作り、同じ数字になるかを調べます。
結果は results/validation.json に保存します。

    python validate_rivals.py   (about 1 minute on 4 cores / 4コアで約1分)
"""

import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.ndimage import maximum_filter1d

from interferers import _fsk
from loratk.phy import LoRaParams

HERE = Path(__file__).parent
# Fitted alpha, beta, gamma and R_T - N0 - 1 from Tables I and II (N0 = -117 dBm).
# 論文の表1と表2の数字
PUBLISHED = {
    ("gmsk", 7): (1.08, 11.36, -13.81, -7), ("gmsk", 9): (1.04, 18.19, -16.05, -13),
    ("white", 7): (1.03, 6.11, -7.68, -7), ("white", 9): (0.99, 12.35, -13.10, -13),
}


def chirp(v, n):
    """Chip-rate up-chirp. / 日本語: 1チップに1回だけ記録したチャープ。"""
    return np.exp(2j * np.pi * (v * v / (2 * n) - v / 2))


def noise(shape, snr_db, rng):
    """White noise for a unit-power signal. / 日本語: 雑音を作ります。"""
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return z * np.sqrt(10 ** (-snr_db / 10) / 2)


def symbols(count, n, rng):
    """Random symbols and their chirps, one per row. / 日本語: 数字と、そのチャープ。"""
    s, v = rng.integers(0, n, count), np.arange(n)
    return s, chirp(v, n) * np.exp(2j * np.pi * s[:, None] * v / n)


def plain(y):
    """Classic receiver: dechirp, FFT, largest bin. / 日本語: 昔からの読み取り方。"""
    n = y.shape[1]
    return np.abs(np.fft.fft(y * chirp(np.arange(n), n).conj())).argmax(axis=1)


def narrowband(kind, sf, snr_db):
    """Largest interference-to-noise ratio (0.5 dB steps) without any error.

    日本語: 1万個の数字を1つも間違えない、いちばん強いじゃまの強さを探します。
    """
    rng = np.random.default_rng([1, sf, len(kind)])
    n = 2**sf
    count = 10_000
    s, x = symbols(count, n, rng)
    clean = x + noise(x.shape, snr_db, rng)
    if kind == "white":
        j = noise(x.shape, 0, rng)
    else:
        p = LoRaParams(sf=sf, osr=1)
        shift = np.exp(2j * np.pi * (rng.uniform(-0.5, 0.5, (count, 1)) * np.arange(n) + rng.uniform(size=(count, 1))))
        j = _fsk(count * n, p, 488, 122, rng).reshape(count, n) * shift
    a, b, c, start = PUBLISHED[kind, sf]
    paper = a * snr_db + b + c / (snr_db - start)
    ours = None
    for inr in np.arange(round(paper) - 8, round(paper) + 8, 0.5):
        if np.any(plain(clean + j * 10 ** ((inr - snr_db) / 20)) != s):
            break
        ours = float(inr)
    return {"kind": kind, "sf": sf, "snr_db": snr_db, "paper_inr_db": round(paper, 1), "our_inr_db": ours}


def cancel(sf, other, sir_db, snr_db, d, count=2048):
    """Zhang et al., step by step. / 日本語: 引き算の方法を、論文の手順どおりに行います。"""
    rng = np.random.default_rng([2, sf, other])
    n, m = 2**sf, 2**other
    s, x = symbols(count, n, rng)
    t = np.arange(count * n)
    u = t + rng.integers(0, m)
    h = rng.integers(0, m, u[-1] // m + 1)[u // m]
    # Interferer with random timing, symbols and frequency offset. / 時刻も高さもずれた、別のLoRa
    j = chirp(u % m, m) * np.exp(2j * np.pi * (h * (u % m) + rng.integers(-m // 4, m // 4) * t) / m)
    clean = (x + noise(x.shape, snr_db, rng)).reshape(-1)
    y = clean + j * 10 ** (-sir_db / 20)
    down = chirp(t % m, m).conj()
    w = (y * down).reshape(-1, m // d)
    spectrum = np.fft.fft(w, m)
    top = np.abs(spectrum).argmax(axis=1)
    height = spectrum[np.arange(len(top)), top] / w.shape[1]
    copy = height[:, None] * np.exp(2j * np.pi * top[:, None] * np.arange(w.shape[1]) / m)
    rows = {"no_interference": clean, "plain": y, "cancelled": y - copy.reshape(-1) * down.conj()}
    out = {k: float(np.mean(plain(v.reshape(count, n)) != s)) for k, v in rows.items()}
    return {"sf": sf, "other_sf": other, "sir_db": sir_db, "snr_db": snr_db, "d": d, **out}


def clean_part(sf, share, count=300, snr_db=-10.0, inr_db=20.0, need=0.3):
    """Recovery from the clean chips found with six STFT windows, after PSR.

    Slots are ranked by the paper's peak-to-sum ratio of the max-pooled spectrum
    until a share `need` of the chips is kept. Two choices are ours: `need`, for
    which the paper gives no value, and leaving out the paper's division by the
    window length (its Eq. 6), which here always favoured the shortest, noisiest
    windows and then failed even with 60 % clean chips.

    日本語: 数字1つの電波の一部だけがきれいなとき、その部分を見つけて読めるか。
    どれだけ集めれば十分かは、論文に値がないので、こちらで決めました。また、論文の
    「窓の長さで割る」計算は省きました。ここでは短い窓ばかり選ばれ、失敗したからです。
    """
    rng = np.random.default_rng([3, sf, round(share * 100)])
    n = 2**sf
    s, x = symbols(count, n, rng)
    y = x + noise(x.shape, snr_db, rng)
    clean = np.ones(y.shape, bool)
    hit = round((1 - share) * n)
    for row, good in zip(y, clean):
        at = rng.integers(0, n - hit + 1)
        row[at : at + hit] += noise(hit, snr_db - inr_db, rng)
        good[at : at + hit] = False
    w = y * chirp(np.arange(n), n).conj()
    found = np.zeros(y.shape, bool)
    for row, keep in zip(w, found):
        slots = []
        for size in (n // 4 >> k for k in range(6)):
            starts = np.arange(0, n - size + 1, max(size // 4, 1))
            z = np.abs(np.fft.fft(row[starts[:, None] + np.arange(size)] * np.hanning(size + 1)[:-1], n))
            pooled = maximum_filter1d(z, 2 * n // size + 1, axis=1, mode="wrap")
            slots += [(q, a, size) for q, a in zip(pooled.max(axis=1) / pooled.sum(axis=1), starts)]
        for _, a, size in sorted(slots, reverse=True):
            keep[a : a + size] = True
            if keep.mean() >= need:
                break
    out = {
        k: float(np.mean(np.abs(np.fft.fft(w * m)).argmax(axis=1) != s))
        for k, m in (("plain", 1), ("selected", found), ("told_clean_part", clean))
    }
    return {"sf": sf, "clean_share": share, **out}


def call(task):
    """Run one check. / 日本語: 確認を1つ行います。"""
    return task[0].__name__, task[0](*task[1:])


def main():
    """Run all checks. / 日本語: 全部の確認を行い、保存します。"""
    tasks = [(narrowband, k, sf, snr) for k, sf in PUBLISHED for snr in (0.0, 10.0)]
    tasks += [(cancel, 9, 7, -10, snr, 2) for snr in range(-20, -9, 2)]
    tasks += [(cancel, 9, 7, -20, snr, 16) for snr in range(-20, -9, 2)]
    tasks += [(cancel, 9, 7, -20, 60, d) for d in (1, 8)] + [(cancel, 8, 10, -20, 60, d) for d in (1, 64)]
    tasks += [(clean_part, sf, c) for sf in (10, 12) for c in (0.1, 0.2, 0.4, 0.6, 0.8)]
    results = {}
    with Pool() as pool:
        for name, row in pool.imap(call, tasks):
            results.setdefault(name, []).append(row)
            print(name, row, flush=True)
    (HERE / "results" / "validation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
