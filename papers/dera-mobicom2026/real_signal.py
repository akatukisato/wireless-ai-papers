"""Test the receivers on a real LoRa recording published with NELoRa.

The recording (two SF12 packets, 125 kHz, 1 MHz sampling, 470 MHz band) is the file
symbol_generation/input/pt2 of https://github.com/hanqingguo/NELoRa-Sensys. That
repository states no licence, so the file is not included here; only numbers
measured from it are stored.

1. measure(): how the phase between the two tones really behaves.
2. add_noise(): the same packets with extra noise, decoded by every receiver. Symbols
   are read once from the clean recording and used as the correct answers.

日本語: NELoRaの研究者が公開している「本物のLoRa機器の電波の記録」で試すファイルです。
記録そのものは、使ってよいルールが書かれていないので、ここには入れていません。
次の順に使います。

    git clone https://github.com/hanqingguo/NELoRa-Sensys
    python real_signal.py NELoRa-Sensys/symbol_generation/input/pt2

1. 折り返すとき、本物の機械は波のタイミングをとばすのかを測る。
2. 記録に雑音を足して、どの受信機がいちばん読めるかを比べる。
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from dera import uc
from loratk.phy import LoRaParams, base_chirp_cycles
from loratk.theory import noncoherent_ser, snr_at_ser
from compare import METHODS, crossing, decode

HERE = Path(__file__).parent
# The payload of this device starts one chip earlier than 2.25 symbols after the sync
# word. With that, all payload values are multiples of four (low data rate mode) and
# the phase moves smoothly from symbol to symbol; without it, neither is true.
# この機械のデータ部は、決まりの位置より1チップ早く始まる。そう考えると、数字が全部
# 4の倍数になり、波の位置もチャープからチャープへなめらかにつながる
P = LoRaParams(sf=12, fc=470e6, n_payload=38, sync_word=(24, 32), sfd=2.25 - 1 / 4096)
GUARD = 4
# Rough packet starts in the recording, in samples. / 記録の中で、パケットが始まるだいたいの場所
STARTS = (174080, 3151872)


def to_grid(values):
    """Nearest multiple of four: at SF12 the payload uses only the values 0, 4, 8, ...

    日本語: SF12のデータ部は、0、4、8…という4つおきの数字だけを使う決まりです。
    1つや2つのずれは、いちばん近い4の倍数に直せます。どの受信機にも使います。
    """
    return (values + 2) // 4 * 4 % P.n


def load(path):
    """Cut the packets out and read their symbols. / 日本語: パケットを切り出し、正解を読みます。"""
    x = np.fromfile(path, np.complex64).astype(complex)
    packets = []
    for start in STARTS:
        def cut(at):
            return x[at - GUARD * P.osr : at + (P.n_chips + GUARD) * P.osr]

        start += uc.synchronize(cut(start), P, max_ppm=150, max_timing=400).shift * P.osr
        r = cut(start)
        s = uc.front_end(r, P, uc.synchronize(r, P))
        symbols = to_grid(uc.fuse_magnitude(s))
        packets.append((r, symbols))
    return packets


def measure(r, symbols):
    """Phase between the tones and frequency error, symbol by symbol, at high SNR.

    日本語: 1本ずつ、2つの山のタイミングのずれと、周波数の動きを測ります。
    折り返しの前と後を別々に調べ、折り返した瞬間のタイミングを比べます。
    """
    sync = uc.synchronize(r, P)
    n, k = P.n, np.arange(P.n * P.osr) / P.osr
    base = np.exp(-2j * np.pi * base_chirp_cycles(k, n))
    trial = np.linspace(-2, 2, 1601)  # bins / 試す周波数のずれ
    freq, phase = [], []
    for i, h in enumerate(symbols):
        start = P.payload_start + i * n
        at = (start + GUARD) * P.osr
        w = r[at : at + k.size] * base * np.exp(-2j * np.pi * sync.cfo_bins * (start + k) / n)
        late, wrap = k >= n - h, n - h
        w = w * np.exp(-2j * np.pi * (h * k / n - late * (k - wrap)))
        sums = []
        for part in (~late, late):
            size = max(1, part.sum() // 64)
            m = part.sum() // size * size
            z = w[part][:m].reshape(-1, size).sum(axis=1)
            t = k[part][:m].reshape(-1, size).mean(axis=1) - wrap
            sums.append(np.exp(-2j * np.pi * np.outer(trial, t) / n) @ z)
        best = np.argmax(np.abs(sums[0]) + np.abs(sums[1]))
        freq.append(trial[best])
        phase.append(np.angle(sums[1][best] / sums[0][best]))
    t = P.payload_start + np.arange(P.n_payload) * n + n - symbols
    usable = np.minimum(symbols, n - symbols) > 300  # both tones long enough / 両方の山が十分に長いもの
    line = np.polyfit(t[usable], np.unwrap(np.array(phase)[usable]), 1)
    # The line extended to the packet start is phi0 + 2*pi*tau there.
    # 直線をパケットの始まりまで延ばした値から、時刻のずれの分を引くと、飛びの大きさになる
    jump = np.angle(np.exp(1j * (line[1] - 2 * np.pi * sync.tau(0.0))))
    slope = np.polyfit(np.arange(P.n_payload)[usable], np.array(freq)[usable], 1)[0]
    unwrapped = np.unwrap(np.array(phase)[usable])
    return {
        "cfo_hz": float(sync.cfo_bins * P.bw / n),
        "clock_ppm_from_cfo": float(sync.ppm),
        "clock_ppm_from_phase": float(-line[0] / (2 * np.pi) * 1e6),
        "jump_deg": float(np.degrees(jump)),
        "scatter_deg": float(np.degrees(np.std(unwrapped - np.polyval(line, t[usable])))),
        "drift_hz_per_s": float(slope * P.bw / n / (n / P.bw)),
        "wrap_time_s": (t[usable] / P.bw).round(5).tolist(),
        "phase_deg": np.degrees(unwrapped).round(2).tolist(),
    }


def noisy(job):
    """Decode one packet with fresh noise. / 日本語: 雑音を足して、全部の方法で読みます。"""
    index, snr_db, seed = job
    r, symbols, power = PACKETS[index]
    rng = np.random.default_rng([seed, index, round(-snr_db * 100)])
    sigma = np.sqrt(power * P.osr * 10 ** (-snr_db / 10) / 2)
    out = decode(r + sigma * (rng.standard_normal(r.size) + 1j * rng.standard_normal(r.size)), P)
    return {m: int(np.sum(to_grid(d) != symbols)) for m, d in out.items()}


def main():
    """Measure, then decode with noise. / 日本語: 測ってから、雑音を足して比べます。"""
    global PACKETS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="path to pt2 / 記録ファイルの場所")
    ap.add_argument("--trials", type=int, default=40, help="noise draws per packet and SNR / 雑音を何回変えるか")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "real_signal.json")
    args = ap.parse_args()
    PACKETS, measured = [], []
    for r, symbols in load(args.recording):
        measured.append(measure(r, symbols))
        print({k: round(v, 2) for k, v in measured[-1].items() if not isinstance(v, list)}, flush=True)
        s = uc.front_end(r, P, uc.synchronize(r, P))
        i = np.arange(P.n_payload)
        # Signal power from the two peak heights. / 2つの山の高さから、信号の強さを求める
        power = np.median(np.abs(s.first[i, symbols]) + np.abs(s.second[i, symbols])) ** 2
        PACKETS.append((r, symbols, power))
    snrs = snr_at_ser(12) + np.arange(-1, 4.6, 0.5)
    jobs = [(i, s, t) for s in snrs for i in range(len(PACKETS)) for t in range(args.trials)]
    errors = {m: np.zeros(snrs.size) for m in METHODS}
    with Pool() as pool:
        for (_, s, _), e in zip(jobs, pool.imap(noisy, jobs)):
            for m in METHODS:
                errors[m][np.argmin(abs(snrs - s))] += e[m] / (len(PACKETS) * args.trials * P.n_payload)
    result = {
        "source": "https://github.com/hanqingguo/NELoRa-Sensys symbol_generation/input/pt2",
        "measured": measured, "trials": args.trials, "snr_db": snrs.tolist(),
        "bound": [float(noncoherent_ser(s, 12)) for s in snrs],
        "ser": {m: e.round(6).tolist() for m, e in errors.items()},
        "ser_threshold": {m: crossing(snrs, e, 0.1) for m, e in errors.items()},
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("limit", round(float(snr_at_ser(12)), 2), result["ser_threshold"])


if __name__ == "__main__":
    main()
