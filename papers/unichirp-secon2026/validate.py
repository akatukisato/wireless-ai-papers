"""Check our results against the paper's numbers and write results/validation.json.

Three questions, each answered by calculation:

1. claims:  Which SNR definition can the paper's numbers have? A gain of x points
   at some SNR is only possible if the best receiver allowed by theory reads at
   least x % there. (No simulation of ours is involved.)
2. gains:   At the paper's operating points, how much do our own steps gain?
3. factors: Which condition moves the 90 % point, and by how much? One condition is
   changed at a time.

日本語: 「論文の結果」と「こちらの結果」がちがう理由を調べるファイルです。
1. claims:  論文の「強さ（SNR）」は、どういう決め方の数字なのか。理論の限界を使って、
   ありえない決め方を見つけます。
2. gains:   論文と同じ強さのところで、こちらの工夫はどれだけ正解をふやすのか。
3. factors: 条件を1つだけ変えると、90%読める強さがどれだけ動くのか。

    python validate.py  (about 2 minutes on 4 cores / 4コアで約2分)
"""

import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import unichirp as uc
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import noncoherent_ser, snr_at_ser

HERE = Path(__file__).parent
FS = 1e6  # the paper's sampling rate / 論文が信号を記録する速さ
MAX_PPM = 10.0

# Numbers quoted from the authors' slides: SF, BW, SNR as printed, gain in points of accuracy.
# 著者のスライドの数字：SF、周波数の幅、書かれているSNR、正解が何ポイントふえたか
CLAIMS = [
    ("prior_and_filter", 7, 125e3, -20, 18.8 + 22.2),
    ("best_vs_baselines", 7, 125e3, -20, 35.2),
    ("sf8", 8, 125e3, -30, 6.0),
    ("sf10", 10, 125e3, -30, 5.2),
    ("bw125", 10, 125e3, -30, 11.2),
    ("bw250", 10, 250e3, -30, 4.0),
    ("bw500", 10, 500e3, -30, 2.8),
]

# One change each, relative to "base". / 「base」から1つだけ変えた条件
FACTORS = {
    "base": {},
    "payload_60": {"n_payload": 60},
    "preamble_6": {"n_preamble": 6},
    "whole_bins": {"whole_bins": True},
    "filter_4": {"filter_chips": 4},
    "filter_2": {"filter_chips": 2},
    "filter_1": {"filter_chips": 1},
    "echo": {"echo": True},
    # Several at once: one example of a plausible receiver, not a fit to the paper.
    # いくつかを同時に変えた例。論文の数字に合わせこんだものではない
    "mixed": {"n_payload": 60, "filter_chips": 2, "echo": True},
}
METHODS = ("plain", "magnitude", "search", "fit", "bounded", "clock")


def to_in_band(snr_db, bw):
    """SNR over the full sampled band -> SNR inside BW.

    日本語: 「記録した幅ぜんぶの雑音」で決めたSNRを、「LoRaが使う幅の雑音」で決めたSNRに直します。
    """
    return snr_db + 10 * np.log10(FS / bw)


def decide(s, sync, method):
    """Decide with one method. / 日本語: 1つの方法で読み取ります。"""
    if method == "plain":
        return uc.fuse_plain(s)
    if method == "magnitude":
        return uc.fuse_magnitude(s)
    if method == "search":
        return uc.fuse_search(s)
    return uc.fuse_coherent(s, uc.predict_phase(s, sync, method))


def simulate(job):
    """Count wrong symbols and packets with any wrong symbol.

    日本語: パケットを何個か送り、まちがえた数字の数と、1つでもまちがえたパケットの数を数えます。
    """
    sf, bw, snr_db, change, packets, seed = job
    change = dict(change)
    whole_bins = change.pop("whole_bins", False)
    filter_chips = change.pop("filter_chips", 16)
    echo = change.pop("echo", False)
    p = LoRaParams(sf=sf, bw=bw, osr=round(FS / bw), **change)
    rng = np.random.default_rng(seed)
    keys = [f"{m}{f}" for m in METHODS for f in ("", "_raw")]
    symbols_wrong, packets_wrong = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    for _ in range(packets):
        imp = Impairments(rng.uniform(-2, 2), rng.uniform(-MAX_PPM, MAX_PPM), rng.uniform(0, 2 * np.pi))
        symbols = rng.integers(0, p.n, p.n_payload)
        x = modulate(symbols, p, imp)
        if echo:  # 2 us late, 3 dB weaker, same total power / 2マイクロ秒おくれのはね返り。全体の強さは同じ
            late = np.concatenate([np.zeros(2), x[:-2]])
            x = x + 10 ** (-3 / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi)) * late
            x = x / np.sqrt(np.mean(np.abs(x[x != 0]) ** 2))
        r = awgn(x, snr_db, p, rng)
        sync = uc.synchronize(r, p, max_ppm=MAX_PPM)
        if whole_bins:  # correct offsets only to whole bins and chips / ずれを目盛り1つ分の粗さでしか直さない
            sync = uc.Sync(float(np.round(sync.cfo_bins)), sync.ppm, sync.shift, 0.0, sync.t_ref)
        for filtered in (True, False):
            s = uc.front_end(r, p, sync, filtered=filtered, filter_chips=filter_chips)
            for m in METHODS:
                wrong = np.sum(decide(s, sync, m) != symbols)
                key = m if filtered else f"{m}_raw"
                symbols_wrong[key] += int(wrong)
                packets_wrong[key] += int(wrong > 0)
    return symbols_wrong, packets_wrong


def crossing(snrs, error, target):
    """SNR where the error falls to `target`, on a log scale. None if never.

    日本語: まちがいがtargetまで減る強さを、点と点の間をつないで求めます。
    """
    e = np.log(np.maximum(error, 1e-6))
    for i in range(len(e) - 1):
        if e[i] > np.log(target) >= e[i + 1]:
            return float(snrs[i] + (snrs[i + 1] - snrs[i]) * (e[i] - np.log(target)) / (e[i] - e[i + 1]))
    return None


def check_claims():
    """Best accuracy allowed by theory, under both SNR definitions.

    日本語: 2通りの決め方で、「これ以上は無理」という正解の割合を計算し、論文の数字と比べます。
    """
    rows = []
    for name, sf, bw, snr, gain in CLAIMS:
        in_band = 100 * (1 - noncoherent_ser(snr, sf))
        full_band = 100 * (1 - noncoherent_ser(to_in_band(snr, bw), sf))
        rows.append({"claim": name, "sf": sf, "bw_khz": bw / 1e3, "snr_db": snr, "gain_points": gain,
                     "limit_if_in_band": float(in_band), "limit_if_full_band": float(full_band)})
    return rows


def noise_removed():
    """Noise power removed from the waveform by the channel filter, in dB.

    This is the 9 dB of the paper's formula. The gain in the final decision is
    smaller, because dechirping and the FFT already ignore part of that noise.

    日本語: ふるいが、波そのものから取りのぞく雑音の量です。論文の式の9 dBにあたります。
    数字を当てる力は、ここまでは良くなりません。ふるいがなくても、読み取りの計算が
    雑音の一部をもともと無視しているからです。
    """
    p = LoRaParams()
    return {str(c): float(-10 * np.log10(np.sum(uc.channel_filter(p, c) ** 2))) for c in (1, 2, 4, 16)}


def main():
    """Run all three checks. / 日本語: 3つの調べものを、まとめて行います。"""
    chunk = 20
    points = sorted({(sf, bw, float(to_in_band(snr, bw))) for _, sf, bw, snr, _ in CLAIMS})
    snrs = np.arange(-12.0, -2.9, 0.75)
    jobs, owner = [], []

    def add(key, sf, bw, snr, change, packets):
        for k in range(packets // chunk):
            jobs.append((sf, bw, snr, change, chunk, [len(owner), 2026, k]))
            owner.append(key)

    for i, (sf, bw, snr) in enumerate(points):
        add(("point", i), sf, bw, snr, {}, {7: 600, 8: 600, 10: 400}[sf])
    for name, change in FACTORS.items():
        for i, snr in enumerate(snrs):
            add((name, i), 7, 125e3, float(snr), change, 300)
        add((name, "at_-20"), 7, 125e3, float(to_in_band(-20, 125e3)), change, 400)
    total = {}
    with Pool() as pool:
        for key, (sym, pkt) in zip(owner, pool.imap(simulate, jobs)):
            entry = total.setdefault(key, [dict.fromkeys(sym, 0), dict.fromkeys(pkt, 0), 0])
            for m in sym:
                entry[0][m] += sym[m]
                entry[1][m] += pkt[m]
            entry[2] += chunk

    gains = []
    for i, (sf, bw, snr) in enumerate(points):
        sym, _, n = total["point", i]
        gains.append({"sf": sf, "bw_khz": bw / 1e3, "in_band_snr_db": snr,
                      "full_band_snr_db": float(snr - to_in_band(0, bw)),
                      "limit": float(100 * (1 - noncoherent_ser(snr, sf))),
                      "accuracy": {m: 100 * (1 - e / n / LoRaParams().n_payload) for m, e in sym.items()}})
    factors = {}
    offset = to_in_band(0, 125e3)
    for name, change in FACTORS.items():
        n_payload = change.get("n_payload", LoRaParams().n_payload)
        cells = [total[name, i] for i in range(len(snrs))]
        factors[name] = {}
        for m in cells[0][0]:
            ser = [c[0][m] / c[2] / n_payload for c in cells]
            per = [c[1][m] / c[2] for c in cells]
            at = [crossing(snrs, e, 0.1) for e in (ser, per)]
            factors[name][m] = {"symbol_90": None if at[0] is None else float(at[0] - offset),
                                "packet_90": None if at[1] is None else float(at[1] - offset),
                                "accuracy_at_-20": 100 * (1 - total[name, "at_-20"][0][m] / total[name, "at_-20"][2] / n_payload)}
    result = {"claims": check_claims(), "filter_noise_db": noise_removed(), "gains": gains, "factors": factors,
              "limit_symbol_90": float(snr_at_ser(7) - offset),
              "note": "factors: SNR over the full 1 MHz, SF7, BW 125 kHz"}
    (HERE / "results" / "validation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    for c in result["claims"]:
        print(f"{c['claim']:18s} gain {c['gain_points']:5.1f}  limit in-band {c['limit_if_in_band']:5.1f}  full-band {c['limit_if_full_band']:5.1f}")
    for g in gains:
        print(f"SF{g['sf']} {g['bw_khz']:.0f}k {g['full_band_snr_db']:.1f}: limit {g['limit']:.1f} ",
              {m: round(v, 1) for m, v in g["accuracy"].items()})
    print("noise removed by the filter (dB)", result["filter_noise_db"])
    for name, f in factors.items():
        print(name, {m: tuple(None if x is None else round(x, 1) for x in v.values()) for m, v in f.items()})


if __name__ == "__main__":
    main()
