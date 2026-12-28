"""Compare DeRa with the UniChirp receivers on identical packets; write results/results.json.

Every packet draws its own clock error (up to 10 ppm), timing offset (up to 2 chips),
payload and noise. The one thing DeRa and UniChirp assume differently is the phase jump
at the frequency wrap, so each experiment says which kind of transmitter it uses.

日本語: DeRaと青などの受信機に、まったく同じ電波を渡して比べる実験です。
ずれと雑音は、パケットごとにくじ引きで変えます。DeRaと青で考え方がちがうのは
「折り返しで波のタイミングがとぶかどうか」なので、送る機械を3種類にして試します。

    python compare.py            all parts / 全部
    python compare.py --quick    a tenth of the packets / お試し
    python compare.py --part sf  one part / 1つだけ
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import dera
from dera import uc
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import noncoherent_ser, snr_at_ser

HERE = Path(__file__).parent
MAX_PPM, MAX_TIMING = 10.0, 2.0
METHODS = ("magnitude", "fit", "clock", "dera1", "dera2")
# Payload symbols of a 16-byte packet at coding rate 4/8, rounded to whole blocks of 8.
# 16バイトのデータを、間違いを直すしくみ付きで送るときのチャープの本数（8の倍数）
PAYLOAD = {7: 56, 8: 48, 9: 40, 10: 40, 11: 40, 12: 40}


def draw_jump(kind, p, rng):
    """Phase jump of the transmitter: "none", "constant", "random", or an angle in degrees.

    日本語: 折り返すときのタイミングの飛び。なし、いつも同じ、毎回ばらばら、角度を指定。
    """
    if kind == "none":
        return 0.0
    if kind == "constant":
        return rng.uniform(0, 2 * np.pi)
    if kind == "random":
        return rng.uniform(0, 2 * np.pi, p.n_preamble + len(p.sync_word) + p.n_payload)
    return np.radians(kind) * rng.choice([-1, 1])


def decode(r, p, max_ppm=MAX_PPM, max_timing=MAX_TIMING, truth=None):
    """Decisions of every method. UniChirp methods use their own synchroniser, DeRa its own.

    With `truth`, also report whether each method would deliver the packet. DeRa then
    also tries its next-best offset candidates, as its stage 3 does.

    日本語: 全部の方法で読みます。truth（正解）を渡すと、パケット全体を直せたかも調べます。
    """
    sync = uc.synchronize(r, p, max_ppm=max_ppm, max_timing=max_timing)
    s = uc.front_end(r, p, sync)
    out = {"magnitude": uc.fuse_magnitude(s)}
    for mode in ("fit", "clock"):
        out[mode] = uc.fuse_coherent(s, uc.predict_phase(s, sync, mode))
    candidates = dera.synchronize(r, p, max_ppm=max_ppm, max_timing=max_timing, candidates=5)
    s = uc.front_end(r, p, candidates[0])
    out["dera1"], out["dera2"] = dera.stage1(s, candidates[0]), dera.stage2(s, candidates[0], p)
    if truth is None:
        return out
    ok = {m: dera.packet_ok(d != truth) for m, d in out.items()}
    ok["dera"] = ok["dera1"] or ok["dera2"]
    for c in candidates[1:]:
        if ok["dera"]:
            break
        s = uc.front_end(r, p, c)
        ok["dera"] = any(dera.packet_ok(d != truth) for d in (dera.stage1(s, c), dera.stage2(s, c, p)))
    return out, ok


def simulate(job):
    """Symbol errors and delivered packets for a batch. / 日本語: 何パケットか送り、間違いを数えます。"""
    params, snr_db, kind, extra, packets, seed = job
    p = LoRaParams(sync_word=(8, 16), **params)
    rng = np.random.default_rng(seed)
    errors, delivered = dict.fromkeys(METHODS, 0), dict.fromkeys((*METHODS, "dera"), 0)
    max_ppm = extra.get("max_ppm", MAX_PPM)
    for _ in range(packets):
        imp = Impairments(rng.uniform(-MAX_TIMING, MAX_TIMING), rng.uniform(-max_ppm, max_ppm),
                          draw_jump(kind, p, rng), carry_jump=True)
        symbols = rng.integers(0, p.n, p.n_payload)
        x = modulate(symbols, p, imp)
        t = np.arange(x.size) / p.fs
        if extra.get("drift"):  # Hz per second / 周波数が1秒に動く量
            x = x * np.exp(1j * np.pi * rng.choice([-1, 1]) * extra["drift"] * t**2)
        if extra.get("two_clocks"):  # carrier offset unrelated to sampling / 周波数だけ別の時計
            other = Impairments(ppm=rng.uniform(-max_ppm, max_ppm))
            x = x * np.exp(2j * np.pi * (other.cfo_hz(p) - imp.cfo_hz(p)) * t)
        out, ok = decode(awgn(x, snr_db, p, rng), p, max_ppm, truth=symbols)
        for m in METHODS:
            errors[m] += int(np.sum(out[m] != symbols))
        for m in delivered:
            delivered[m] += ok[m]
    return errors, delivered


def crossing(snrs, values, target):
    """SNR where a falling curve crosses `target` (log interpolation), or None.

    日本語: 間違いの割合が、ちょうどtargetになる信号の強さ。届かなければNone。
    """
    for i in range(len(snrs) - 1):
        if values[i] > target >= values[i + 1]:
            a, b = np.log10(values[i]), np.log10(max(values[i + 1], 1e-6))
            return float(snrs[i] + (a - np.log10(target)) / (a - b) * (snrs[i + 1] - snrs[i]))
    return None


def sweep(pool, params, kind, snrs, packets, seed, extra=None, chunk=5):
    """Error rates over a list of SNRs. / 日本語: 信号の強さを変えながら調べます。"""
    extra = extra or {}
    chunks = max(1, packets // chunk)
    jobs = [(params, s, kind, extra, chunk, [seed, i, c]) for i, s in enumerate(snrs) for c in range(chunks)]
    p = LoRaParams(sync_word=(8, 16), **params)
    ser = {m: np.zeros(len(snrs)) for m in METHODS}
    per = {m: np.zeros(len(snrs)) for m in (*METHODS, "dera")}
    for (_, _, _, _, _, (_, i, _)), (e, d) in zip(jobs, pool.imap(simulate, jobs)):
        for m in ser:
            ser[m][i] += e[m] / (chunks * chunk * p.n_payload)
        for m in per:
            per[m][i] += 1 / chunks - d[m] / (chunks * chunk)
    out = {
        "params": params, "jump": kind, "packets": chunks * chunk, "snr_db": [float(s) for s in snrs],
        "bound": [float(noncoherent_ser(s, p.sf)) for s in snrs], "bound_threshold": float(snr_at_ser(p.sf)),
        "ser": {m: v.round(6).tolist() for m, v in ser.items()},
        "per": {m: np.abs(v).round(6).tolist() for m, v in per.items()},
    }
    if len(snrs) > 1:
        out["ser_threshold"] = {m: crossing(snrs, v, 0.1) for m, v in ser.items()}
        out["per_threshold"] = {m: crossing(snrs, np.abs(v), 0.1) for m, v in per.items()}
    return out


def setup(sf, **more):
    """DeRa's radio settings: 903.9 MHz, 125 kHz, 1 MHz sampling. / 日本語: DeRaの論文と同じ設定。"""
    return {"sf": sf, "n_payload": PAYLOAD[sf], "fc": 903.9e6, **more}


def part_curve(pool, k):
    """SF7 in detail for the three transmitters. / 日本語: SF7で、3種類の機械を細かく。"""
    snrs = snr_at_ser(7) + np.arange(-1.5, 4.1, 0.5)
    return {kind: sweep(pool, setup(7), kind, snrs, k(300), 1) for kind in ("none", "constant", "random")}


def part_sf(pool, k):
    """Every spreading factor. / 日本語: SF7から12まで。"""
    out = {}
    for kind in ("none", "constant"):
        for sf, packets in ((7, 300), (8, 200), (9, 160), (10, 120), (11, 60), (12, 40)):
            snrs = snr_at_ser(sf) + np.arange(-1.5, 2.6, 0.5)
            out[f"{kind}/{sf}"] = sweep(pool, setup(sf), kind, snrs, k(packets), 2)
            print("SF", sf, kind, "done", flush=True)
    return out


def part_jump(pool, k):
    """Size of the jump at which the ranking changes. / 日本語: 飛びの大きさを変える。"""
    out = {}
    for sf, packets in ((7, 300), (10, 100)):
        for deg in (0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180):
            out[f"{sf}/{deg}"] = sweep(pool, setup(sf), deg, [snr_at_ser(sf) + 0.5], k(packets), 3)
    return out


CONDITIONS = {
    "baseline": {},
    "drift6": {"drift": 6}, "drift20": {"drift": 20}, "drift100": {"drift": 100},
    "two_clocks": {"two_clocks": True},
    # SX1280 at 2.4 GHz with CFO up to 40 kHz. / 2.4 GHzの機械。周波数のずれは最大40 kHz
    "ghz24": {"max_ppm": 16.7, "params": {"fc": 2.4e9, "bw": 203.125e3}},
    "short": {"params": {"n_payload": 16}},
}


def part_conditions(pool, k):
    """No phase jump, one other thing changed at a time.

    日本語: 飛びのない機械で、ほかの条件を1つずつ変える。
    """
    out = {}
    for sf, packets in ((7, 300), (10, 120), (12, 40)):
        for name, extra in CONDITIONS.items():
            params = {**setup(sf), **extra.get("params", {})}
            more = {key: v for key, v in extra.items() if key != "params"}
            out[f"{name}/{sf}"] = sweep(pool, params, "none", [snr_at_ser(sf) + 0.5], k(packets), 4, more)
        print("conditions SF", sf, "done", flush=True)
    return out


WIDTHS = {"float": {}, "8/16": {"bits": 8, "fft_bits": 16}, "10/16": {"bits": 10, "fft_bits": 16}, "8": {"bits": 8}}


def simulate_fixed(job):
    """Errors of both DeRa stages with coarse arithmetic. / 日本語: 計算の目を粗くして、DeRaを試します。"""
    params, snr_db, packets, seed = job
    p = LoRaParams(sync_word=(8, 16), **params)
    rng = np.random.default_rng(seed)
    errors = {f"{m}|{w}": 0 for m in ("dera1", "dera2") for w in WIDTHS}
    for _ in range(packets):
        imp = Impairments(rng.uniform(-MAX_TIMING, MAX_TIMING), rng.uniform(-MAX_PPM, MAX_PPM))
        symbols = rng.integers(0, p.n, p.n_payload)
        r = awgn(modulate(symbols, p, imp), snr_db, p, rng)
        sync = dera.synchronize(r, p)
        for w, options in WIDTHS.items():
            s = uc.front_end(r, p, sync, **options)
            errors[f"dera1|{w}"] += int(np.sum(dera.stage1(s, sync) != symbols))
            errors[f"dera2|{w}"] += int(np.sum(dera.stage2(s, sync, p) != symbols))
    return errors


def part_fixed(pool, k):
    """8- and 10-bit arithmetic. / 日本語: 小さなチップの、目の粗い計算。"""
    out = {}
    for sf, packets in ((7, 200), (10, 100)):
        snrs = snr_at_ser(sf) + np.arange(-1.5, 2.1, 0.5)
        chunks = max(1, k(packets) // 5)
        jobs = [(setup(sf), s, 5, [5, i, c]) for i, s in enumerate(snrs) for c in range(chunks)]
        ser = {}
        for (_, _, _, (_, i, _)), e in zip(jobs, pool.imap(simulate_fixed, jobs)):
            for name, count in e.items():
                ser.setdefault(name, np.zeros(snrs.size))[i] += count / (chunks * 5 * PAYLOAD[sf])
        out[sf] = {"snr_db": snrs.tolist(), "packets": chunks * 5, "ser": {m: v.round(6).tolist() for m, v in ser.items()},
                   "ser_threshold": {m: crossing(snrs, v, 0.1) for m, v in ser.items()}}
    return out


PARTS = {"curve": part_curve, "sf": part_sf, "jump": part_jump, "conditions": part_conditions, "fixed": part_fixed}


def main():
    """Run the chosen parts and store them. / 日本語: 実験を行い、結果を保存します。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="a tenth of the packets / お試し用の短い実験")
    ap.add_argument("--part", choices=PARTS, action="append", help="run only this part / この実験だけを行う")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "results.json", help="output file / 結果のファイル")
    args = ap.parse_args()

    def count(full):
        return max(5, full // 10) if args.quick else full

    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    with Pool() as pool:
        for name in args.part or PARTS:
            results[name] = PARTS[name](pool, count)
            print(name, "done", flush=True)
            args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
