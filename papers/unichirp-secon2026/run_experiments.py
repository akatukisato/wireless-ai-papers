"""Run every Monte-Carlo experiment and write results/results.json.

Each packet draws a new clock error, timing offset, transmitter phase jump,
payload and noise. All receivers see the same packets and the same
synchroniser output.

日本語: 実験をまとめて行うファイルです。
コンピュータの中で電波を何度も送り、受信機が何回読み間違えるかを数えます。
ずれや雑音は、パケットごとにくじ引きのように変えます。どの受信機にも同じ電波を
渡すので、公平に比べられます。結果は results/results.json に書き出します。
"""

import argparse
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
# Ranges of the random clock error (ppm) and timing offset (chips).
# くじ引きで決める、時計の狂いと時刻のずれの最大値
MAX_PPM, MAX_TIMING = 10.0, 2.0

# The receivers being compared; see unichirp.py for each one.
# 比べる受信機の一覧。それぞれの中身は unichirp.py にある
DECIDERS = {
    "fit": lambda s, y: uc.fuse_coherent(s, uc.predict_phase(s, y, "fit")),
    "bounded": lambda s, y: uc.fuse_coherent(s, uc.predict_phase(s, y, "bounded")),
    "clock": lambda s, y: uc.fuse_coherent(s, uc.predict_phase(s, y, "clock")),
    "plain": lambda s, y: uc.fuse_plain(s),
    "magnitude": lambda s, y: uc.fuse_magnitude(s),
    "search": lambda s, y: uc.fuse_search(s),
}


def simulate(job):
    """Symbol errors by payload position for each (front end, decider) pair.

    日本語: 電波を作って雑音を混ぜ、各受信機に読ませて、間違いを数えます。
    """
    params, snr_db, packets, variants, seed = job
    p = LoRaParams(**params)
    rng = np.random.default_rng(seed)
    errors = {name: np.zeros(p.n_payload) for name in variants}
    for _ in range(packets):
        imp = Impairments(
            timing=rng.uniform(-MAX_TIMING, MAX_TIMING),
            ppm=rng.uniform(-MAX_PPM, MAX_PPM),
            jump=rng.uniform(0, 2 * np.pi),
        )
        symbols = rng.integers(0, p.n, p.n_payload)
        r = awgn(modulate(symbols, p, imp), snr_db, p, rng)
        sync = uc.synchronize(r, p, max_ppm=MAX_PPM, max_timing=MAX_TIMING)
        spectra = {}
        for name, (front, decider) in variants.items():
            key = json.dumps(front, sort_keys=True)
            if key not in spectra:
                spectra[key] = uc.front_end(r, p, sync, **front)
            errors[name] += DECIDERS[decider](spectra[key], sync) != symbols
    return {name: e.tolist() for name, e in errors.items()}


def sweep(pool, params, snrs, packets, variants, seed, chunk=20):
    """SER per variant and SNR, plus SER by payload position.

    日本語: 信号の強さを少しずつ変えながら、間違える割合を調べます。
    仕事を小さく分けて、コンピュータの複数の頭脳で同時に進めます。
    """
    jobs, owner = [], []
    for i in range(len(snrs)):
        for c in range(packets // chunk):
            jobs.append((params, snrs[i], chunk, variants, [seed, i, c]))
            owner.append(i)
    total = {v: np.zeros((len(snrs), LoRaParams(**params).n_payload)) for v in variants}
    for i, out in zip(owner, pool.imap(simulate, jobs)):
        for v in variants:
            total[v][i] += out[v]
    n = packets // chunk * chunk
    return {
        "params": params,
        "snr_db": list(map(float, snrs)),
        "packets": n,
        "ser": {v: (t.mean(axis=1) / n).tolist() for v, t in total.items()},
        "ser_by_position": {v: (t / n).tolist() for v, t in total.items()},
    }


def threshold(snrs, ser, target=0.1):
    """SNR where the SER curve crosses `target`, interpolating log10(SER).

    日本語: 間違いの割合がちょうどtarget（10回に1回）になる信号の強さを、
    となり合う2つの結果の間から求めます。
    """
    for i in range(len(snrs) - 1):
        if ser[i] > target >= ser[i + 1]:
            a, b = np.log10(ser[i]), np.log10(max(ser[i + 1], 1e-6))
            return float(snrs[i] + (a - np.log10(target)) / (a - b) * (snrs[i + 1] - snrs[i]))
    return None


def main():
    """Run all experiments and save them. / 日本語: 全部の実験を行い、保存します。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="a tenth of the packets / パケットを10分の1にした、お試し用の短い実験")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "results.json",
                    help="output file / 結果を書き出すファイル")
    args = ap.parse_args()
    k = 0.1 if args.quick else 1.0

    def count(full):
        return max(20, int(full * k))

    on, off = {"filtered": True}, {"filtered": False}
    out = {}
    with Pool() as pool:
        # 1. SF7 in detail, with and without the filter.
        #    SF7を細かく調べる。雑音を減らす「ふるい」のあり・なしも比べる
        variants = {f"{d}|filter": (on, d) for d in DECIDERS}
        variants |= {f"{d}|raw": (off, d) for d in DECIDERS}
        out["main"] = sweep(pool, {"sf": 7}, np.arange(-20, -4), count(600), variants, 1)
        print("main done", flush=True)

        # 2. Every spreading factor. / SF7から12まで全部調べる
        out["sf"] = {}
        variants = {d: (on, d) for d in DECIDERS}
        for sf, packets in ((7, 400), (8, 300), (9, 200), (10, 160), (11, 100), (12, 60)):
            snrs = snr_at_ser(sf) + np.arange(-1, 5.5, 0.5)
            out["sf"][sf] = sweep(pool, {"sf": sf}, snrs, count(packets), variants, 100 + sf)
            print("SF", sf, "done", flush=True)

        # 3. Long packets. / 長いパケットの後ろのほうで性能が落ちないか調べる
        out["length"] = {}
        for sf, packets in ((7, 1000), (10, 200)):
            out["length"][sf] = sweep(
                pool, {"sf": sf, "n_payload": 60}, [snr_at_ser(sf) + 0.5], count(packets),
                {d: (on, d) for d in ("fit", "bounded", "clock", "magnitude")}, 200 + sf,
            )
        print("length done", flush=True)

        # 4. Filter gain against oversampling. / ふるいの効果を、記録の細かさごとに調べる
        out["osr"] = {}
        variants = {"filter": (on, "clock"), "raw": (off, "clock")}
        for osr in (2, 4, 8):
            snrs = np.arange(-13, -5.5, 0.5)
            out["osr"][osr] = sweep(pool, {"sf": 7, "osr": osr}, snrs, count(400), variants, 300 + osr)

        # 5. Fixed point: "8" is all 8-bit, "8/16" widens only the FFT to 16 bits.
        #    目の粗い計算でどれだけ悪くなるか。"8/16"はFFTだけ16ビットにしたもの
        variants = {"float": (on, "clock")}
        for b in (8, 10, 12):
            variants[f"{b}"] = (on | {"bits": b}, "clock")
            variants[f"{b}/16"] = (on | {"bits": b, "fft_bits": 16}, "clock")
        out["fixed"] = {}
        for sf, packets in ((7, 400), (10, 100), (12, 40)):
            snrs = snr_at_ser(sf) + np.arange(-1, 4.5, 0.5)
            out["fixed"][sf] = sweep(pool, {"sf": sf}, snrs, count(packets), variants, 400 + sf)

    # Add the theoretical limit and the 10 % thresholds to every run.
    # すべての実験に、理論の限界と「10回に1回間違える強さ」を書き加える
    runs = [out["main"]]
    for group in ("sf", "length", "osr", "fixed"):
        runs += out[group].values()
    for run in runs:
        sf = run["params"]["sf"]
        run["bound"] = [float(noncoherent_ser(s, sf)) for s in run["snr_db"]]
        run["bound_threshold"] = snr_at_ser(sf)
        run["threshold"] = {v: threshold(run["snr_db"], e) for v, e in run["ser"].items()}
        if run["params"].get("n_payload", 0) != 60:
            del run["ser_by_position"]
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
