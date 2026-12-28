"""Check our DeRa against the numbers in the DeRa paper; write results/validation.json.

The paper reports most results as gains in dB over two earlier receivers, so those are
built here too, from the papers' text:

    CloudLoRa    FFT over the whole symbol, magnitudes added: |X1| + |X2|
    LoRaTrimmer  each tone measured only while it is present, powers added: |V1|^2 + |V2|^2

Measuring a tone only while it is present removes the same noise as our channel filter
(see tests) to about 0.15 dB, so LoRaTrimmer is computed from the filtered spectra.

SNR is quoted over the full sampling band, as in the authors' released test script.
At 1 MHz and 125 kHz that is 9.03 dB below the in-band SNR used elsewhere here.

日本語: 作ったDeRaの成績が、論文の数字と合っているかを確かめるファイルです。
論文は「前からある2つの受信機より何dB良いか」を書いているので、その2つも作って、
同じ比べ方をします。周波数のずれの測り方の細かさや、周波数が動くときの弱り方も、
論文と同じ条件で調べます。

    python validate_dera.py             all parts / 全部
    python validate_dera.py --part cfo  one part / 1つだけ
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dera
from compare import MAX_PPM, MAX_TIMING, crossing, setup
from dera import uc
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import snr_at_ser

HERE = Path(__file__).parent
FULL_BAND = 10 * np.log10(8)  # in-band minus full-band SNR / 2つの測り方の差
RECEIVERS = ("cloudlora", "trimmer", "dera1", "dera2", "dera")


def cloudlora(raw):
    """Magnitudes added, noise of the whole symbol in each tone. / 日本語: 昔ながらの、高さの足し算。"""
    return np.argmax(np.abs(raw.first) + np.abs(raw.second), axis=1)


def trimmer(s):
    """Powers added after trimming. / 日本語: 音が鳴っている間だけを測り、強さを足します。"""
    return np.argmax(np.abs(s.first) ** 2 + np.abs(s.second) ** 2, axis=1)


def true_sync(imp, p):
    """The offsets as they are, for "perfect knowledge". / 日本語: 本当のずれを、そのまま教えます。"""
    shift = round(imp.timing)
    return uc.Sync(imp.cfo_bins(p), imp.ppm, shift, imp.timing - shift, 0.0)


def half_bins(sync):
    """Peak positions read on an FFT grid of half a bin, without interpolation.

    日本語: 山の位置を、半目盛りの粗さでしか読めない場合。
    """
    total = sync.shift + sync.tau_ref
    up, down = np.round(2 * (sync.cfo_bins - total)) / 2, np.round(2 * (sync.cfo_bins + total)) / 2
    tau = float(np.clip((down - up) / 2, -MAX_TIMING - 0.5, MAX_TIMING + 0.5))
    shift = round(tau)
    return uc.Sync((up + down) / 2, sync.ppm, shift, tau - shift, sync.t_ref)


def gains(job):
    """Symbol errors and lost packets of all receivers for three qualities of synchronisation.

    日本語: ずれの教え方を3通りに変えて、全部の受信機の間違いを数えます。
    """
    sf, snr_db, packets, seed = job
    p = LoRaParams(sync_word=(8, 16), **setup(sf))
    rng = np.random.default_rng(seed)
    count = {}

    def add(case, name, answers, symbols):
        wrong = [a != symbols for a in answers]
        good = [dera.packet_ok(w) for w in wrong]
        # The first answer that passes the CRC is used, otherwise the last one.
        # CRCに合った最初の答えを使う。どれも合わなければ最後の答え
        used = wrong[good.index(True)] if any(good) else wrong[-1]
        total = count.setdefault(f"{case}|{name}", [0, 0])
        total[0] += int(used.sum())
        total[1] += not any(good)

    for _ in range(packets):
        imp = Impairments(rng.uniform(-MAX_TIMING, MAX_TIMING), rng.uniform(-MAX_PPM, MAX_PPM))
        symbols = rng.integers(0, p.n, p.n_payload)
        r = awgn(modulate(symbols, p, imp), snr_db, p, rng)
        coarse = uc.synchronize(r, p)
        for case, base, own in (
            ("perfect", true_sync(imp, p), true_sync(imp, p)),
            ("estimated", coarse, dera.synchronize(r, p)),
            ("half", half_bins(coarse), None),
        ):
            s = uc.front_end(r, p, base)
            add(case, "cloudlora", [cloudlora(uc.front_end(r, p, base, filtered=False))], symbols)
            add(case, "trimmer", [trimmer(s)], symbols)
            if own is None:
                continue
            s = s if own == base else uc.front_end(r, p, own)
            one, two = dera.stage1(s, own), dera.stage2(s, own, p)
            add(case, "dera1", [one], symbols)
            add(case, "dera2", [two], symbols)
            add(case, "dera", [one, two], symbols)
    return count


def part_gains(pool, k, sfs):
    """Gain over the two baselines at every SF. / 日本語: 前からある方法との差を、SFごとに。"""
    out = {}
    for sf, packets in ((7, 200), (8, 150), (9, 100), (10, 80), (11, 48), (12, 32)):
        if sf not in sfs:
            continue
        snrs = snr_at_ser(sf) + np.arange(-1.5, 7.1, 0.5)
        chunks = max(1, k(packets) // 4)
        jobs = [(sf, s, 4, [7, sf, i, c]) for i, s in enumerate(snrs) for c in range(chunks)]
        total = {}
        for (_, _, _, (_, _, i, _)), found in zip(jobs, pool.imap(gains, jobs)):
            for name, (symbols, lost) in found.items():
                ser, per = total.setdefault(name, (np.zeros(snrs.size), np.zeros(snrs.size)))
                ser[i] += symbols / (chunks * 4 * setup(sf)["n_payload"])
                per[i] += lost / (chunks * 4)
        out[str(sf)] = {
            "packets": chunks * 4, "snr_db": snrs.tolist(),
            "ser": {m: v[0].round(6).tolist() for m, v in total.items()},
            "per": {m: v[1].round(6).tolist() for m, v in total.items()},
            "ser_threshold": {m: crossing(snrs, v[0], 0.1) for m, v in total.items()},
            "per_threshold": {m: crossing(snrs, v[1], 0.1) for m, v in total.items()},
        }
        print("gains SF", sf, {m: round(v, 2) for m, v in out[str(sf)]["ser_threshold"].items() if v is not None}, flush=True)
    return out


def one_condition(job):
    """CFO errors in Hz and lost packets of complete DeRa under one condition.

    日本語: 1つの条件で、周波数のずれの測り間違いと、読めなかったパケットを調べます。
    """
    sf, full_band_snr, options, packets, seed = job
    p = LoRaParams(sync_word=(8, 16), **setup(sf))
    rng = np.random.default_rng(seed)
    errors, lost = [], dict.fromkeys(("dera", "dera1", "dera2"), 0)
    for _ in range(packets):
        cfo = options.get("cfo_hz", rng.uniform(-MAX_PPM, MAX_PPM) * 1e-6 * p.fc)
        imp = Impairments(rng.uniform(-MAX_TIMING, MAX_TIMING), cfo / p.fc * 1e6)
        symbols = rng.integers(0, p.n, p.n_payload)
        x = modulate(symbols, p, imp)
        if options.get("walk") is not None:
            # Random walk of the frequency (Hz per root second) and phase noise of 1 rad per root second.
            # 周波数がふらふら動く量と、波のタイミングの小さなふるえ
            step = rng.standard_normal((2, x.size)) / np.sqrt(p.fs)
            frequency = np.cumsum(options["walk"] * step[0])
            x = x * np.exp(1j * (2 * np.pi * np.cumsum(frequency) / p.fs + np.cumsum(step[1])))
        r = awgn(x, full_band_snr + FULL_BAND, p, rng)
        candidates = dera.synchronize(r, p, max_ppm=max(MAX_PPM, abs(imp.ppm) + 1), candidates=5)
        errors.append(abs(candidates[0].cfo_bins * p.bw / p.n - cfo))
        done = False
        for i, sync in enumerate(candidates):
            s = uc.front_end(r, p, sync)
            good = [dera.packet_ok(d != symbols) for d in (dera.stage1(s, sync), dera.stage2(s, sync, p))]
            if i == 0:
                lost["dera1"] += not good[0]
                lost["dera2"] += not good[1]
            done = any(good)
            if done:
                break
        lost["dera"] += not done
    return errors, lost


def run_conditions(pool, cases, packets, seed):
    """Collect one_condition() over many packets. / 日本語: 条件ごとに、たくさん試してまとめます。"""
    jobs = [(sf, snr, options, 5, [seed, i, c]) for i, (sf, snr, options, share) in enumerate(cases)
            for c in range(max(1, int(packets * share) // 5))]
    found = [([], []) for _ in cases]
    for job, (errors, lost) in zip(jobs, pool.imap(one_condition, jobs)):
        found[job[4][1]][0].extend(errors)
        found[job[4][1]][1].append(lost)
    out = []
    for (sf, snr, options, _), (errors, lost) in zip(cases, found):
        out.append({"sf": sf, "full_band_snr_db": snr, **options, "packets": len(errors),
                    "cfo_error_p90_hz": float(np.percentile(errors, 90)),
                    "lost": {m: sum(x[m] for x in lost) / len(errors) for m in lost[0]}})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    return out


def part_cfo(pool, k, _):
    """CFO accuracy at the paper's settings, and up to 40 kHz. / 日本語: 周波数のずれを、どれだけ細かく測れるか。"""
    points = ((7, -16, 1), (10, -24, 0.5), (12, -28, 0.2))
    cases = [(sf, snr, {}, share) for sf, snr, share in points]
    cases += [(sf, snr, {"cfo_hz": f}, share) for sf, snr, share in ((7, -17, 1), (10, -24, 0.3))
              for f in (0, 500, 1000, 10000, 40000)]
    return run_conditions(pool, cases, k(300), 8)


def part_drift(pool, k, _):
    """Randomly drifting frequency, as in the paper. / 日本語: 周波数がふらふら動く場合。"""
    cases = [(sf, snr, {"walk": d}, share) for sf, snr, share in ((7, -16, 1), (10, -24, 0.7), (12, -28, 0.4))
             for d in (0, 8)]
    return run_conditions(pool, cases, k(200), 9)


def with_missed_packets(gains):
    """Thresholds (full-band SNR) if the paper's missed packets are counted as errors.

    The paper counts the symbols of a packet that was never detected as wrong. Its detection
    rate is combined with our decoders, taking the two kinds of failure as independent.

    日本語: 論文は、気づけなかったパケットの数字も「間違い」に数えています。そこで、論文の
    「気づけた割合」をこちらの読み取りの成績にかけて、論文と同じ数え方に直します。
    """
    paper = json.loads((HERE / "results" / "paper_figures.json").read_text())["detection"]
    out = {}
    for sf in ("7", "10", "12"):
        snrs = np.array(gains[sf]["snr_db"]) - FULL_BAND
        out[sf] = {"ser_threshold": {}, "per_threshold": {}}
        for name in ("cloudlora", "trimmer", "dera"):
            detected = np.interp(snrs, paper["snr_db"], paper[sf][name])
            for rate in ("ser", "per"):
                errors = 1 - detected * (1 - np.array(gains[sf][rate][f"estimated|{name}"]))
                out[sf][f"{rate}_threshold"][name] = crossing(snrs, errors, 0.1)
    return out


PARTS = {"gains": part_gains, "cfo": part_cfo, "drift": part_drift}


def main():
    """Run the chosen parts and store them. / 日本語: 実験を行い、結果を保存します。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="a tenth of the packets / お試し用の短い実験")
    ap.add_argument("--part", choices=PARTS, action="append", help="run only this part / この実験だけを行う")
    ap.add_argument("--sf", type=int, action="append", help="only this SF in part gains / gainsで調べるSF")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "validation.json", help="output file / 結果のファイル")
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    with Pool() as pool:
        for name in args.part or PARTS:
            found = PARTS[name](pool, lambda full: max(5, full // 10) if args.quick else full, args.sf or range(7, 13))
            results[name] = {**results.get(name, {}), **found} if name == "gains" else found
            if {"7", "10", "12"} <= results.get("gains", {}).keys():
                results["with_missed_packets"] = with_missed_packets(results["gains"])
            args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
