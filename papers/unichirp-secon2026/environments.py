"""Try conditions closer to real sites, one at a time, and write results/environments.json.

Each condition is a deliberately simple model. It shows which way a method moves,
not how well it would do at a particular site.

日本語: 本物の場所で起きそうなことを、1つずつコンピュータの中でまねする実験です。
建物で電波がはね返る、別の機械が電波を出している、周波数がだんだん動く、などを
試します。とても簡単にしたまねなので、「どちらに弱いか」を知るためのもので、
ある場所での本当の成績を当てるものではありません。

    python environments.py  (about 2.5 minutes on 4 cores / 4コアで約2分半)
"""

import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import unichirp as uc
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import snr_at_ser

HERE = Path(__file__).parent
MAX_PPM = 10.0
MARGIN_DB = 1.0  # SNR above the theoretical 10 % point / 理論の限界より、どれだけ強い信号で試すか
CONDITIONS = {
    "baseline": ("White noise only", "雑音だけ（これまでの実験と同じ）"),
    "echo": ("Fixed echo: 2 us late, 3 dB weaker", "動かないはね返り：100万分の2秒おくれ、強さは半分"),
    "tone": ("Steady tone in the band, as strong as the noise", "使う幅の中に、雑音と同じ強さの一定の音が加わる"),
    "drift": ("Carrier drifts by 200 Hz per second", "周波数が、1秒に200 Hzずつ動く"),
    "two_clocks": ("Carrier and sampling use separate clocks", "周波数と記録の速さが、別々の時計で決まる"),
}
METHODS = ("magnitude", "fit", "bounded", "clock")


def receive_errors(job):
    """Symbol errors of each method for a batch of packets under one condition.

    日本語: 1つの条件でパケットを何個か送り、方法ごとの間違いを数えます。
    """
    condition, sf, packets, seed = job
    p = LoRaParams(sf=sf)
    rng = np.random.default_rng(seed)
    errors = dict.fromkeys(METHODS, 0)
    for _ in range(packets):
        imp = Impairments(rng.uniform(-2, 2), rng.uniform(-MAX_PPM, MAX_PPM), rng.uniform(0, 2 * np.pi))
        symbols = rng.integers(0, p.n, p.n_payload)
        x = modulate(symbols, p, imp)
        t = np.arange(x.size) / p.fs
        if condition == "echo":
            delay = round(2e-6 * p.fs)
            late = np.concatenate([np.zeros(delay), x[:-delay]])
            x = x + 10 ** (-3 / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi)) * late
            # Same received power, so only the distortion counts.
            # 全体の強さは変えず、形のくずれだけを見る
            x = x / np.sqrt(np.mean(np.abs(x[x != 0]) ** 2))
        elif condition == "tone":
            snr = 10 ** ((snr_at_ser(sf) + MARGIN_DB) / 10)
            f = rng.uniform(-p.bw / 2, p.bw / 2)
            x = x + np.exp(1j * (2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))) / np.sqrt(snr)
        elif condition == "drift":
            x = x * np.exp(1j * np.pi * rng.choice([-200, 200]) * t**2)
        elif condition == "two_clocks":
            # Replace the carrier offset by one unrelated to the sampling clock.
            # 周波数のずれを、記録の速さとは関係のない値に取りかえる
            other = Impairments(ppm=rng.uniform(-MAX_PPM, MAX_PPM))
            x = x * np.exp(2j * np.pi * (other.cfo_hz(p) - imp.cfo_hz(p)) * t)
        r = awgn(x, snr_at_ser(sf) + MARGIN_DB, p, rng)
        sync = uc.synchronize(r, p, max_ppm=MAX_PPM)
        s = uc.front_end(r, p, sync)
        for m in METHODS:
            answer = uc.fuse_magnitude(s) if m == "magnitude" else uc.fuse_coherent(s, uc.predict_phase(s, sync, m))
            errors[m] += int(np.sum(answer != symbols))
    return errors


def main():
    """Run every condition and print a table. / 日本語: 全部の条件を試して、表を出します。"""
    chunk, plan = 25, {7: 1000, 10: 300}
    jobs = [(c, sf, chunk, [sf, i, k]) for i, c in enumerate(CONDITIONS)
            for sf, n in plan.items() for k in range(n // chunk)]
    total = {(c, sf): dict.fromkeys(METHODS, 0) for c in CONDITIONS for sf in plan}
    with Pool() as pool:
        for (c, sf, _, _), out in zip(jobs, pool.imap(receive_errors, jobs)):
            for m in METHODS:
                total[c, sf][m] += out[m]
    result = {c: {"en": en, "ja": ja} for c, (en, ja) in CONDITIONS.items()}
    for (c, sf), e in total.items():
        n = plan[sf] * LoRaParams(sf=sf).n_payload
        ser = {m: e[m] / n for m in METHODS}
        result[c][str(sf)] = {"packets": plan[sf], "snr_db": snr_at_ser(sf) + MARGIN_DB, "ser": ser}
        print(f"{c:11s} SF{sf:<3d}" + "".join(f"{m}: {100 * v:5.1f} %  " for m, v in ser.items()))
    (HERE / "results" / "environments.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
