"""Fit and score the methods on both amplifiers; writes results/<amplifier>.json.

Every design is fitted twice by indirect learning: on the measured recording, as in the paper
(gives the inverse accuracy), and on the amplifier model's output, as OpenDPD's Arena demands
(gives leakage, EVM and integer results). Run feature_selection.py first (its output is in
results/). The published rows of PNN and FSNN, whose code is not included, are kept as they are.

    python run_experiments.py            both amplifiers
    python run_experiments.py apa200     one amplifier

日本語
------
方法を、2つのアンプで育てて測るファイルです。結果は results/ に保存します。
どの方法も2回育てます。1回目は本物の記録で（論文と同じ。逆を当てる正確さを測る）、
2回目はアンプのまね役で（OpenDPDの成績表と同じ決まり。もれや整数の成績を測る）です。
PNNとFSNNのプログラムは入れていないので、前に測った結果をそのまま残します。
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core per worker / 1つの仕事に1つのコア
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dpdtk import bench
from dpdtk.backbones import GainNet, SparseGMP, terms
from dpdtk.fixedpoint import Rounder

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
BITS = (12, 10, 8)
FIT = 30000  # most samples used for fitting / 練習に使う点の数（いちばん多くて）
EDGE = 200


def jobs():
    """Every (method, settings, seed). / 測る組み合わせの一覧"""
    out = [("MP", s, 0) for s in ((5, 4), (5, 8), (7, 16), (5, 25))]
    out += [("GMP", s, 0) for s in ((5, 4, 3, 2, 1, 1), (5, 8, 3, 4, 2, 2), (5, 9, 2, 8, 3, 2), (5, 14, 3, 12, 3, 2))]
    out += [("sparse GMP", k, 0) for k in (6, 8, 12, 16, 20, 30, 45, 60)]
    nets = [("GainNet", (e, t, (h,))) for e, t, h in ((4, 3, 6), (4, 8, 6), (6, 14, 8), (8, 18, 12))]
    return out + [(m, s, seed) for m, s in nets for seed in SEEDS]


def build(method, settings, lists):
    if method in ("MP", "GMP"):
        return SparseGMP(terms(*settings))
    if method == "sparse GMP":
        return SparseGMP(lists["gmp_terms"][:settings])
    return GainNet(*settings)


def one(job):
    """Fit one design both ways and measure it. / 1つの設計を2通りに育てて測る"""
    name, method, settings, seed = job
    test_bed = bench.load(name)
    lists = json.loads((HERE / "results" / f"features_{name}.json").read_text())
    side, x_test = slice(EDGE, -EDGE), test_bed.x["test"]
    row = {"method": method, "settings": settings, "seed": seed}

    (z, x), val = test_bed.training("measured")
    model = build(method, settings, lists).fit(z[:FIT], x[:FIT], val=val, seed=seed)
    ops = model.operations()
    row |= {"parameters": model.parameter_count, "mul": ops["mul"], "add": ops["add"], "ops": ops["ops"], **model.cost()}
    for part in ("val", "test"):
        seen = test_bed.y[part] / test_bed.gain
        row[f"inverse_{part}"] = bench.nmse(model.run(seen)[side], test_bed.x[part][side])
    row["measured_fit"] = test_bed.score(model.run(x_test))

    (z, x), val = test_bed.training("model")
    model = build(method, settings, lists).fit(z[:FIT], x[:FIT], val=val, seed=seed)
    row["float"] = test_bed.score(model.run(x_test))
    for bits in BITS:
        row[f"int{bits}"] = test_bed.score(model.run(x_test, Rounder(bits)))
    if name == "apa200":
        row["fom"] = test_bed.figure_of_merit(model, [row["float"]])
    return row


def reference(name):
    """What the amplifier does without DPD, and how good its model is. / DPDなしの成績"""
    test_bed = bench.load(name)
    x, y, side = test_bed.x["test"], test_bed.y["test"], slice(EDGE, -EDGE)
    return {"without_dpd": test_bed.baseline(),
            "amplifier_model_nmse": bench.nmse(test_bed.amplify(x)[side], y[side])}


if __name__ == "__main__":
    workers = int(os.environ.get("WORKERS", os.cpu_count()))
    for amplifier in sys.argv[1:] or bench.NAMES:
        todo = [(amplifier, *j) for j in jobs()]
        with ProcessPoolExecutor(workers) as pool:
            rows = []
            for row in pool.map(one, todo):
                rows.append(row)
                print(amplifier, row["method"], row["settings"], row["seed"], row["paper_flops"],
                      f"{row['inverse_val']:.2f}", f"{row['float']['aclr_db']:.2f}", flush=True)
        path = HERE / "results" / f"{amplifier}.json"
        measured = {row["method"] for row in rows}
        kept = [row for row in json.loads(path.read_text())["rows"] if row["method"] not in measured]
        bench.save_json(path, {**reference(amplifier), "rows": rows + kept})
