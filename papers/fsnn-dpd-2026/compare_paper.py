"""Group the results by method and compare the savings with the paper's.

    python compare_paper.py        prints Markdown tables from results/

Networks are summarized by the median over three seeds. The saving at equal accuracy is the
one claim that carries over from the paper: operations and coefficients are counted the same
way, while the amplifier, the signal and the use of measurements differ.

日本語
------
結果をまとめて、論文と比べるファイルです。

アンプも信号も論文とちがうので、dBの数字はそのまま比べられません。比べられるのは
「同じ成績を出すのに、計算を何％減らせたか」です。計算の数え方は論文と同じだからです。
AIは3回育てて、まん中の成績を使います。
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "results"
YARDSTICKS = ("float", "int12", "int10", "int8")
METHODS = ("MP", "GMP", "sparse GMP", "PNN", "FSNN-mrmr", "FSNN-omp", "GainNet")


def load(capture):
    return json.loads((HERE / f"{capture}.json").read_text())


def summary(capture):
    """One entry per method and size, median over seeds. / 方法と大きさごとの、まん中の成績"""
    groups = {}
    for row in load(capture)["rows"]:
        groups.setdefault((row["method"], json.dumps(row["settings"])), []).append(row)
    out = []
    for (method, settings), rows in groups.items():
        entry = {k: rows[0][k] for k in ("parameters", "mul", "add", "ops", "paper_flops", "memory_words", "lookahead")}
        entry |= {"method": method, "settings": json.loads(settings)}
        for part in ("val", "test"):
            entry[part] = float(np.median([r[f"inverse_{part}"] for r in rows]))
        for kind in (*YARDSTICKS, "measured_fit"):
            for key in ("aclr_db", "evm_db", "nmse_db", "ib_error_db", "far_db"):
                values = [r[kind][key] for r in rows]
                entry[f"{key[:-3]}_{kind}"] = None if values[0] is None else float(np.median(values))
        if "fom" in rows[0]:
            for key in ("score", "quality_db"):
                entry[key] = float(np.mean([r["fom"][key] for r in rows]))
        out.append(entry)
    return out


def arena():
    """OpenDPD's published table: the best design of each backbone and budget, 3 seeds each.

    日本語: OpenDPDが公開している成績表。同じアンプ、同じものさし、同じ点数のつけ方。
    """
    from opendpd.core import arena as published

    table = json.loads((published.ASSETS / published.RESULTS_FILE).read_text())
    return [{"backbone": row["backbone"], "aclr": b["metrics"]["aclr_db"], "evm": b["metrics"]["evm_db"],
             **{k: b[k] for k in ("parameters", "ops", "score", "quality_db")}}
            for row in table["rows"] for b in row["budgets"] if b["available"]]


def front(entries, method, key="val"):
    """Sizes not beaten by a cheaper one, sorted by cost. / 安くて良い大きさだけを残す"""
    best, out = np.inf, []
    for e in sorted((e for e in entries if e["method"] == method), key=lambda e: e["paper_flops"]):
        if e[key] < best:
            best = e[key]
            out.append(e)
    return out


def flops_at(points, target):
    """Operations needed for an inverse NMSE, on straight lines between sizes.

    日本語: その成績に届くための計算の数。測った大きさの間は、まっすぐつないで読む。
    """
    points = sorted(points)
    for (c0, e0), (c1, e1) in zip(points, points[1:]):
        if e1 <= target <= e0:
            return c0 + (c1 - c0) * (e0 - target) / (e0 - e1)
    return None


def savings(capture, method, targets):
    """Change of operations versus PNN at equal inverse NMSE. / PNNとくらべた計算の増減"""
    entries = summary(capture)
    curve = lambda m: [(e["paper_flops"], e["val"]) for e in front(entries, m)]
    out = {}
    for t in targets:
        base, new = flops_at(curve("PNN"), t), flops_at(curve(method), t)
        out[t] = (base, new, None if None in (base, new) else new / base - 1)
    return out


if __name__ == "__main__":
    fmt = lambda v: "–" if v is None else f"{v:.1f}"
    for capture in ("apa200", "dpa160"):
        info = load(capture)
        print(f"\n## {capture}\n", json.dumps({k: v for k, v in info.items() if k != "rows"}, indent=1))
        print("| method | size | coef | paper FLOPs | mul | memory | inverse NMSE val | test | ACLR | 12 bit | 10 bit | 8 bit | EVM |")
        print("|" + "---|" * 13)
        for e in summary(capture):
            cells = [e["method"], e["settings"], e["parameters"], e["paper_flops"], e["mul"], e["memory_words"]]
            cells += [fmt(e[k]) for k in ("val", "test", *(f"aclr_{q}" for q in YARDSTICKS), "evm_float")]
            print("|", " | ".join(map(str, cells)), "|")
        if capture == "apa200":
            both = [(e["method"], e["settings"], e) for e in summary(capture)]
            both += [("OpenDPD", e["backbone"], e) for e in arena()]
            print("\n| method | size | coef | OPs | quality | FoM |\n|" + "---|" * 6)
            for method, size, e in sorted(both, key=lambda t: -t[2]["score"])[:25]:
                print("|", method, "|", size, "|", e["parameters"], "|", e["ops"], "|", fmt(e["quality_db"]), "|", fmt(e["score"]), "|")
        for method in METHODS[2:]:
            if method != "PNN":
                print(method, {t: tuple(None if v is None else round(v, 2) for v in r)
                               for t, r in savings(capture, method, range(-28, -42, -2)).items()})
