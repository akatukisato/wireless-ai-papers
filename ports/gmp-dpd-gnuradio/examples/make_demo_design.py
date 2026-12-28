"""Fit the predistorter for the demo's made-up amplifier; writes demo_12bit/gmp_design.h.

Needs `pip install -e ".[dpd]"`. The result is already in the repository. For your own amplifier,
replace z (what came out, divided by the gain you want) and x (what you sent) by your recording.

日本語
------
ためしの配線図（dpd_demo.grc）の「まねアンプ」に合わせて、DPDの係数を求めるファイルです。
結果はもう入っているので、動かさなくても大丈夫です。自分のアンプで使うときは、
x（送った信号）と z（出てきた信号÷ほしい倍率）を、自分の記録に取りかえます。
"""

from pathlib import Path

import numpy as np

from dpdtk.backbones import SparseGMP
from dpdtk.integer import IntegerGMP

BETA = -0.25  # GNU Radio's "Distortion 3": out = in + BETA in |in|^2 / 強いほど弱まる、まねアンプ

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 20000) * np.exp(2j * np.pi * rng.uniform(0, 1, 20000))
    z = (x + BETA * x * np.abs(x) ** 2) / (1 + BETA)
    model = SparseGMP([(k, 0, 0) for k in (0, 2, 4, 6, 8, 10, 12)]).fit(z, x)
    error = np.abs(model.run(z) - x)[200:-200].max()
    folder = Path(__file__).parent / "demo_12bit"
    folder.mkdir(exist_ok=True)
    (folder / "gmp_design.h").write_text(IntegerGMP(model, 12).header(), encoding="utf-8")
    print(f"largest error of the inverse / 逆の計算の、いちばん大きいずれ: {error:.4f}")
