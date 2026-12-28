"""Fit the amplifier models of dpdtk.sionna_blocks to OpenDPD's recordings; writes amplifiers.json.

The terms are chosen by orthogonal matching pursuit on the training part; the error is reported
on the test part. The result is already in src/dpdtk/amplifiers.json.

日本語
------
Sionnaで使う「まねアンプ」を作るファイルです。本物のアンプに入れた信号と出てきた信号の記録から、
役に立つ項を40個選び、係数を求めます。結果はもう入っているので、動かさなくても大丈夫です。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "papers" / "fsnn-dpd-2026"))

from dpdtk import bench
from dpdtk.backbones import SparseGMP
from feature_selection import EDGE, select_terms

TERMS = 40


def fitted(name):
    test_bed = bench.load(name)
    # Divided by the gain a DPD should reach. / DPDで直したときに、入れた信号と同じ大きさになる形にする
    y = {part: v / test_bed.gain for part, v in test_bed.y.items()}
    # select_terms looks for an inverse (y -> x); swap the two for the amplifier. / 入口と出口を入れかえる
    swapped = SimpleNamespace(x={"train": y["train"]}, y={"train": test_bed.x["train"]}, gain=1)
    terms = select_terms(swapped, top=TERMS)
    model = SparseGMP(terms).fit(test_bed.x["train"], y["train"], rcond=1e-6)
    cut = slice(EDGE, -EDGE)
    error = bench.nmse(model.run(test_bed.x["test"])[cut], y["test"][cut])
    signal = test_bed.signal
    print(name, f"test error / 記録とのずれ: {error:.1f} dB")
    return {"source": f"OpenDPD 2.5.0 recording {'APA_200MHz_b' if name == 'apa200' else 'DPA_160MHz'} (Apache-2.0)",
            "sample_rate_hz": signal.sample_rate_hz, "bandwidth_hz": signal.bandwidth_hz,
            "recording_rms": round(float(np.sqrt(np.mean(np.abs(test_bed.x["test"]) ** 2))), 4), "test_nmse_db": round(error, 2),
            "terms": [[int(v) for v in t] for t in terms],
            "coefficients": np.round(model.coefficients.detach().numpy(), 7).tolist()}


if __name__ == "__main__":
    import json
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(2) as pool:
        models = dict(zip(bench.NAMES, pool.map(fitted, bench.NAMES)))
    (ROOT / "src" / "dpdtk" / "amplifiers.json").write_text(json.dumps(models) + "\n", encoding="utf-8")
