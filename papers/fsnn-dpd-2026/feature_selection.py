"""Choose the terms of the sparse GMP by orthogonal matching pursuit (OMP).

The paper's own feature pipeline (LASSO, then MRMR ranking) is not included, because its features
rely on phase normalization, which is patented; see the README. Its results stay in results/.

日本語
------
「しぼったGMP」に使う項（計算の材料）を選ぶファイルです。まだ直せていない残りに、いちばん
効く項を1つずつ足していきます。この仕事は前もって1回だけ行います。

論文の材料の選び方（LASSOとMRMR）は、特許のある「向きをそろえる」計算を使うので、ここには
入れていません。くわしくは説明書を見てください。その結果は results/ に残しています。
"""

import json

import numpy as np
import torch

from dpdtk import backbones

EDGE = 200  # samples skipped at the start / 使わない先頭の点


def delay(x, d):
    return backbones.delay(torch.as_tensor(x), d).numpy()


def omp(columns, targets, top):
    """Orthogonal matching pursuit: always add the column that explains most of what is left.

    It is a classic method, also for DPD (Becerra et al., 2018).
    日本語: まだ当てられていない残りを、いちばんよく説明できる材料を順番に足す方法。
    昔から知られている方法で、新しい発明ではない。
    """
    x = np.array(columns)
    rest = np.stack(targets, 1)
    chosen = []
    for _ in range(min(top, x.shape[1])):
        gain = (np.abs(x.conj().T @ rest) ** 2).sum(1) / np.maximum((np.abs(x) ** 2).sum(0), 1e-6 * len(x))
        gain[chosen] = -1
        best = int(np.argmax(gain))
        chosen.append(best)
        q = x[:, best] / np.linalg.norm(x[:, best])
        # Remove what this column explains from everything. / 説明できた分を全部から引く
        x -= np.outer(q, q.conj() @ x)
        rest = rest - np.outer(q, q.conj() @ rest)
    return chosen


def _training(bench, memory, samples):
    """Measured output and input of the training part. / 練習用の、本物の記録"""
    cut = slice(max(memory, EDGE), max(memory, EDGE) + samples)
    return bench.y["train"] / bench.gain, bench.x["train"], cut


def select_terms(bench, memory=20, orders=6, top=60, samples=15000):
    """GMP terms ranked by OMP, for the sparse polynomial. No network, no phase removal.

    日本語: 昔からあるGMPの項を、OMPで役に立つ順に並べる。AIは使わない。
    """
    z, x, cut = _training(bench, memory, samples)
    a = np.abs(z)
    book = [(0, q, q) for q in range(memory)]
    book += [(k, q, m) for k in range(1, orders + 1) for q in range(memory) for m in range(memory)]
    waves = [delay(z, q)[cut].astype(np.complex64) for q in range(memory)]
    tops = {(k, m): (delay(a, m)[cut] ** k).astype(np.float32) for k in range(1, orders + 1) for m in range(memory)}
    x_all = np.stack([waves[q] * tops[k, m] if k else waves[q] for k, q, m in book], 1)
    x_all /= np.linalg.norm(x_all, axis=0)
    return [book[i] for i in omp(x_all.astype(np.complex64), [x[cut]], top)]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from dpdtk import bench

    for name in sys.argv[1:] or bench.NAMES:
        path = Path(__file__).parent / "results" / f"features_{name}.json"
        # The paper's rankings in the file are kept. / 論文の方法の順番は、前の結果を残す
        lists = {**json.loads(path.read_text()), "gmp_terms": select_terms(bench.load(name))}
        bench.save_json(path, lists)
        print(name, lists["gmp_terms"][:5])
