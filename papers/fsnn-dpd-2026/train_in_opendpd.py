"""Train our designs with OpenDPD's own Arena schedule instead of indirect learning.

Optional and meant for a PC with a GPU. The predistorter is trained through the amplifier model
(direct learning) with the settings of OpenDPD's published table, then scored the same way.
Writes results/arena_training.json. Interrupted runs continue where they stopped.

    python train_in_opendpd.py --design sparse_gmp --seed 0

日本語
------
こちらの部品を、OpenDPDの成績表とまったく同じ育て方で育てるファイルです（やらなくても、
ほかのファイルは動きます）。時間がかかるので、GPUのあるパソコン向けです。途中で止めても、
もう一度同じ命令を打てば、続きから始まります。
"""

import argparse
import json
from pathlib import Path

import torch

from dpdtk import bench, register

HERE = Path(__file__).parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design", choices=register.NAMES, default="sparse_gmp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="fewer than the Arena's, for a quick try / お試し用に回数を減らす")
    args = parser.parse_args()

    register.add()
    from opendpd.core import arena, arena_engine

    if args.epochs:
        arena.TRAINING["epochs"] = args.epochs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_bed = bench.ArenaBench(device)
    folder = HERE / "training" / f"{args.design}_seed{args.seed}_{arena.TRAINING['epochs']}"
    folder.mkdir(parents=True, exist_ok=True)
    model, info = arena_engine.train_gradient(test_bed.condition, args.design, {}, args.seed, folder,
                                              lambda _, step, text: print(text, flush=True))
    core = model.to("cpu").backbone
    score = test_bed.score(core.run(test_bed.x["test"]))
    row = {"design": args.design, "seed": args.seed, "epochs": arena.TRAINING["epochs"], "device": device,
           "minutes": info["training_seconds"] / 60, **score, "fom": test_bed.figure_of_merit(core, [score])}
    path = HERE / "results" / "arena_training.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    same = lambda r: all(r[k] == row[k] for k in ("design", "seed", "epochs"))
    bench.save_json(path, [r for r in rows if not same(r)] + [row])
    print({k: round(row[k], 2) for k in ("aclr_db", "evm_db", "minutes")}, row["fom"])
