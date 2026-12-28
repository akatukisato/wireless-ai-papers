"""Score, compare and time the integer predistorter and its C program. Writes results.json.

For both amplifiers: floating point against the integer reference (dpdtk.integer), and the C
program against the reference, bit by bit. Also writes the ready-made designs in designs/.

    python run_experiments.py

日本語
------
整数だけのDPDと、C言語のプログラムを調べるファイルです。

1. 小数で計算したときと、成績をくらべる
2. C言語の答えが、Python版の答えと1つもちがわないかを確かめる
3. C言語の速さとメモリを測る
4. すぐ使える設計（係数）を designs/ に書き出す
"""

import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dpdtk import bench, integer
from dpdtk.backbones import SparseGMP

HERE = Path(__file__).parent
FEATURES = HERE.parents[1] / "papers" / "fsnn-dpd-2026" / "results"
TERMS = {"apa200": (12, 30), "dpa160": (12, 30)}
READY = {("apa200", 30, 12), ("dpa160", 12, 10)}
FLAGS = ["-O3", "-march=native"]
# clang remarks on some new processors; it is not about our code. / プログラムとは関係のない注意を消す
QUIET = {"clang": ("-Wno-invalid-feature-combination",)}


def fitted(name, terms):
    test_bed = bench.load(name)
    chosen = json.loads((FEATURES / f"features_{name}.json").read_text())["gmp_terms"][:terms]
    (z, x), _ = test_bed.training("model")
    return SparseGMP(chosen).fit(z[:30000], x[:30000])


def hard_inputs():
    """Inputs that reach every limit. / 上限にぶつかる、いじわるな入力"""
    rng = np.random.default_rng(0)
    corners = rng.choice([-32768, 32767], (3000, 2))
    return np.vstack([corners, rng.integers(-32768, 32768, (3000, 2)), rng.integers(-3, 4, (500, 2))]).astype(np.int16)


def compilers():
    return [c for c in ("gcc", "clang") if shutil.which(c)]


def measure(name, model, terms, bits):
    test_bed = bench.load(name)
    dpd = integer.IntegerGMP(model, bits, test_bed.peak)
    samples = integer.to_input(test_bed.x["test"])
    want, hard = dpd.run(samples), hard_inputs()
    row = {"amplifier": name, "terms": terms, "bits": bits, "shaped": False,
           **test_bed.score(want @ [1, 1j] / dpd.high), "memory_bits": dpd.memory(), "sum_bits": dpd.sum_bits,
           "same": True, "ns": {}}
    with tempfile.TemporaryDirectory() as work:
        folder = dpd.export(work)
        for compiler in compilers():
            for block in (64, 1):
                program = integer.compile_c(folder, Path(work) / "dpd", (*FLAGS, *QUIET.get(compiler, ()), f"-DDPD_BLOCK={block}"),
                                            compiler)
                got, _ = integer.run_c(program, samples)
                row["same"] &= np.array_equal(got, want) and np.array_equal(integer.run_c(program, hard)[0], dpd.run(hard))
                row["ns"][f"{compiler}, block {block}"] = min(integer.run_c(program, samples, 5)[1] for _ in range(3))
        row["arm"] = arm_size(folder)
    if (name, terms, bits) in READY:
        ready = HERE / "designs" / f"{name}_{bits}bit"
        ready.mkdir(parents=True, exist_ok=True)
        (ready / "gmp_design.h").write_text(dpd.header(), encoding="utf-8")
    return row


def arm_size(folder):
    """Bytes on a Cortex-M4: program with tables, and state. None without the compiler.

    日本語: 小さなマイコン（Cortex-M4）用にしたときの、プログラムとメモリの大きさ。動かしてはいない。
    """
    if not shutil.which("arm-none-eabi-gcc"):
        return None
    probe = Path(folder) / "probe.c"
    probe.write_text('#include "gmp_dpd.h"\ndpd_state state;\n')
    size = {}
    for source in ("gmp_dpd.c", "probe.c"):
        subprocess.run(["arm-none-eabi-gcc", "-mcpu=cortex-m4", "-mthumb", "-std=c99", "-Os", "-DDPD_BLOCK=1", "-c",
                        str(Path(folder) / source), "-o", str(Path(folder) / "arm.o")], check=True)
        text = subprocess.run(["arm-none-eabi-size", str(Path(folder) / "arm.o")], check=True, capture_output=True, text=True)
        size[source] = [int(v) for v in text.stdout.splitlines()[1].split()[:3]]
    return {"program_bytes": sum(size["gmp_dpd.c"][:2]), "state_bytes": size["probe.c"][2]}


def main():
    rows = []
    for name, sizes in TERMS.items():
        for terms in sizes:
            model = fitted(name, terms)
            rows.append({"amplifier": name, "terms": terms, "bits": None, "shaped": False, "operations": model.operations(),
                         **bench.load(name).score(model.run(bench.load(name).x["test"]))})
            for bits in (12, 10, 8):
                rows.append(measure(name, model, terms, bits))
                r = rows[-1]
                print(name, terms, bits, f"{r['aclr_db']:.1f}", r["same"], r["ns"], r["arm"], flush=True)
    cpu = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in l), "")
    path = HERE / "results.json"
    # Rows of the unpublished rounding method are kept as they are. / 公開していない丸め方の結果は、そのまま残す
    rows += [r for r in json.loads(path.read_text())["rows"] if r["shaped"]]
    bench.save_json(path, {"cpu": cpu or platform.processor(), "flags": FLAGS, "rows": rows})


if __name__ == "__main__":
    main()
