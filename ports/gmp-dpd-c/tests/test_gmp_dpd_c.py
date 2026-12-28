"""Checks for the integer predistorter and its C program. / 整数版とC言語版の答え合わせ"""

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("opendpd")
HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE))

from dpdtk import integer
from dpdtk.backbones import SparseGMP

TERMS = [(0, 0, 0), (2, 0, 0), (0, 3, 3), (1, 4, 0), (3, 0, 5), (6, 1, 0), (2, 5, 5)]
needs_c = pytest.mark.skipif(not shutil.which("cc"), reason="no C compiler / Cコンパイラがない")


def model():
    """A made-up mild predistorter. / 答え合わせ用の、かんたんなDPD"""
    rng = np.random.default_rng(1)
    m = SparseGMP(TERMS)
    x = signal(4000)
    want = x + 0.1 * x * np.abs(x) ** 2 + 0.05 * np.roll(x, 3)
    return m.fit(x, want + 1e-4 * rng.standard_normal(len(x)))


def signal(n):
    v = np.random.default_rng(0).uniform(-0.65, 0.65, (n, 2)) @ [1, 1j]
    return v / max(np.abs(v).max(), 1)


def hard(n=2000):
    rng = np.random.default_rng(2)
    return np.vstack([rng.choice([-32768, 32767], (n, 2)), rng.integers(-32768, 32768, (n, 2))]).astype(np.int16)


def design(bits):
    return integer.IntegerGMP(model(), bits)


def test_root_is_exact():
    v = np.concatenate([np.arange(70000), [2**23 - 1, 2**23, 2**24 - 1]])
    assert np.array_equal(integer.root(v), np.floor(np.sqrt(v) + 0.5))


def test_halves_round_away_from_zero():
    assert integer.shift_round([5, 6, 7, -5, -6, -7, 3], 2).tolist() == [1, 2, 2, -1, -2, -2, 1]
    assert integer.shift_round([5, -5], 0).tolist() == [5, -5]


def test_more_bits_come_closer_to_floating_point():
    m, x = model(), signal(3000)
    exact = m.run(x)
    error = [np.sqrt(np.mean(np.abs(design(b).predistort(x) - exact) ** 2)) for b in (8, 10, 12)]
    assert error[0] > 3 * error[1] > 9 * error[2] and error[2] < 1e-3


def test_level_never_exceeds_the_peak():
    d = integer.IntegerGMP(model(), 8, 0.8)
    assert np.hypot(*d.run(hard()).T).max() <= d.peak + 0.5


def test_look_ahead_is_refused():
    with pytest.raises(ValueError):
        integer.IntegerGMP(SparseGMP([(0, 0, 0), (1, 0, -1)]), 8)


@needs_c
@pytest.mark.parametrize("bits", [6, 8, 12])
def test_c_gives_the_same_bits(bits, tmp_path):
    """Any block length, also for inputs that hit every limit; no undefined behaviour.

    日本語: 区切りの長さを変えても、いじわるな入力でも、Python版と全部同じ答えになる。
    """
    d = design(bits)
    folder = d.export(tmp_path)
    x = np.vstack([integer.to_input(signal(3000)), hard()])
    want = d.run(x)
    for block in (1, 7, 64):
        flags = ("-O1", f"-DDPD_BLOCK={block}", "-fsanitize=undefined,address", "-fno-sanitize-recover=all")
        got, _ = integer.run_c(integer.compile_c(folder, tmp_path / "dpd", flags), x)
        assert np.array_equal(got, want)


@needs_c
def test_ready_made_designs_compile(tmp_path):
    ready = sorted((HERE / "designs").glob("*/gmp_design.h"))
    assert ready
    for i, header in enumerate(ready):
        folder = design(8).export(tmp_path / str(i))
        shutil.copy(header, folder / "gmp_design.h")
        out, _ = integer.run_c(integer.compile_c(folder, folder / "dpd"), integer.to_input(signal(500)))
        bits = int(re.search(r"DPD_BITS (\d+)", header.read_text())[1])
        assert np.abs(out).max() < 2 ** (bits - 1) and np.abs(out).max() > 2 ** (bits - 3)
