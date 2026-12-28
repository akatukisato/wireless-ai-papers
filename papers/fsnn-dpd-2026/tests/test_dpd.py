"""Checks for the OpenDPD add-on. / 答え合わせ

Needs the "dpd" extra (OpenDPD and PyTorch); skipped without it.
日本語: OpenDPDが入っていないときは、このファイルのテストは飛ばす。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("opendpd")
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))

import feature_selection as fs
from dpdtk import bench, register
from dpdtk.backbones import GainNet, SparseGMP, build, terms
from dpdtk.fixedpoint import Rounder, limit
from dpdtk.net import Net


class MadeUp:
    """A small invented amplifier with memory. / 小さな、作り物のアンプ"""

    def __init__(self, n=6000, share=0.2):
        rng = np.random.default_rng(0)

        def signal():
            spectrum = rng.normal(size=n) + 1j * rng.normal(size=n)
            spectrum[np.abs(np.fft.fftfreq(n)) > share / 2] = 0
            s = np.fft.ifft(spectrum)
            return s / np.abs(s).max()

        self.x = {p: signal() for p in ("train", "val", "test")}
        self.y = {p: self.amplify(v) for p, v in self.x.items()}
        self.gain = np.vdot(self.x["train"], self.y["train"]) / np.vdot(self.x["train"], self.x["train"])

    @staticmethod
    def amplify(u):
        v = u * (1 - (0.25 + 0.1j) * np.abs(u) ** 2)
        return v + 0.05 * np.roll(v, 1) * np.abs(np.roll(u, 1))

    def fit(self, model, **options):
        pair = lambda p: (self.y[p] / self.gain, self.x[p])
        return model.fit(*pair("train"), val=pair("val"), **options)

    def improvement(self, model):
        """dB gained by a predistorter. / 何dB良くなったか"""
        x = self.x["test"]
        want = self.gain * x
        return bench.nmse(self.amplify(x), want) - bench.nmse(self.amplify(limit(model.run(x))), want)


@pytest.fixture(scope="module")
def world():
    return MadeUp()


def test_mp_cost_matches_table_one():
    """C = 3 + 7 + 2(P - 1) + 8MP - 2. / 論文の表Iの式と同じになる"""
    orders, memory = 5, 4
    assert SparseGMP(terms(orders, memory)).cost()["paper_flops"] == 10 + 2 * (orders - 1) + 8 * orders * memory - 2


def test_omp_finds_the_true_columns():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 40))
    assert set(fs.omp(x, [3 * x[:, 7] - 2 * x[:, 21]], 2)) == {7, 21}


@pytest.mark.parametrize("mixed", [False, True])
def test_gradient(mixed):
    """J'e equals the numerical slope. / 直す向きの計算が正しいか、数字で確かめる"""
    rng = np.random.default_rng(3)
    net = Net((3, 4, 4 if mixed else 2), 0)
    net.w = [w + rng.normal(size=w.shape) * 0.3 for w in net.w]
    v, target = rng.normal(size=(30, 3)), rng.normal(size=(30, 2))
    mix = rng.normal(size=(30, 2, 4)) if mixed else None
    _, slope, _ = net.normal_equations(v, target, mix)
    base = net.w
    for i in (0, 5, len(slope) - 1):
        d = np.zeros(len(slope))
        d[i] = 1e-5
        errors = []
        for sign in (1, -1):
            net.w = base
            net.w = net.step(sign * d)
            errors.append(net.error(v, target, mix))
        assert np.isclose(slope[i], -(errors[0] - errors[1]) / 4e-5, rtol=1e-3)
    net.w = base


def test_every_method_reduces_distortion(world):
    world_only = type("Bench", (), {"x": world.x, "y": world.y, "gain": world.gain})
    models = [SparseGMP(terms(5, 3)), SparseGMP(fs.select_terms(world_only, memory=4, orders=4, top=8, samples=4000)),
              GainNet(3, 2, (6,))]
    for model in models:
        assert world.improvement(world.fit(model, steps=30)) > 5, type(model).__name__


def test_training_and_use_agree(world):
    """The network fitted in NumPy is the one PyTorch runs. / 育てたAIと、使うAIが同じ"""
    model = world.fit(GainNet(3, 2, (4,)), steps=5)
    v = np.random.default_rng(4).normal(size=(50, 3))
    assert np.allclose(model._net()(v), model.network(torch.as_tensor(v)).detach().numpy())


def test_phase_does_not_matter(world):
    """Turning the input turns the output equally. / 入力を回すと、出力も同じだけ回る"""
    x, turn = world.x["test"], np.exp(0.7j)
    model = world.fit(GainNet(2, 2, (4,)), steps=5)
    assert np.allclose(model.run(x * turn), model.run(x) * turn)


@pytest.mark.parametrize("model", [GainNet(3, 2, (6,)), SparseGMP([(0, 0, 0), (1, 1, 0), (2, 0, 1), (2, 1, 2), (1, 0, -1)])])
def test_more_bits_are_closer(world, model):
    world.fit(model, steps=20)
    x = world.x["test"]
    errors = [bench.nmse(model.run(x, Rounder(b)), limit(model.run(x))) for b in (8, 12, 16)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < -60


def test_dense_terms_equal_opendpds_gmp():
    """Same columns, cost and weight count as OpenDPD's gmp_ls. / OpenDPDのGMPと同じになる"""
    from opendpd.core import arena_ops, polynomial

    sizes = dict(Ka=3, La=4, Kb=2, Lb=3, Mb=2, Kc=2, Lc=3, Mc=2)
    x = np.random.default_rng(5).normal(size=(50, 2)) @ [1, 1j]
    model = SparseGMP(terms(3, 4, 2, 3, 2, 2))
    assert np.allclose(model.basis(torch.as_tensor(x)).numpy(), polynomial.gmp_basis(x, **sizes))
    ours, theirs = model.operations(), arena_ops.count("gmp_ls", {**sizes, "rcond": 0})
    assert ours["ops"] <= theirs["ops"] and model.parameter_count == 2 * polynomial.coefficient_count("gmp_ls", sizes)


@pytest.mark.parametrize("name", register.NAMES)
def test_opendpd_can_train_our_backbones(name):
    """One gradient step through OpenDPD's cascade lowers the error. / OpenDPDの道具で練習できる"""
    register.add()
    from opendpd.core.arena_engine import ArenaCascade, build_model

    torch.manual_seed(0)
    test_bed = bench.load("apa200")
    model = build_model(name, {})
    cascade = ArenaCascade(model, test_bed.condition.teacher, test_bed.peak)
    x = torch.tensor(bench.pairs(test_bed.x["train"][:3200])).reshape(16, 200, 2)
    want = test_bed.gain * x[:, 50:150]
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(15):
        loss = ((cascade(x) - want) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]


def test_opendpd_command_line_lists_our_backbones():
    register.add()
    from arguments import build_parser

    args = build_parser().parse_args(["--DPD_backbone", "gainnet"])
    assert args.DPD_backbone == "gainnet"


def test_matches_opendpds_published_gmp():
    """Fitting and scoring reproduce the published 500-parameter GMP row, windowed or streamed.

    日本語: OpenDPDが公開しているGMPの成績と、同じ数字が出る。
    """
    from opendpd.core import arena_engine

    test_bed = bench.load("apa200")
    model = SparseGMP(terms(5, 14, 3, 12, 3, 2)).fit(*test_bed.training("model")[0])
    got = test_bed.score(model.run(test_bed.x["test"]))
    for key, value in {"aclr_db": -46.2461, "evm_db": -47.5464, "nmse_db": -36.9978}.items():
        assert np.isclose(got[key], value, atol=3e-3), key
    judged = arena_engine.judge_case(test_bed.condition, model, "gmp_ls")["judges"][0]
    assert np.isclose(judged["evm_db"], got["evm_db"], atol=0.02)


def test_default_designs_build():
    for name, design in register.DESIGNS.items():
        model = build(name, definition=json.dumps(design))
        assert model(torch.randn(2, 60, 2)).shape == (2, 60, 2)
        assert build(name, definition=None).parameter_count == model.parameter_count
