"""Power amplifier and predistorter as Sionna PHY blocks (Sionna 2.x, PyTorch).

Signals have shape [..., time]; each line along time is one continuous signal that starts from
silence. Full scale is 1.0, so scale Sionna's unit-power signals first.

- Polynomial: any sparse GMP; differentiable, can be trained or fitted
- Amplifier: a Polynomial fitted to a recording of a real amplifier
- IntegerPredistorter: a `gmp_design.h`, with the same integers as the C program

日本語
------
Sionna（5G・6Gの電波をパソコンの中でまねる、無料の道具）で使える部品です。

- Polynomial: 「信号×強さの何乗か」に係数を掛けて足す計算（しぼったGMP）。学習もできる
- Amplifier: 本物のアンプの記録に合わせた「まねアンプ」。強い信号ほどゆがむ
- IntegerPredistorter: 整数だけのDPD。C言語のプログラムと、同じ答えを出す

信号の大きさは1.0までです。Sionnaの信号は平均の強さが1なので、先に小さくしてから入れます。
"""

import json
import re
from pathlib import Path

import torch
from sionna.phy import Block

from .backbones import SparseGMP, delay
from .integer import INPUT_BITS

AMPLIFIERS = json.loads((Path(__file__).parent / "amplifiers.json").read_text(encoding="utf-8"))


def limited(x, peak=1.0):
    """Hold the envelope at `peak`, keep the phase. / 強すぎる信号を、向きを変えずに弱める"""
    return x * torch.clamp(peak / torch.clamp(x.abs(), min=1e-12), max=1.0)


class Polynomial(Block):
    """Sum of coefficient * x(n-q) |x(n-m)|^k over terms (k, q, m); terms default to "change nothing".

    :param trainable: `True` makes the coefficients parameters for an optimizer.

    日本語: termsは使う項の一覧、coefficientsは係数。trainableをTrueにすると学習できる。
    """

    def __init__(self, terms, coefficients=None, trainable=False, precision=None, device=None):
        super().__init__(precision=precision, device=device)
        self.model = SparseGMP(terms)
        self.model.reset_parameters()
        if coefficients is not None:
            self._set(torch.as_tensor(coefficients))
        self.model.coefficients.requires_grad_(trainable)
        self.to(self.device)

    def _set(self, coefficients):
        with torch.no_grad():
            self.model.coefficients.copy_(torch.view_as_real(coefficients.to(torch.complex128)))

    def fit(self, z, x, ridge=1e-9):
        """Least squares: make the block turn z into x. For a DPD, z is the amplifier output.

        日本語: zを入れたらxが出るように、係数を1回の計算で求める。DPDにするときは、
        zに「アンプから出た信号」、xに「アンプに入れた信号」を渡す。
        """
        z, x = (torch.as_tensor(v).to(self.device, torch.complex128) for v in (z, x))
        a = self.model.basis(z).flatten(0, -2)
        size = torch.linalg.vector_norm(a, dim=0)
        a = a / size
        square = a.mH @ a + ridge * torch.eye(a.shape[1], device=a.device)
        self._set(torch.linalg.solve(square, a.mH @ x.flatten()) / size)
        return self

    def call(self, x):
        return self.model.predistort(x)


class Amplifier(Polynomial):
    """Baseband model of a measured amplifier; the input is limited to 1.0.

    name: "apa200" (200 MHz signal at 983.04 MS/s) or "dpa160" (160 MHz at 640 MS/s). Valid only near
    the recording: same sample rate, at most the same bandwidth, and an RMS level up to
    AMPLIFIERS[name]["recording_rms"]. Scaled so that with an ideal DPD the total gain is 1; without
    DPD, weak signals come out a little stronger than that.
    日本語: 記録にある2台のアンプの「まね役」。正しくまねできるのは、記録と同じ標本化周波数（1秒あたりの
    点の数）で、信号の幅と平均の強さが記録以下のときだけ。DPDで完全に直すと、入れた信号と同じ大きさになる。
    """

    def __init__(self, name="apa200", trainable=False, precision=None, device=None):
        spec = AMPLIFIERS[name]
        coefficients = torch.view_as_complex(torch.tensor(spec["coefficients"], dtype=torch.float64))
        super().__init__(spec["terms"], coefficients, trainable, precision, device)
        self.sample_rate, self.bandwidth = spec["sample_rate_hz"], spec["bandwidth_hz"]

    def call(self, x):
        return super().call(limited(x))


def read_design(path):
    """Numbers and tables of a gmp_design.h. / 設計のファイルから、数字と表を読む"""
    path = Path(path).expanduser()
    text = (path / "gmp_design.h" if path.is_dir() else path).read_text(encoding="utf-8")
    design = {k: int(v) for k, v in re.findall(r"#define DPD_(\w+) (-?\d+)", text)}
    for name, body in re.findall(r"DPD_(\w+)\[\w+\]\[\d\] = \{(.*?)\};", text, re.S):
        design[name] = [[int(v) for v in row.split(",")] for row in re.findall(r"\{([^{}]+)\}", body)]
    if not {"BITS", "SHIFT", "PEAK", "PRODUCT", "TERM", "WEIGHT"} <= design.keys():
        raise ValueError(f"{path} is not a gmp_design.h / 設計のファイルではありません")
    return design


class IntegerPredistorter(Block):
    """Integer-only sparse GMP; gives the same integers as `gmp_dpd.c`. No gradient.

    :param design: `gmp_design.h` or its folder.

    日本語: 設計のファイルを読み、C言語のプログラムと同じ計算を、たくさんの信号に同時にする。
    """

    def __init__(self, design, precision=None, device=None):
        super().__init__(precision=precision, device=device)
        self.design = read_design(design)

    @staticmethod
    def _round(v, shift):
        """v / 2^shift to nearest, halves away from zero. / けたをずらして四捨五入"""
        return torch.sign(v) * ((v.abs() + ((1 << shift) >> 1)) >> shift)

    def _clip(self, v):
        high = 1 << (self.design["BITS"] - 1)
        return v.clamp(-high, high - 1)

    @staticmethod
    def _root(v):
        """Integer square root to nearest. / 整数の平方根"""
        r = torch.sqrt(v.double()).long()
        r = r - (r * r > v).long()
        return r + (v - r * r > r).long()

    def call(self, x):
        d, full = self.design, self.design["BITS"] - 1
        top = 1 << (INPUT_BITS - 1)
        # Last axis: I and Q. / 最後の軸は、IとQ
        pair = torch.round(torch.view_as_real(x.resolve_conj()) * top).clamp(-top, top - 1).long()
        pair = self._clip(self._round(pair, INPUT_BITS - d["BITS"]))
        late = lambda v, n: delay(v.movedim(-1, 0), n).movedim(0, -1)
        powers = [None, self._root((pair**2).sum(-1)).clamp(max=1 << full)]
        for _ in range(d["POWERS"] - 1):
            powers.append(self._round(powers[-1] * powers[1], full))
        lines = [self._clip(self._round((late(pair, max(-gap, 0)) * delay(powers[k], max(gap, 0))[..., None]) << gain, full))
                 for k, gap, gain in d["PRODUCT"]] + [pair]
        total = torch.zeros_like(pair)
        for (line, n), (re_, im) in zip(d["TERM"], d["WEIGHT"]):
            v = late(lines[line], n)
            i, q = v.unbind(-1)
            total += torch.stack([re_ * i - im * q, re_ * q + im * i], -1)
        y = self._clip(self._round(total, d["SHIFT"]))
        size = self._root((y**2).sum(-1, keepdim=True))
        y = torch.where(size > d["PEAK"], torch.sign(y) * ((y.abs() * d["PEAK"]) // size.clamp(min=1)), y)
        return torch.view_as_complex((y.to(self.dtype) / (1 << full)).contiguous())
