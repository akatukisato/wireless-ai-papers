"""Predistorters that OpenDPD does not have, written as OpenDPD backbones.

Each takes (batch, time, 2) I/Q and returns the same shape, so OpenDPD can train it through
its amplifier model, and each can also be fitted in one go by indirect learning (`fit`).
The design is given as a small JSON text, OpenDPD's "definition" parameter.

- SparseGMP: a generalized memory polynomial that keeps only the listed terms
- GainNet: our addition without phase normalization; a network reads only envelopes and
  outputs complex gains for the delayed samples

The phase-normalized networks of the paper (PNN, FSNN) are not included, because of a patent; see the
paper's README.

日本語
------
OpenDPDにまだない、2つのDPDの部品です。どれもOpenDPDの部品と同じ形なので、OpenDPDの
練習の道具でも、成績の道具でも、そのまま使えます。

- SparseGMP: 昔からあるGMPのうち、役に立つ項だけを使う
- GainNet: 信号の強さだけを見て「何倍にするか」を答える。向きをそろえる部品を使わない

論文のPNNとFSNNは、向きをそろえる部品に特許があるため、入れていません。論文の説明書を見てください。
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .fixedpoint import limit
from .net import Net, train

FIT_EDGE = 200  # samples skipped at both ends when fitting / 練習に使わない両端


def delay(x, d):
    """x(n - d) along the last axis, zero outside. / 信号をdだけ遅らせる（マイナスなら先の値）"""
    if d == 0:
        return x
    out = torch.zeros_like(x)
    if d > 0:
        out[..., d:] = x[..., :-d]
    else:
        out[..., :d] = x[..., -d:]
    return out


def amplitude(z):
    """|z| with a finite gradient at zero. / 信号の強さ"""
    return torch.sqrt(z.real**2 + z.imag**2 + 1e-24)


def _numpy(v):
    return v.detach().cpu().numpy()


class Backbone(nn.Module):
    """What the four share. `z` is complex with time last. / 4つに共通の形"""

    def forward(self, x, h_0=None):
        return torch.view_as_real(self.predistort(torch.view_as_complex(x.contiguous()))).to(x.dtype)

    def run(self, x, quant=None):
        """Predistort one record of complex samples, floating point or integer.

        日本語: 1本の記録を最初から最後まで続けて直す。quantを渡すと整数で計算する。
        """
        if quant is not None:
            return self.integer(x, quant)
        with torch.no_grad():
            return _numpy(self.predistort(torch.as_tensor(x, dtype=torch.complex128)))

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def ledger(self):
        from opendpd.core.arena_ops import Ledger

        return Ledger()


def terms(orders, memory, cross_orders=0, cross_memory=0, lag=0, lead=0):
    """(power, signal delay, envelope delay) of every term, in OpenDPD's gmp_ls order.

    日本語: GMPの項の一覧。並び順はOpenDPDのGMPと同じ。
    """
    out = [(k, q, q) for k in range(orders) for q in range(memory)]
    for sign, reach in ((1, lag), (-1, lead)):
        out += [(k, q, q + sign * m) for k in range(1, cross_orders + 1) for q in range(cross_memory)
                for m in range(1, reach + 1)]
    return out


class SparseGMP(Backbone):
    """Sum of coefficient * x(n-q) |x(n-m)|^k over the listed (k, q, m).

    日本語: 選ばれた項だけに係数を掛けて足す。AIではないので、係数は1回の計算で求まる。
    """

    def __init__(self, terms):
        super().__init__()
        self.terms = [tuple(t) for t in terms]
        self.coefficients = nn.Parameter(torch.zeros(len(self.terms), 2, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(len(self.terms), dtype=torch.float64))

    def reset_parameters(self):
        """Start as "change nothing". / 「何も直さない」から始める"""
        with torch.no_grad():
            self.coefficients.zero_()
            if (0, 0, 0) in self.terms:
                self.coefficients[self.terms.index((0, 0, 0)), 0] = 1

    def basis(self, z):
        a = amplitude(z)
        waves = {q: delay(z, q) for _, q, _ in self.terms}
        tops = {(k, m): delay(a, m) ** k for k, _, m in self.terms if k}
        return torch.stack([waves[q] * tops[k, m] if k else waves[q] for k, q, m in self.terms], -1)

    def predistort(self, z):
        return self.basis(z) @ torch.view_as_complex(self.coefficients).to(z.dtype)

    def fit(self, z, x, rcond=1e-4, **_):
        """Closed-form least squares by OpenDPD. / OpenDPDの計算で、係数を1回で求める"""
        from opendpd.core.polynomial import fit_least_squares

        columns = lambda s: _numpy(self.basis(torch.as_tensor(s, dtype=torch.complex128)))
        phi = columns(z)
        coef, _ = fit_least_squares(phi, x, rcond)
        # In use the input is the clean signal, which peaks higher than z. / 使うときの最大値も見る
        both = np.concatenate([phi, columns(x)])
        with torch.no_grad():
            self.coefficients.copy_(torch.view_as_real(torch.as_tensor(coef)))
            self.scale.copy_(torch.as_tensor(1.02 * np.maximum(np.abs(both.real).max(0), np.abs(both.imag).max(0))))
        return self

    def integer(self, x, quant):
        """Each column is stored with its own scale. / 列ごとに目盛りの大きさを決める"""
        x = quant.signal(x)
        scale, coef = _numpy(self.scale), _numpy(torch.view_as_complex(self.coefficients))
        columns = self.integer_columns(x, quant, scale)
        return quant.final(limit(columns @ quant(coef * scale)))

    def products(self):
        """{(k, m - q): longest delay needed}: the products that must really be computed.

        日本語: 本当に計算が要る掛け算の種類。少し前に計算した値は、メモリから読めばよい。
        """
        out = {}
        for k, q, m in self.terms:
            if k:
                out[k, m - q] = max(out.get((k, m - q), 0), min(q, m))
        return out

    def integer_columns(self, x, quant, scale):
        """Rounded columns. A product is rounded once and then only delayed. / 丸めた材料

        日本語: 同じ材料の「少し前の値」は、丸めた値をメモリから読む。だから丸めは1回だけ。
        """
        a = np.abs(x)
        shift = lambda s, d: _numpy(delay(torch.as_tensor(s), d))
        top = {}
        for i, (k, q, m) in enumerate(self.terms):
            top[k, m - q] = max(top.get((k, m - q), 0), scale[i])
        kinds = [t for t in top if t[0]]
        size = np.array([top[t] for t in kinds])
        raw = [x * shift(a, gap) ** k if gap >= 0 else shift(x, -gap) * a**k for k, gap in kinds]
        made = dict(zip(kinds, (quant.signal(np.stack(raw, 1), size)).T)) if kinds else {}
        out = []
        for i, (k, q, m) in enumerate(self.terms):
            out.append(shift(x if k == 0 else made[k, m - q], min(q, m) if k else q) / scale[i])
        return np.stack(out, 1)

    def operations(self):
        """OpenDPD's counting rules, with distinct products counted once. / OpenDPDの数え方"""
        from opendpd.core.arena_ops import _polynomial

        return _polynomial(self.ledger(), [k for k, _, _ in self.terms], len(self.products()), len(self.terms)).total()

    def cost(self):
        """Extra numbers: the paper's FLOPs (Table I), memory, look-ahead. / 論文の数え方とメモリ"""
        n, made = len(self.terms), self.products()
        powers = max(k for k, _, _ in self.terms)
        reach = max(max(q, m) for _, q, m in self.terms)
        return {"paper_flops": 10 + 2 * len(made) + 8 * n - 2,
                "memory_words": 2 * n + 2 * (reach + 1) + 2 * sum(made.values())
                + powers * (max([abs(d) for _, d in made] + [0]) + 1),
                "lookahead": max(0, -min(m for _, _, m in self.terms))}


class Residual(Backbone):
    """output = input + what a small tanh network says. Subclasses choose its inputs.

    日本語: 3つのAIに共通の形。「どれだけ直すか」をAIが答え、もとの信号に足す。
    """

    outputs = 2

    def __init__(self, inputs, hidden):
        super().__init__()
        sizes = (inputs, *hidden, self.outputs)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        # Input and output scaling can be merged into the weights, so it is no extra cost.
        # 目盛り合わせは係数にまとめられるので、計算は増えない
        for name, size in (("mean", inputs), ("std", inputs), ("size", 1)):
            self.register_buffer(name, torch.zeros(size) if name == "mean" else torch.ones(size))
        for i, size in enumerate(sizes):
            self.register_buffer(f"range{i}", torch.ones(size if i < len(sizes) - 1 else 1))

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
        with torch.no_grad():  # start close to "change nothing" / 「何も直さない」から始める
            self.layers[-1].weight.mul_(0.01)
            self.layers[-1].bias.zero_()

    def network(self, v):
        for layer in self.layers[:-1]:
            v = torch.tanh(nn.functional.linear(v, layer.weight.to(v.dtype), layer.bias.to(v.dtype)))
        last = self.layers[-1]
        return nn.functional.linear(v, last.weight.to(v.dtype), last.bias.to(v.dtype))

    def combine(self, z, out, mix, turn):
        if mix is not None:
            out = (mix * out[..., None, :]).sum(-1)
        return z + self.size.to(out.dtype) * torch.complex(out[..., 0], out[..., 1]) * turn

    def predistort(self, z):
        v, mix, turn = self.inputs(z)
        return self.combine(z, self.network((v - self.mean) / self.std), mix, turn)

    def _net(self):
        net = Net([self.layers[0].in_features, *(l.out_features for l in self.layers)], 0)
        net.w = [np.vstack([_numpy(l.weight).T, _numpy(l.bias)[None]]).astype(float) for l in self.layers]
        return net

    def fit(self, z, x, val, seed=0, steps=80, start=None):
        """Learn z -> x (amplifier output -> its input) and keep what is best on val = (z, x).

        日本語: 「アンプから出た信号」から「入れた信号」を当てる練習をする。
        """
        parts, keep = [], slice(FIT_EDGE, -FIT_EDGE)
        for s, want in ((z, x), val):
            v, mix, turn = self.inputs(torch.as_tensor(s, dtype=torch.complex128))
            error = torch.view_as_real((torch.as_tensor(want) - torch.as_tensor(s)) * turn.conj())
            parts.append([_numpy(v)[keep], _numpy(error)[keep], None if mix is None else _numpy(mix)[keep]])
        mean, std = parts[0][0].mean(0), parts[0][0].std(0)
        std = np.where(std > 1e-9, std, 1)
        size = np.sqrt(np.mean(parts[0][1] ** 2))
        for p in parts:
            p[0], p[1] = (p[0] - mean) / std, p[1] / size
        net = Net((parts[0][0].shape[1], *(l.out_features for l in self.layers)), seed)
        train(net, *parts[0], parts[1], steps=steps)
        with torch.no_grad():
            for layer, w in zip(self.layers, net.w):
                layer.weight.copy_(torch.as_tensor(w[:-1].T))
                layer.bias.copy_(torch.as_tensor(w[-1]))
            for buffer, value in ((self.mean, mean), (self.std, std), (self.size, [size])):
                buffer.copy_(torch.as_tensor(value))
        return self.calibrate(z, x)

    def calibrate(self, z, x):
        """Integer ranges from the training signals and the clean input used later, plus 2 %.

        日本語: 整数の目盛りの大きさ。練習の信号と、実際に入れる信号の両方が入るように決める。
        """
        v = [(_numpy(self.inputs(torch.as_tensor(s, dtype=torch.complex128))[0]) - _numpy(self.mean))
             / _numpy(self.std) for s in (z, x)]
        inside, out = self._net().layers(np.vstack(v))
        ranges = [np.maximum(1.02 * np.abs(a[:, :-1]).max(0), 1e-9) for a in inside] + [[1.02 * np.abs(out).max()]]
        with torch.no_grad():
            for i, r in enumerate(ranges):
                getattr(self, f"range{i}").copy_(torch.as_tensor(r))
        return self

    def integer(self, x, quant):
        z = torch.as_tensor(quant.signal(x), dtype=torch.complex128)
        v, mix, turn = self.inputs(z)
        v = (_numpy(v) - _numpy(self.mean)) / _numpy(self.std)
        ranges = [_numpy(getattr(self, f"range{i}")).astype(float) for i in range(len(self.layers) + 1)]
        out = torch.as_tensor(self._net().quantized(v, quant, ranges))
        return quant.final(limit(_numpy(self.combine(z, out, mix, turn))))

    def _dense(self, ledger):
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            ledger.dense(f"layer {i + 1}", layer.in_features, layer.out_features, tanh=0 if last else layer.out_features)
        return ledger

    def _paper_layers(self):
        """Table I of the paper: 2 I O per layer and 10 per tanh. / 論文の表Iの数え方"""
        return sum(2 * l.in_features * l.out_features for l in self.layers) + 10 * sum(
            l.out_features for l in self.layers[:-1])


class GainNet(Residual):
    """out = z(n) + sum_d gain_d(envelopes) z(n-d); no phase is ever removed or restored.

    日本語: 強さだけを見て「何倍にするか」を決め、もとの信号に掛ける。向きは変えない。
    """

    def __init__(self, envelopes, taps, hidden):
        self.outputs = 2 * taps
        super().__init__(envelopes, hidden)
        self.envelopes, self.taps = envelopes, taps

    def inputs(self, z):
        a = amplitude(z)
        v = torch.stack([delay(a, d) for d in range(self.envelopes)], -1)
        waves = [delay(z, d) for d in range(self.taps)]
        real = torch.stack([p for w in waves for p in (w.real, -w.imag)], -1)
        imag = torch.stack([p for w in waves for p in (w.imag, w.real)], -1)
        return v, torch.stack([real, imag], -2), torch.ones_like(z)

    def operations(self):
        ledger = self._dense(self.ledger().put("envelope", mul=2, add=1, sqrt=1))
        return ledger.put("apply the gains", mul=4 * self.taps, add=4 * self.taps).total()

    def cost(self):
        return {"paper_flops": 4 + self._paper_layers() + 8 * self.taps,
                "memory_words": self.parameter_count + 2 * self.taps + self.envelopes, "lookahead": 0}


# Default designs, chosen on amplifier A. / 名前だけで呼ばれたときの設計（アンプAで選んだもの）
DESIGNS = json.loads((Path(__file__).parent / "designs.json").read_text())
KINDS = {"sparse_gmp": SparseGMP, "gainnet": GainNet}


def build(kind, **design):
    """One backbone by name; also the entry point OpenDPD calls. / 名前と設計から部品を作る"""
    if "definition" in design:
        text = design["definition"]
        design = json.loads(text) if text else DESIGNS[kind]
    return KINDS[kind](**design)
