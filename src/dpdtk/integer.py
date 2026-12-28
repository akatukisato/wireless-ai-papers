"""A sparse GMP predistorter that uses integers only, and its export to C.

`IntegerGMP` turns a fitted `SparseGMP` into tables of integers. `run` is the reference: the
C program in `c/gmp_dpd.c` gives the same output bits. There is no floating point after design.

Steps for each sample: round the 16-bit input to `bits`, take the envelope with an integer
square root, make its powers, multiply (each product is kept in `bits` bits and only delayed
afterwards), sum coefficient * product exactly, round once, limit the level.
Rounding is to nearest, halves away from zero. All scales are powers of two, so scaling is a shift.

日本語
------
整数だけで計算する「しぼったGMP」と、それをC言語に書き出す道具です。小さなチップの多くは
小数が苦手なので、足し算・掛け算・「けたをずらす」だけで計算します。

`run`がお手本です。`c/gmp_dpd.c`のプログラムは、これと1つもちがわない答えを出します。
1点ごとに、①入力を決まったビットに丸める ②強さを求める ③強さの2乗、3乗…を作る
④信号と掛ける ⑤係数を掛けて全部足す ⑥丸めて、強すぎたら弱める、の順に計算します。
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

INPUT_BITS = 16
SOURCE = Path(__file__).parent / "c"


def shift_round(v, s):
    """v / 2^s to nearest, halves away from zero. / けたをずらして四捨五入"""
    v = np.asarray(v, np.int64)
    return np.sign(v) * ((np.abs(v) + ((1 << s) >> 1)) >> s)


def root(v):
    """Integer square root, to nearest. / 整数の平方根（四捨五入）"""
    v = np.asarray(v, np.int64)
    r = np.floor(np.sqrt(v.astype(float))).astype(np.int64)
    r -= r * r > v
    r += (r + 1) * (r + 1) <= v
    return r + (v - r * r > r)


def late(v, d):
    """v(n - d), zero before the start. / dだけ前の値"""
    return v if d == 0 else np.concatenate([np.zeros_like(v[:d]), v[:-d]])


def to_input(x):
    """Complex samples of size up to 1 -> 16-bit pairs. / 小数の信号を16ビットの整数にする"""
    top = 1 << (INPUT_BITS - 1)
    return np.clip(np.rint(np.stack([x.real, x.imag], 1) * top), -top, top - 1).astype(np.int16)


class IntegerGMP:
    """model: a fitted SparseGMP. / modelは育て終わったDPD"""

    def __init__(self, model, bits, peak=1.0):
        if not 6 <= bits <= 12:
            raise ValueError("bits must be 6 to 12 / ビット数は6から12まで")
        if min(m for _, _, m in model.terms) < 0:
            raise ValueError("terms that look ahead are not supported / 先の値を使う項には対応していません")
        self.bits, self.high = bits, 1 << (bits - 1)
        self.full = bits - 1  # an envelope of 1.0 is 2^full / 強さ1.0は2のfull乗
        self.peak = min(int(peak * self.high), self.high - 1)
        coef = model.coefficients.detach().numpy() @ [1, 1j]
        scale = model.scale.detach().numpy()
        top = {}
        for (k, q, m), size in zip(model.terms, scale):
            if k:
                top[k, m - q] = max(top.get((k, m - q), 0), size)
        # Each product is enlarged by 2^gain so that it fills its bits. / 小さい値は2倍、4倍…して使う
        self.products = [(k, gap, int(min(max(np.floor(-np.log2(s)), 0), self.full))) for (k, gap), s in top.items()]
        place = {(k, gap): i for i, (k, gap, _) in enumerate(self.products)}
        # (product, or the number after the last one for the plain signal; delay) / 使う材料と、何点前の値か
        plain = len(self.products)
        self.terms = [(place[k, m - q], min(q, m)) if k else (plain, q) for k, q, m in model.terms]
        real = np.array([c / 2.0 ** (self.products[p][2] if p < plain else 0) for c, (p, _) in zip(coef, self.terms)])
        biggest = max(np.abs(real.real).max(), np.abs(real.imag).max())
        self.shift = int(np.floor(np.log2((self.high - 1) / biggest)))
        self.weights = np.rint(np.stack([real.real, real.imag], 1) * 2.0**self.shift).astype(np.int64)
        # Can products and their scaling stay within 32 bits? / 途中の値が32ビットに入るか
        self.product_bits = 2 * self.full + max([g for _, _, g in self.products], default=0) + 2
        self.powers = max([k for k, _, _ in self.products], default=0)
        gaps = [abs(g) for _, g, _ in self.products] + [d for _, d in self.terms]
        self.history = max(max(gaps), 1)  # samples to remember / 覚えておく点の数
        # The worst possible sum decides how wide the adder must be. / 足し算に要るビット数
        self.sum_bits = int(np.abs(self.weights).sum() * self.high).bit_length() + 2

    def _requantize(self, v, s):
        """Shift by s, round, clip to `bits`. / 丸める"""
        return np.clip(shift_round(v, s), -self.high, self.high - 1)

    def run(self, x):
        """16-bit pairs (n, 2) in, `bits`-bit pairs out. / 整数を入れると、整数が出る"""
        x = self._requantize(np.asarray(x, np.int64), INPUT_BITS - self.bits)
        a = np.minimum(root(np.sum(x * x, 1)), self.high)
        tops = [None, a]
        for _ in range(self.powers - 1):
            tops.append(shift_round(tops[-1] * a, self.full))
        if self.products:
            raw = [np.stack([late(x, max(-gap, 0)) * late(tops[k], max(gap, 0))[:, None] << gain], 1)
                   for k, gap, gain in self.products]
            made = self._requantize(np.concatenate(raw, 1), self.full)
        total = np.zeros_like(x)
        for (p, d), (r, i) in zip(self.terms, self.weights):
            v = late(x if p == len(self.products) else made[:, p], d)
            total += np.stack([r * v[:, 0] - i * v[:, 1], r * v[:, 1] + i * v[:, 0]], 1)
        y = self._requantize(total, self.shift)
        size = root(np.sum(y * y, 1))
        loud = size > self.peak
        y[loud] = np.sign(y[loud]) * (np.abs(y[loud]) * self.peak // size[loud, None])
        return y

    def predistort(self, x):
        """The same for complex floating-point samples of size up to 1. / 小数で入れて小数で受け取る"""
        return self.run(to_input(x)) @ [1, 1j] / self.high

    def memory(self):
        """Smallest possible memory in bits, by use. / 必要なメモリ（ビット）"""
        deep, plain = {}, len(self.products)
        for p, d in self.terms:
            deep[p] = max(deep.get(p, 0), d)
        for _, gap, _ in self.products:
            deep[plain] = max(deep.get(plain, 0), -gap)
        envelope = {}
        for k, gap, _ in self.products:
            envelope[k] = max(envelope.get(k, 0), gap)
        out = {"coefficients": 2 * len(self.terms) * self.bits, "delays": 2 * self.bits * sum(deep.values())
               + self.bits * sum(envelope.values())}
        return out

    def header(self):
        """The design as a C header. / 設計（係数など）をC言語のファイルにする"""
        table = lambda rows: ",\n    ".join("{" + ", ".join(str(int(v)) for v in r) + "}" for r in rows)
        values = {"DPD_BITS": self.bits, "DPD_SHIFT": self.shift,
                  "DPD_PEAK": self.peak, "DPD_POWERS": self.powers, "DPD_HISTORY": self.history,
                  "DPD_PRODUCTS": len(self.products), "DPD_TERMS": len(self.terms)}
        lines = ["/* Written by dpdtk.integer; do not edit. / 自動で作ったファイルです。手で直さないでください。 */",
                 "#ifndef GMP_DESIGN_H", "#define GMP_DESIGN_H", "#include <stdint.h>", ""]
        lines += [f"#define {k} {v}" for k, v in values.items()]
        width = 32 if max(self.sum_bits, self.product_bits) <= 32 else 64
        lines += ["", f"/* The worst sum needs {self.sum_bits} bits, the worst product {self.product_bits}. "
                  "/ 足し算と掛け算に要るビット数 */", f"typedef int{width}_t dpd_wide;", "",
                  "/* power, gap, gain / 何乗か、ずれ、何回2倍するか */",
                  f"static const int8_t DPD_PRODUCT[DPD_PRODUCTS][3] = {{\n    {table(self.products)}}};",
                  "/* product (DPD_PRODUCTS: the signal itself), delay / 材料の番号（最後は信号そのもの）、何点前か */",
                  f"static const int8_t DPD_TERM[DPD_TERMS][2] = {{\n    {table(self.terms)}}};",
                  "/* coefficient: real, imaginary / 係数 */",
                  f"static const int16_t DPD_WEIGHT[DPD_TERMS][2] = {{\n    {table(self.weights)}}};"]
        return "\n".join([*lines, "", "#endif", ""])

    def export(self, folder):
        """Write a folder that any C99 compiler can build. / C言語のファイル一式を書き出す"""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("gmp_dpd.c", "gmp_dpd.h", "main.c"):
            shutil.copy(SOURCE / name, folder / name)
        (folder / "gmp_design.h").write_text(self.header(), encoding="utf-8")
        return folder


def compile_c(folder, output, flags=("-O2",), compiler="cc"):
    """Build the example program; any warning is an error. / 書き出したCを、動く形にする"""
    folder = Path(folder)
    command = [compiler, "-std=c99", "-Wall", "-Wextra", "-Wconversion", "-Werror", *flags, "-o", str(output),
               str(folder / "gmp_dpd.c"), str(folder / "main.c")]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return Path(output)


def run_c(program, x, repeat=1):
    """(output pairs, nanoseconds per sample) of the compiled program. / Cのプログラムを動かす"""
    with tempfile.TemporaryDirectory() as work:
        source, result = Path(work) / "in.i16", Path(work) / "out.i16"
        source.write_bytes(np.asarray(x, "<i2").tobytes())
        done = subprocess.run([str(program), str(source), str(result), str(repeat)], check=True,
                              capture_output=True, text=True)
        return np.fromfile(result, "<i2").reshape(-1, 2).astype(np.int64), float(done.stdout.split()[0])
