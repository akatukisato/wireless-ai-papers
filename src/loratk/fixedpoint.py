"""Fixed-point arithmetic models: quantisation and a radix-2 FFT.

日本語: 小さくて安いチップの「目の粗い計算」をまねするファイルです。
目盛りの粗いものさしで測ると値が少しずれるように、使うビット数が少ないと計算が
少しずれます。そのずれで性能がどれだけ落ちるかを調べるために使います。
"""

import numpy as np


def quantize(x, bits, full_scale=1.0):
    """Round to a signed `bits`-bit grid over [-full_scale, full_scale) with saturation.

    日本語: 数を、いちばん近い目盛りの値に丸めます。
    ものさしの端を超えた数は、端の値にします。
    """
    lsb = full_scale / 2 ** (bits - 1)
    # Smallest and largest codes. / 使えるいちばん小さい目盛りと大きい目盛り
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1

    def q(v):
        return np.clip(np.round(v / lsb), lo, hi) * lsb

    return q(x.real) + 1j * q(x.imag) if np.iscomplexobj(x) else q(x)


def fft_fixed(x, data_bits, twiddle_bits):
    """Radix-2 DIT FFT over the last axis, halving at every stage: returns FFT(x)/N.

    The data path is rounded to `data_bits` after each butterfly and inputs are
    expected to lie within [-1, 1). Halving makes overflow of a butterfly
    impossible for |x| <= 1; the quantiser saturates anything beyond that.

    日本語: 信号を周波数ごとの強さに分ける計算（FFT）を、目の粗い計算で行います。
    数が大きくなりすぎないように、1段進むごとに半分にします。
    """
    n = x.shape[-1]
    stages = n.bit_length() - 1
    if 2**stages != n:
        raise ValueError("FFT length must be a power of two")
    # Bit-reversed input order. / FFTの決まりに合わせてデータの順番を並べかえる
    rev = np.zeros(n, dtype=int)
    for b in range(stages):
        rev |= ((np.arange(n) >> b) & 1) << (stages - 1 - b)
    y = quantize(x[..., rev], data_bits)
    # One pass per stage. / 2つずつ組にして足し引きする作業を、段の数だけくり返す
    for s in range(1, stages + 1):
        half = 2 ** (s - 1)
        tw = quantize(np.exp(-2j * np.pi * np.arange(half) / 2**s), twiddle_bits)
        y = y.reshape(*x.shape[:-1], -1, 2**s)
        a, b = y[..., :half], y[..., half:] * tw
        y = quantize(np.concatenate([a + b, a - b], axis=-1) / 2, data_bits)
    return y.reshape(x.shape)
