"""Rounding to b-bit integers, to see how much a small chip loses.

日本語: 小さなチップは、細かい小数を扱えません。値を決まった数の目盛りに丸めて、
どれだけ成績が落ちるかを調べます。8ビットなら目盛りは256個、12ビットなら4096個です。
"""

import numpy as np


def limit(u, peak=1.0):
    """Never send more than the recording contains. / 記録より強い信号は入れない"""
    return u * np.minimum(1.0, peak / np.maximum(np.abs(u), 1e-12))


class Rounder:
    """quant(v, top) rounds v to b bits over [-top, top]; top defaults to the largest value."""

    output = None  # another rounder for the predistorter output / 出口だけ別の丸め方にするとき

    def __init__(self, bits):
        self.bits, self.levels = bits, 2 ** (bits - 1)

    def final(self, v):
        """Round the predistorter output. / DPDの出口を丸める"""
        return (self.output or self).signal(v)

    def _real(self, v, top):
        step = top / self.levels
        return np.clip(np.round(v / step), -self.levels, self.levels - 1) * step

    def __call__(self, v, top=None):
        if top is None:
            top = max(np.abs(v.real).max(), np.abs(v.imag).max()) if np.iscomplexobj(v) else np.abs(v).max()
        top = np.where(np.asarray(top) == 0, 1.0, top)
        if np.iscomplexobj(v):
            return self._real(v.real, top) + 1j * self._real(v.imag, top)
        return self._real(v, top)

    def signal(self, v, top=1.0):
        """Round signals over time (axis 0). / 時間とともに動く値を丸める"""
        return self(v, top)
