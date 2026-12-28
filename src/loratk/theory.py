"""Reference limits for LoRa symbol detection in white noise.

日本語: 「どんなに良い受信機でも、これより良くはならない」という限界を計算する
ファイルです。テストの満点のようなもので、作った受信機がどれだけ満点に近いかを
調べるために使います。
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive


def noncoherent_ser(snr_db, sf):
    """SER of optimal non-coherent detection of 2**sf orthogonal symbols.

    `snr_db` is the in-band SNR, so Es/N0 = 2**sf * SNR. No receiver that decides
    symbol by symbol, without knowing the carrier phase, does better in AWGN.

    日本語: いちばん良い受信機が、数字を読み間違える割合を計算します。
    1つずつ判定し、電波の波の位置（位相）を知らない受信機での限界です。
    """
    es = 2**sf * 10 ** (snr_db / 10)
    # Magnitude of the correct correlator output with unit-power noise.
    # 正解の候補がどれくらいの大きさに見えるか。その起こりやすさを並べる
    r = np.linspace(0, np.sqrt(es) + 9, 20001)
    pdf = 2 * r * np.exp(-((r - np.sqrt(es)) ** 2)) * ive(0, 2 * r * np.sqrt(es))
    correct = (1 - np.exp(-(r**2))) ** (2**sf - 1)
    return 1 - np.trapezoid(pdf * correct, r)


def snr_at_ser(sf, target=0.1):
    """In-band SNR at which the limit reaches the error rate `target`.

    日本語: 間違いの割合がtarget（0.1なら10回に1回）になる信号の強さを探します。
    """
    return brentq(lambda s: noncoherent_ser(s, sf) - target, -45, 10)
