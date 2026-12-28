"""Analytic implementation cost per received sample (1 MHz input, BW = 125 kHz).

Counts real multiplications. A complex product is 4, a squared magnitude is 2.
FFTs are plain radix-2 with every twiddle counted, so the numbers are upper
bounds. Synchronisation runs once per packet and is not included.

日本語: この受信機を小さなチップに載せるとき、どれだけ手間がかかるかを計算する
ファイルです。掛け算の回数、覚えておくデータの量（メモリ）、かかる時間を調べます。
紙の上の計算と同じで、本物のチップで測った値ではありません。
パケットごとに1回だけ行う「ずれの測定」は含みません。

    python cost.py            English table
    python cost.py --lang ja  日本語の表
"""

import argparse

from loratk.phy import LoRaParams
from unichirp import SEARCH_PHASES, channel_filter

FUSION = {
    # Multiplications per candidate symbol value. / 答えの候補1つあたりの掛け算の回数
    "coherent": 4 + 2,  # rotate one tone, square the sum / 片方を回して足し、2乗する
    "magnitude": 2 + 2,  # two squared magnitudes (plus two square roots) / 高さを2つ求める
    "search": SEARCH_PHASES * (4 + 2),  # the coherent work, once per phase / 上の計算を全部の候補で行う
}


def cost(p, fusion="coherent", filtered=True, decimate=True, bits=10, fft_bits=16, clock_hz=100e6):
    """Cost of one receiver configuration.

    日本語: 受信機の組み立て方を1つ選んで、手間を計算します。
    """
    osr = 2 if (filtered and decimate) else p.osr
    size = p.n * osr  # FFT length / FFTに入れるデータの数
    log = size.bit_length() - 1
    per_symbol = 4 * p.n * p.osr  # CFO rotation at the input rate / 周波数のずれを直す
    taps = len(channel_filter(p)) if filtered else 0
    unique = (taps + 1) // 2
    per_symbol += 2 * unique * size  # symmetric real taps, complex data / ふるい
    per_symbol += 8 * size  # chirp table times fractional-delay rotator, times data / チャープの打ち消し
    per_symbol += 4 * (size // 2) * log  # FFT / 周波数ごとに分ける計算
    per_symbol += FUSION[fusion] * p.n  # fusion / 2つの山を足す
    # Two complex buffers (fill one while transforming the other), base chirp,
    # half a twiddle circle, filter state and taps.
    # 覚えておくもの。信号の置き場所2つ、チャープの表、FFT用の表、ふるいの状態と係数
    memory_bits = (
        2 * 2 * size * fft_bits
        + 2 * size * bits
        + 2 * (size // 2) * bits
        + 2 * taps * bits
        + unique * bits
    )
    cycles = (size // 2) * log + FUSION[fusion] // 2 * p.n  # one butterfly, one 2-mult unit per cycle / 1クロックに1回ずつ計算
    return {
        "mults_per_sample": per_symbol / (p.n * p.osr),
        "memory_kib": memory_bits / 8 / 1024,
        "symbol_ms": p.n / p.bw * 1e3,
        "compute_ms": cycles / clock_hz * 1e3,
    }


JA_NAMES = {
    "As described: filter, full-rate FFT, coherent": "論文の説明どおり（ふるいあり、間引きなし）",
    "Same, decimated to 2 x BW after the filter": "上と同じで、ふるいの後に間引く",
    "Decimated, magnitude sum": "間引きあり、高さだけを足す",
    "Decimated, 8-phase search": "間引きあり、8通りのタイミングを試す",
    "No filter, full-rate FFT, coherent": "ふるいなし、間引きなし",
}
JA_HEADER = (
    "| 受信機の組み立て方 | SF | 記録1回あたりの掛け算（回） | メモリ (KiB) "
    "| チャープ1本の長さ (ミリ秒) | 計算にかかる時間 (ミリ秒) |"
)


def table(lang="en"):
    """Markdown table for the README. / 日本語: READMEに載せる表を作ります。"""
    rows = [
        ("As described: filter, full-rate FFT, coherent", {"decimate": False}),
        ("Same, decimated to 2 x BW after the filter", {}),
        ("Decimated, magnitude sum", {"fusion": "magnitude"}),
        ("Decimated, 8-phase search", {"fusion": "search"}),
        ("No filter, full-rate FFT, coherent", {"filtered": False}),
    ]
    header = (
        "| Receiver | SF | Real mult. per input sample | Memory (KiB) "
        "| Symbol time (ms) | FFT + fusion at 100 MHz (ms) |"
    )
    lines = [JA_HEADER if lang == "ja" else header, "|---|---|---|---|---|---|"]
    for name, options in rows:
        label = JA_NAMES[name] if lang == "ja" else name
        for sf in (7, 12):
            c = cost(LoRaParams(sf=sf), **options)
            lines.append(
                f"| {label} | {sf} | {c['mults_per_sample']:.1f} | {c['memory_kib']:.1f} "
                f"| {c['symbol_ms']:.2f} | {c['compute_ms']:.3f} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Implementation cost table / 実装コストの表")
    ap.add_argument("--lang", choices=("en", "ja"), default="en", help="table language / 表の言語")
    print(table(ap.parse_args().lang))
