"""Implementation cost of DeRa next to the UniChirp receiver with the slope from the CFO.

Uses the per-symbol cost model of ../unichirp-secon2026/cost.py (filter, decimation to
2 x BW, FFT, fusion) and adds what DeRa needs on top. Real multiplications only; phase
factors come from a table or CORDIC and are not counted.

日本語: DeRaを小さなチップに載せるときの手間を、青の方法と並べて計算するファイルです。
青と同じ部分は、UniChirpのフォルダの計算をそのまま使い、DeRaで増える分を足します。

    python cost.py            English table
    python cost.py --lang ja  日本語の表
"""

import argparse
import importlib.util
from pathlib import Path

from compare import setup
from dera import BLOCKS, CFO_ALIASES
from loratk.phy import LoRaParams

# Load the other folder's cost.py under its own name. / 同じ名前のファイルなので、別名で読みこむ
_spec = importlib.util.spec_from_file_location("unichirp_cost", Path(__file__).parents[1] / "unichirp-secon2026" / "cost.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

SCORES = len(CFO_ALIASES) * (9 + 4 * 25)  # offset pairs scored per packet / 1パケットで試す組み合わせの数


def cost(p, method, fft_bits=16, bits=10):
    """Cost of "clock", "dera1", "dera2" or the "dera" worst case (all five candidates).

    日本語: 方法を1つ選んで、手間を計算します。"dera"は、5つの候補を全部試す最悪の場合。
    """
    c = _base.cost(p)
    samples = p.n * p.osr * p.n_payload
    windows = p.n_preamble + len(p.sync_word) + int(p.sfd)
    search = windows * 4 * p.n * p.osr + 4 * 512 * 10 + SCORES * windows * BLOCKS * 4
    result = {"per_symbol": c["mults_per_sample"], "search": 0.0, "memory_kib": c["memory_kib"]}
    if method != "clock":
        result["search"] = search / samples
    if method in ("dera2", "dera"):
        # One more rotation and a real part per candidate value, and every stage-1 spectrum
        # kept until the packet ends, because the common phase is known only then.
        # 候補1つにつき回転をもう1回。全体の向きは最後まで分からないので、全部の山を覚えておく
        result["per_symbol"] += (4 + 2) / p.osr
        result["memory_kib"] += 2 * p.n * p.n_payload * fft_bits / 8 / 1024
    if method == "dera":
        # Later candidates start again from the filtered samples, which must be kept; only the
        # offset correction and the filter need not be repeated.
        # 次の候補では、ふるいの後の記録からやり直す。そのため記録も全部とっておく。
        # 周波数のずれ直しと「ふるい」だけは、やり直さなくてよい
        once = 4 + 2 * ((len(_base.channel_filter(p)) + 1) // 2) * 2 / p.osr
        result["per_symbol"] += (len(CFO_ALIASES) - 1) * (result["per_symbol"] - once)
        result["memory_kib"] += 2 * 2 * p.n_chips * bits / 8 / 1024
    result["total"] = result["per_symbol"] + result["search"]
    return result


NAMES = {
    "clock": ("UniChirp, slope from CFO", "青"),
    "dera1": ("DeRa stage 1", "黄：DeRaの1段目"),
    "dera2": ("DeRa stages 1 and 2", "桃：DeRaの1段目と2段目"),
    "dera": ("DeRa, all five candidates (worst case)", "DeRa全部（5つの候補を試す、最悪の場合）"),
}
HEADER = {
    "en": "| Receiver | SF | Per symbol (mult./sample) | Offset search (mult./sample) | Total | Memory (KiB) |",
    "ja": "| 方法 | SF | 読み取りの掛け算（記録1回あたり） | ずれを探す掛け算（同じく） | 合計 | メモリ (KiB) |",
}


def table(lang="en"):
    """Markdown table for the README. / 日本語: READMEに載せる表を作ります。"""
    lines = [HEADER[lang], "|---|---|---|---|---|---|"]
    for method, names in NAMES.items():
        for sf in (7, 12):
            c = cost(LoRaParams(sync_word=(8, 16), **setup(sf)), method)
            lines.append(f"| {names[lang == 'ja']} | {sf} | {c['per_symbol']:.1f} | {c['search']:.1f} "
                         f"| {c['total']:.1f} | {c['memory_kib']:.0f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Implementation cost table / 実装コストの表")
    ap.add_argument("--lang", choices=("en", "ja"), default="en", help="table language / 表の言語")
    print(table(ap.parse_args().lang))
