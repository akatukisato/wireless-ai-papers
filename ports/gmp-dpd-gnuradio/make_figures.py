"""Draw the README figures from results.json: figures/ in English, figures/ja/ in Japanese.

日本語: 説明書の図を描くファイルです。英語版は figures/ に、日本語版は figures/ja/ に保存します。
日本語の文字がないパソコンでは、日本語版は作りません。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window / 画面に出さず、ファイルに描く
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
JA_FONTS = ["Noto Sans CJK JP", "Noto Sans JP", "IPAPGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.unicode_minus": False, "legend.frameon": False,
})


def wiring(tr):
    """The demo flowgraph. / ためしの配線図"""
    fig, ax = plt.subplots(figsize=(10, 2.4))
    boxes = [tr("Signal\n(noise in a band)", "信号\n（幅を決めた雑音）"), tr("DPD\n(this block)", "DPD\n（今回の部品）"),
             tr("Amplifier that\ndistorts (model)", "ゆがむアンプ\n（まね役）"), tr("Spectrum\ndisplay", "周波数の\nグラフ")]
    for i, text in enumerate(boxes):
        ours = i == 1
        ax.add_patch(FancyBboxPatch((i * 2.4 - 0.9, -0.45), 1.8, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=BLUE if ours else MUTED, lw=2.2 if ours else 1.2))
        ax.text(i * 2.4, 0, text, ha="center", va="center")
        if i:
            ax.annotate("", (i * 2.4 - 0.95, 0), (i * 2.4 - 1.45, 0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    ax.set(xlim=(-1, 8.2), ylim=(-0.6, 0.6))
    ax.axis("off")
    return fig


def spectrum(tr):
    """After the amplifier, with DPD off and on. / アンプの出口の、周波数ごとの強さ"""
    level = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["spectrum_db"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    f = (np.arange(len(level["on"])) / len(level["on"]) - 0.5) * 1000
    ax.axvspan(-340, -140, color=GRID)
    ax.axvspan(140, 340, color=GRID)
    ax.plot(f, level["off"], color=ORANGE, lw=1.6, label=tr("DPD off, same output power", "DPDなし（出口の強さは同じ）"))
    ax.plot(f, level["on"], color=BLUE, lw=1.6, label=tr("DPD on", "DPDあり"))
    for x in (-240, 240):
        ax.text(x, 3, tr("next channel", "となりの電波"), ha="center", color=MUTED, fontsize=9)
    ax.set(xlim=(-500, 500), ylim=(-90, 8), xlabel=tr("Frequency (kHz)", "周波数 (kHz)"),
           ylabel=tr("Strength (dB)", "強さ (dB)"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    return fig


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    japanese = next((f for f in JA_FONTS if f in installed), None)
    for folder, pick, font in (("figures", 0, None), ("figures/ja", 1, japanese)):
        if pick and not font:
            print("No Japanese font found; figures/ja was not redrawn. / 日本語の文字がないので、日本語版は作りません")
            continue
        with plt.rc_context({"font.family": font} if font else {}):
            for name, draw in (("wiring", wiring), ("spectrum", spectrum)):
                fig = draw(lambda en, ja: (en, ja)[pick])
                (HERE / folder).mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE / folder / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(fig)


if __name__ == "__main__":
    main()
