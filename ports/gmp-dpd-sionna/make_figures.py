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


def results():
    return json.loads((HERE / "results.json").read_text(encoding="utf-8"))


def link(tr):
    """The simulated link. / シミュレーションの流れ"""
    fig, ax = plt.subplots(figsize=(11, 2.2))
    boxes = [tr("Data, error-\ncorrecting code", "データと\n直すための符号"), tr("OFDM signal\n(Sionna)", "5Gに似た信号\n（Sionna）"),
             tr("DPD\n(this folder)", "DPD\n（今回の部品）"), tr("Amplifier that\ndistorts (this folder)", "ゆがむまねアンプ\n（今回の部品）"),
             tr("Noise\n(Sionna)", "雑音\n（Sionna）"), tr("Receiver\n(Sionna)", "受け取る側\n（Sionna）")]
    for i, text in enumerate(boxes):
        ours = i in (2, 3)
        ax.add_patch(FancyBboxPatch((i * 2.4 - 0.95, -0.45), 1.9, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=BLUE if ours else MUTED, lw=2.2 if ours else 1.2))
        ax.text(i * 2.4, 0, text, ha="center", va="center", fontsize=9)
        if i:
            ax.annotate("", (i * 2.4 - 0.98, 0), (i * 2.4 - 1.42, 0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    ax.set(xlim=(-1.05, 13.05), ylim=(-0.6, 0.6))
    ax.axis("off")
    return fig


def spectrum(tr):
    """After the amplifier. / アンプの出口の、周波数ごとの強さ"""
    cases = results()["cases"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for x in (-122, 122):
        ax.axvspan(x - 20, x + 20, color=GRID)
        ax.text(x, 3, tr("next channel", "となりの電波"), ha="center", color=MUTED, fontsize=9)
    for name, color, label in (("none, same output", ORANGE, tr("no DPD, same output power", "DPDなし（出口の強さは同じ）")),
                               ("integer", BLUE, tr("12-bit integer DPD", "12ビット整数のDPD"))):
        level = np.array(cases[name]["spectrum_db"])
        level = 10 * np.log10(np.convolve(10 ** (level / 10), np.ones(9) / 9, "same"))
        f = (np.arange(len(level)) - len(level) // 2) * 0.12
        ax.plot(f, level - np.median(level[np.abs(f) < 95]), color=color, lw=1.6, label=label)
    ax.set(xlim=(-300, 300), ylim=(-65, 8), xlabel=tr("Frequency (MHz)", "周波数 (MHz)"), ylabel=tr("Strength (dB)", "強さ (dB)"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    return fig


def errors(tr):
    """Share of data blocks lost. / 読めなかったデータのかたまりの割合"""
    data = results()["bler"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    styles = (("ideal", MUTED, "--", "", tr("ideal amplifier", "ゆがまないアンプ")),
              ("none, same output", ORANGE, "-", "o", tr("no DPD, same output power", "DPDなし（出口の強さは同じ）")),
              ("integer", BLUE, "-", "o", tr("12-bit integer DPD", "12ビット整数のDPD")))
    for ax, (order, d) in zip(axes, data.items()):
        for name, color, line, marker, label in styles:
            ax.plot(d["snr_db"], 100 * np.array(d[name]), line, marker=marker, ms=5, color=color, lw=1.8, label=label)
        ax.set(title=tr(f"{order}-QAM", f"{order}-QAM（1回に{int(np.log2(int(order)))}ビット送る）"),
               xlabel=tr("Signal over noise (dB)", "雑音に対する信号の強さ (dB)"))
    axes[0].set_ylabel(tr("Blocks lost (%)", "読めなかった割合 (%)"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    return fig


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    japanese = next((f for f in JA_FONTS if f in installed), None)
    for folder, pick, font in (("figures", 0, None), ("figures/ja", 1, japanese)):
        if pick and not font:
            print("No Japanese font found; figures/ja was not redrawn. / 日本語の文字がないので、日本語版は作りません")
            continue
        with plt.rc_context({"font.family": font} if font else {}):
            for name, draw in (("link", link), ("spectrum", spectrum), ("errors", errors)):
                fig = draw(lambda en, ja: (en, ja)[pick])
                (HERE / folder).mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE / folder / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(fig)


if __name__ == "__main__":
    main()
