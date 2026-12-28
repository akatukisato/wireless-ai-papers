"""Draw the README figures: figures/ in English, figures/ja/ in Japanese. Needs results.json.

日本語: 説明書の図を描くファイルです。先に run_experiments.py の結果が要ります。
英語版は figures/ に、日本語版は figures/ja/ に保存します。日本語の文字がないパソコンでは、
日本語版は作りません。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window / 画面に出さず、ファイルに描く
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
JA_FONTS = ["Noto Sans CJK JP", "Noto Sans JP", "IPAPGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"]
AMPLIFIERS = {("apa200", 30): ("Amplifier A, 30 terms", "アンプA、30項"),
              ("dpa160", 12): ("Amplifier B, 12 terms", "アンプB、12項")}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.unicode_minus": False, "legend.frameon": False,
})


def flow(tr):
    """The five steps of the program. / プログラムの5つの仕事"""
    fig, ax = plt.subplots(figsize=(11, 2.7))
    boxes = [tr("16-bit signal", "16ビットの\n信号"), tr("1. Round to\n8-12 bits", "①8〜12ビット\nに丸める"),
             tr("2. Envelope\nand powers", "②強さと、その\n2乗、3乗…"), tr("3. Signal x\npower, round", "③信号×強さ\n丸めて覚える"),
             tr("4. x coefficient,\nadd everything", "④係数を掛けて\n全部足す"), tr("5. Round once,\nlimit the level", "⑤1回だけ丸めて\n強すぎたら弱める"),
             tr("8-12-bit signal\nto the amplifier", "8〜12ビットの\n信号をアンプへ")]
    for i, text in enumerate(boxes):
        inside = 0 < i < 6
        ax.add_patch(FancyBboxPatch((i * 2 - 0.8, -0.5), 1.6, 1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=BLUE if inside else MUTED, lw=1.8 if inside else 1.2))
        ax.text(i * 2, 0, text, ha="center", va="center", fontsize=9)
        if i:
            ax.annotate("", (i * 2 - 0.83, 0), (i * 2 - 1.17, 0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    ax.text(6, 0.85, tr("blue: integers only", "青いところは、全部整数で計算する"), ha="center", color=BLUE)
    ax.set(xlim=(-0.95, 12.95), ylim=(-0.7, 1.1))
    ax.axis("off")
    return fig


def leakage(tr):
    """Bits against leakage, with floating point as the reference. / ビット数ともれ"""
    rows = json.loads((HERE / "results.json").read_text())["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ((name, terms), title) in zip(axes, AMPLIFIERS.items()):
        mine = [r for r in rows if (r["amplifier"], r["terms"]) == (name, terms)]
        exact = next(r["aclr_db"] for r in mine if r["bits"] is None)
        plain = sorted((r["bits"], r["aclr_db"]) for r in mine if r["bits"] and not r["shaped"])
        ax.axhline(exact, color=MUTED, ls=":", lw=1.5, label=tr("Decimals", "小数のまま"))
        ax.plot(*zip(*plain), "-s", color=ORANGE, lw=2, ms=8, mec="white", label=tr("Integers", "整数だけ"))
        ax.plot(*zip(*[(r["bits"], r["aclr_db"]) for r in mine if r["shaped"]]), "o", color=BLUE, ms=9, mec="white",
                label=tr("Integers, error steered away", "整数だけ＋誤差を追い出す"))
        ax.set(title=tr(*title), xticks=[8, 10, 12], xlim=(7.5, 12.5), xlabel=tr("Bits", "ビット数"))
        ax.margins(y=0.15)
    axes[0].set_ylabel(tr("Leakage to the next channel, ACLR (dB)", "となりへのもれ (dB)　下ほど良い"))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    japanese = next((f for f in JA_FONTS if f in installed), None)
    for folder, pick, font in (("figures", 0, None), ("figures/ja", 1, japanese)):
        if pick and not font:
            print("No Japanese font found; figures/ja was not redrawn. / 日本語の文字がないので、日本語版は作りません")
            continue
        with plt.rc_context({"font.family": font} if font else {}):
            for name, draw in (("flow", flow), ("leakage", leakage)):
                fig = draw(lambda en, ja: (en, ja)[pick])
                (HERE / folder).mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE / folder / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(fig)


if __name__ == "__main__":
    main()
