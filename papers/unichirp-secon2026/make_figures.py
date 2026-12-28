"""Draw the README figures from results/results.json and results/validation.json.

The English set goes to figures/, the Japanese set to figures/ja/. The Japanese
set needs a Japanese font and is skipped if none of JA_FONTS is installed.

日本語: 実験の結果（results/results.json と validation.json）を読んで、グラフの絵を描くファイルです。
英語のグラフは figures/ に、日本語のグラフは figures/ja/ に保存します。
日本語の文字の形（フォント）がパソコンにないときは、日本語のグラフは描きません。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window / 画面に出さず、ファイルに描く
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from loratk.phy import LoRaParams, base_chirp_cycles, modulate

HERE = Path(__file__).parent
FULL_BAND = 10 * np.log10(8)  # in-band SNR minus full-band SNR at 1 MHz / 125 kHz。2つの測り方の差
PAPER_SNR = -17.3  # 90 % symbol accuracy, quoted in the paper's text / 論文に書かれている値
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour, legend text and marker of each receiver. / 受信機ごとの色、名前、印の形
STYLE = {
    "clock": ("#257de0", "Coherent, slope from CFO (extension)", "o"),
    "fit": ("#f47230", "Coherent, unbounded line fit", "s"),
    "bounded": ("#00b894", "Coherent, bounded line fit", "^"),
    "magnitude": ("#6a4ce2", "Magnitude sum", "D"),
    "plain": ("#ec4647", "Plain sum (classic FFT)", "v"),
}

# Fonts to try, in order. / 使える日本語フォントを上から順に探す
JA_FONTS = ["Noto Sans CJK JP", "Noto Sans JP", "IPAPGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"]
# Japanese text for the figures. / グラフの中の文字の日本語訳
JA = {
    "Coherent, slope from CFO (extension)": "タイミングをそろえて足す：周波数のずれから計算（追加した方法）",
    "Coherent, unbounded line fit": "タイミングをそろえて足す：自由に直線を引く（論文の式）",
    "Coherent, bounded line fit": "タイミングをそろえて足す：傾きに上限をつける",
    "Magnitude sum": "山の高さだけを足す",
    "Plain sum (classic FFT)": "何も直さずに足す（昔からの方法）",
    "Non-coherent limit (theory)": "理論の限界（これより良くはならない）",
    "Paper: 90 % at -17.3 dB, read as full-band SNR": "論文の値：-17.3 dBで10回に9回正解（上の目盛りで読む）",
    "In-band SNR, Ps / (N0 BW) (dB)": "← 信号が弱い　　信号の強さ SNR (dB)　　信号が強い →",
    "Symbol error rate": "読み間違える割合（下ほど良い）",
    "Same SNR measured over the full 1 MHz (dB)": "同じ強さを、1 MHzの広い範囲で測ったときの値 (dB)",
    "Spreading factor": "SF（大きいほど、ゆっくり送る）",
    "SNR above the limit at 10 % SER (dB)": "理論の限界との差 (dB、下ほど良い)",
    "SF{sf}, in-band SNR {snr:.1f} dB": "SF{sf}、信号の強さ {snr:.1f} dB",
    "1. Received chirp": "① 届いたチャープ（真ん中で折り返す）",
    "2. After dechirping: two steady tones": "② デチャープ後：高さが一定の2つの音",
    "3. After the FFT: two peaks": "③ FFT後：これが「2つの山」",
    "4. Adding the two peaks": "④ 2つの山を足すと？",
    "Time (ms)": "時間（ミリ秒）",
    "Frequency (kHz)": "周波数（kHz）",
    "Peak height": "山の高さ",
    "Before the wrap": "折り返す前",
    "After the wrap": "折り返した後",
    "In step": "そろえて\n足す",
    "Opposite": "正反対の\nまま足す",
    "Payload symbol (groups of 10)": "データの何番目か（10個ごとの平均）",
    "As simulated in this guide": "この説明書の、ふつうの条件",
    "60 payload symbols instead of 20": "データを20個から60個に長くする",
    "Echo, 2 us late, 3 dB weaker": "はね返った電波が混ざる",
    "Shorter filter (2 chips)": "ふるいを短くする（2チップ）",
    "Three together: 60 symbols, echo, 2-chip filter": "上の3つを、いっしょに変える",
    "Very short filter (1 chip)": "ふるいを、とても短くする（1チップ）",
    "No filter": "ふるいを使わない",
    "Offsets corrected to whole bins only": "ずれを、目盛り1つ分の粗さでしか直さない",
    "SNR over 1 MHz for 90 % accuracy, SF7 (dB)": "← 弱くても読める　10回に9回正解する強さ（SF7、1 MHzで測った値、dB）",
    "Paper: -17.3 dB": "論文：-17.3 dB",
    "Limit": "理論の限界",
    "Gain claimed on the slides": "論文のスライドの「正解がふえた量」",
    "Best possible accuracy, SNR read over 1 MHz": "満点：1 MHzで測ったSNRと考えた場合",
    "Best possible accuracy, SNR read in-band": "満点：LoRaの幅だけで測ったSNRと考えた場合",
    "Accuracy (%)": "正解の割合（%）",
}
language = "en"


def tr(text):
    """Text in the current language. / 日本語: 今の言語に合わせた文字を返します。"""
    return JA[text] if language == "ja" else text


plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
})


def line(ax, x, y, name):
    """Draw one receiver. / 日本語: 受信機1つ分の線を描きます。"""
    color, label, marker = STYLE[name]
    ax.plot(x, y, color=color, marker=marker, markeredgecolor="white", label=tr(label))


def save(fig, name):
    """Write the image file. / 日本語: グラフを画像として保存します。"""
    folder = HERE / "figures" / ("ja" if language == "ja" else "")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def two_peaks():
    """What the two peaks are, for one noise-free SF7 symbol that wraps halfway.

    日本語: 「2つの山」が何かを説明する図。雑音のないチャープ1本で描きます。
    """
    p = LoRaParams(sf=7, n_payload=1)
    size = p.n * p.osr
    chirp = modulate([p.n // 2], p, guard=0)[-size:]
    chips = np.arange(size) / p.osr
    tones = chirp * np.exp(-2j * np.pi * base_chirp_cycles(chips, p.n))
    spectrum = np.fft.fft(tones) / size
    first, second = spectrum[p.n // 2], spectrum[-p.n // 2]

    ms = chips / p.bw * 1e3
    half = size // 2
    # Not the receiver colours, to avoid confusion. / 受信機の色と混同しないように、別の色を使う
    before, after = "#f2a600", "#ee7fac"
    parts = (
        (slice(0, half), before, "-", "Before the wrap"),
        (slice(half, size), after, "--", "After the wrap"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8))
    for ax, signal in ((axes[0, 0], chirp), (axes[0, 1], tones)):
        for part, color, style, label in parts:
            # Frequency is the speed at which the phase turns. / 波の回る速さが周波数
            khz = np.diff(np.unwrap(np.angle(signal[part]))) / (2 * np.pi) * p.fs / 1e3
            ax.plot(ms[part][:-1], khz, color=color, ls=style, lw=3, label=tr(label))
        ax.set(xlabel=tr("Time (ms)"), ylabel=tr("Frequency (kHz)"), ylim=(-85, 85))
        ax.legend(fontsize=8.5, loc="upper left" if signal is chirp else "center left")

    ax = axes[1, 0]
    khz = np.fft.fftfreq(size, 1 / p.fs) / 1e3
    for sign, color in ((1, before), (-1, after)):
        side = khz * sign > 0
        order = np.argsort(khz[side])
        ax.plot(khz[side][order], np.abs(spectrum[side][order]), color=color, lw=1.2)
    ax.set(xlabel=tr("Frequency (kHz)"), ylabel=tr("Peak height"), xlim=(-125, 125), ylim=(0, 1.15))

    ax = axes[1, 1]
    heights = [abs(first), abs(second), abs(first + second), abs(first - second)]
    names = ["Before the wrap", "After the wrap", "In step", "Opposite"]
    ax.bar([tr(n).replace(" the wrap", "\nthe wrap") for n in names], heights, width=0.55, color=[before, after, INK, INK])
    for x, height in enumerate(heights):
        ax.text(x, height + 0.03, f"{height:.1f}", ha="center")
    ax.grid(axis="x", visible=False)
    ax.set(ylabel=tr("Peak height"), ylim=(0, 1.15))

    titles = ("1. Received chirp", "2. After dechirping: two steady tones",
              "3. After the FFT: two peaks", "4. Adding the two peaks")
    for ax, title in zip(axes.flat, titles):
        ax.set_title(tr(title), fontsize=11, loc="left")
    fig.tight_layout()
    save(fig, "two_peaks.png")


def ser_curve(res):
    """Error rate against SNR at SF7.

    日本語: 信号の強さ（横）と、読み間違える割合（縦）のグラフ。
    """
    run = res["main"]
    x = np.array(run["snr_db"])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name in ("plain", "fit", "magnitude", "bounded", "clock"):
        y = np.array(run["ser"][f"{name}|filter"])
        line(ax, x[y > 0], y[y > 0], name)
    ax.plot(x, run["bound"], color=INK, ls="--", lw=1.5, label=tr("Non-coherent limit (theory)"))
    ax.plot(PAPER_SNR + FULL_BAND, 0.1, marker="*", ms=15, color=INK, ls="none",
            label=tr("Paper: 90 % at -17.3 dB, read as full-band SNR"))
    ax.set(yscale="log", ylim=(1e-3, 1.1), xlim=(-20, -5),
           xlabel=tr("In-band SNR, Ps / (N0 BW) (dB)"), ylabel=tr("Symbol error rate"))
    top = ax.secondary_xaxis("top", functions=(lambda v: v - FULL_BAND, lambda v: v + FULL_BAND))
    top.set_xlabel(tr("Same SNR measured over the full 1 MHz (dB)"))
    ax.legend(loc="lower left", fontsize=8.5)
    save(fig, "ser_vs_snr_sf7.png")


def sf_gap(res):
    """SNR above the theoretical limit for each SF.

    日本語: SFごとに、理論の限界までどれだけ離れているかのグラフ。
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    sfs = sorted(res["sf"], key=int)
    for name in ("fit", "magnitude", "bounded", "clock"):
        gap = [res["sf"][s]["threshold"][name] - res["sf"][s]["bound_threshold"] for s in sfs]
        line(ax, [int(s) for s in sfs], gap, name)
    ax.axhline(0, color=INK, ls="--", lw=1.5, label=tr("Non-coherent limit (theory)"))
    ax.set(xlabel=tr("Spreading factor"), ylabel=tr("SNR above the limit at 10 % SER (dB)"), ylim=(-0.2, None))
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "gap_vs_sf.png")


def packet_length(res):
    """Error rate against position in the payload.

    日本語: データの後ろのほうで間違いが増えるかを見るグラフ。
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, sf in zip(axes, ("7", "10")):
        run = res["length"][sf]
        for name in ("fit", "magnitude", "bounded", "clock"):
            y = np.reshape(run["ser_by_position"][name][0], (-1, 10)).mean(axis=1)
            line(ax, np.arange(y.size) * 10 + 5.5, y, name)
        ax.axhline(run["bound"][0], color=INK, ls="--", lw=1.5, label=tr("Non-coherent limit (theory)"))
        ax.set_title(tr("SF{sf}, in-band SNR {snr:.1f} dB").format(sf=sf, snr=run["snr_db"][0]), fontsize=10)
        ax.set_xlabel(tr("Payload symbol (groups of 10)"))
        ax.set_ylim(0, 0.42)
    axes[0].set_ylabel(tr("Symbol error rate"))
    axes[1].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "ser_vs_position.png")


def validity_thresholds(res):
    """How far one changed condition moves our 90 % point, next to the paper's.

    日本語: 条件を1つずつ変えたとき、必要な信号の強さがどれだけ動くかを、論文の値と並べます。
    """
    rows = [
        ("As simulated in this guide", "base", ""), ("60 payload symbols instead of 20", "payload_60", ""),
        ("Echo, 2 us late, 3 dB weaker", "echo", ""), ("Shorter filter (2 chips)", "filter_2", ""),
        ("Three together: 60 symbols, echo, 2-chip filter", "mixed", ""),
        ("Very short filter (1 chip)", "filter_1", ""), ("No filter", "base", "_raw"),
        ("Offsets corrected to whole bins only", "whole_bins", ""),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for name in ("fit", "bounded"):
        color, label, marker = STYLE[name]
        x = [res["factors"][key][name + tail]["symbol_90"] for _, key, tail in rows]
        ax.plot(x, range(len(rows)), color=color, marker=marker, ls="", ms=9, markeredgecolor="white", label=tr(label))
    ax.axvline(res["limit_symbol_90"], color=INK, ls="--", lw=1.5)
    ax.axvline(PAPER_SNR, color=INK, lw=1.5)
    ax.text(res["limit_symbol_90"], -0.75, tr("Limit"), ha="center", va="bottom")
    ax.text(PAPER_SNR, -0.75, tr("Paper: -17.3 dB"), ha="center", va="bottom")
    ax.set_yticks(range(len(rows)), [tr(r[0]) for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(tr("SNR over 1 MHz for 90 % accuracy, SF7 (dB)"))
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.3, -0.16))
    save(fig, "validity_thresholds.png")


def validity_snr(res):
    """The paper's gains against the best accuracy theory allows, for both SNR definitions.

    日本語: 論文の「ふえた量」と、2通りの決め方での「満点」を並べます。
    ふえた量が満点より大きければ、その決め方はありえません。
    """
    rows = [c for c in res["claims"] if c["claim"] != "best_vs_baselines"]
    bars = (("limit_if_in_band", "#bdbdbd", "Best possible accuracy, SNR read in-band"),
            ("gain_points", INK, "Gain claimed on the slides"),
            ("limit_if_full_band", "#86b6ef", "Best possible accuracy, SNR read over 1 MHz"))
    fig, ax = plt.subplots(figsize=(8.8, 4))
    for i, (key, color, label) in enumerate(bars):
        x = np.arange(len(rows)) + (i - 1) * 0.28
        y = [c[key] for c in rows]
        ax.bar(x, y, width=0.26, color=color, label=tr(label))
        for a, b in zip(x, y):
            ax.text(a, b + 1.2, f"{b:.0f}" if b >= 9.95 else f"{b:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(rows)), [f"SF{c['sf']}, {c['bw_khz']:.0f} kHz\n{c['snr_db']} dB" for c in rows], color=INK)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel=tr("Accuracy (%)"), ylim=(0, 100))
    ax.legend(fontsize=9, loc="upper right")
    save(fig, "validity_snr.png")


def in_each_language(draw):
    """Call draw() for English, then for Japanese if a font is installed.

    日本語: 英語の図を描き、日本語の文字の形があれば日本語の図も描きます。
    """
    global language
    installed = {f.name for f in font_manager.fontManager.ttflist}
    ja_font = next((f for f in JA_FONTS if f in installed), None)
    language = "en"
    draw()
    if not ja_font:
        print("No Japanese font found; figures/ja was not updated.")
        return
    language = "ja"
    with plt.rc_context({"font.family": ja_font, "axes.unicode_minus": False}):
        draw()


if __name__ == "__main__":
    results = json.loads((HERE / "results" / "results.json").read_text())
    validation = json.loads((HERE / "results" / "validation.json").read_text())

    def draw_all():
        two_peaks()
        ser_curve(results)
        sf_gap(results)
        packet_length(results)
        validity_thresholds(validation)
        validity_snr(validation)

    in_each_language(draw_all)
