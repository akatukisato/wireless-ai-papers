"""Draw the README figures from the files in results/ and the recordings.

The English set goes to figures/, the Japanese set to figures/ja/ (skipped if no
Japanese font is installed).

日本語: results/ の記録を読んで、説明書のグラフを描くファイルです。
英語のグラフは figures/ に、日本語のグラフは figures/ja/ に保存します。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window / 画面に出さず、ファイルに描く
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from scipy.signal import welch

from compare_paper import HERE as RESULTS, arena, front, load, summary
from dpdtk import bench
from dpdtk.backbones import SparseGMP

HERE = Path(__file__).parent
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour, name, marker. The same in every figure. / 色、名前、印。どの図でも同じ意味
STYLE = {
    "sparse GMP": ("#257de0", "Sparse GMP (OMP)", "o"),
    "PNN": ("#f47230", "PNN", "s"),
    "FSNN-mrmr": ("#00b894", "Paper: FSNN with MRMR", "^"),
    "FSNN-omp": ("#f2a600", "FSNN with OMP (ours)", "v"),
    "GainNet": ("#ee7fac", "GainNet (ours)", "D"),
    "GMP": ("#008a17", "MP and GMP, all terms", "P"),
}
CAPTURES = {"apa200": "Amplifier A (200 MHz)", "dpa160": "Amplifier B (160 MHz)"}
JA_FONTS = ["Noto Sans CJK JP", "Noto Sans JP", "IPAPGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"]
JA = {
    "Sparse GMP (OMP)": "青：しぼったGMP（AIなし）",
    "PNN": "だいだい：PNN（今までのAI）",
    "Paper: FSNN with MRMR": "緑：論文の方法（MRMRで選ぶ）",
    "FSNN with OMP (ours)": "黄：選び方をOMPに変えたAI",
    "GainNet (ours)": "桃：GainNet（向きをそろえないAI）",
    "MP and GMP, all terms": "深緑：MP・GMP（しぼらない）",
    "Amplifier A (200 MHz)": "アンプA（200 MHz幅）",
    "Amplifier B (160 MHz)": "アンプB（160 MHz幅）",
    "Operations per sample (paper's count)": "1点あたりの計算の数（論文の数え方。左ほど軽い）",
    "Inverse NMSE, validation (dB)": "アンプの逆を当てた正確さ (dB)　下ほど良い",
    "Leakage to the next channel, ACLR (dB)": "となりへのもれ ACLR (dB)　下ほど良い",
    "Frequency (MHz)": "周波数 (MHz)",
    "Power (dB)": "強さ (dB)",
    "Input strength": "入れた強さ",
    "Output strength / gain": "出てきた強さ（増幅ぶんを割ったもの）",
    "Recorded amplifier A": "本物のアンプAの記録",
    "Straight line = no distortion": "まっすぐな線＝ゆがみなし",
    "Without DPD": "DPDなし",
    "With DPD (sparse GMP, 30 terms)": "DPDあり（しぼったGMP、30項）",
    "Wanted signal": "お手本（ゆがみなし）",
    "next channel": "となり",
    "Number of selected features": "選んだ材料の数",
    "Order from MRMR (paper)": "MRMRの順番（論文）",
    "Order from OMP (ours)": "OMPの順番（こちら）",
    "Hidden units": "AIの大きさ",
    "Paper, measured (amplifier ADL9006)": "論文の表II（別のアンプ、測定）",
    "Ours, simulated (amplifier A)": "こちら（アンプA、シミュレーション）",
    "PNN (paper)": "PNN（論文）",
    "FSNN (paper)": "提案（論文）",
    "decimals": "小数",
    "12 bit": "12ビット",
    "10 bit": "10ビット",
    "8 bit": "8ビット",
    "Arithmetic": "計算の細かさ（右ほど粗い）",
    "OpenDPD's published table (all backbones)": "灰：OpenDPDの公開の成績表",
    "Operations per sample (OpenDPD's count)": "1点あたりの計算の数（OpenDPDの数え方。左ほど軽い）",
    "Quality: mean gain in EVM and ACLR (dB)": "良くなった量 (dB)　上ほど良い",
    "MP-DPD (GRU, 502 weights)": "黒：MP-DPD（GRU、係数502個）",
}


def curve(ax, entries, method, tr, key="val"):
    color, name, marker = STYLE[method]
    e = sorted((e for e in entries if e["method"] in ((method, "MP") if method == "GMP" else (method,))),
               key=lambda e: e["paper_flops"])
    x, y = [v["paper_flops"] for v in e], [v[key] for v in e]
    ax.scatter(x, y, s=34, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3,
               label=tr(name))
    # Leakage scatters between sizes, so only the inverse NMSE gets a line. / もれは上下するので線を引かない
    if method != "GMP" and key == "val":
        best = front([dict(v, method=method) for v in e], method, key)
        ax.plot([v["paper_flops"] for v in best], [v[key] for v in best], color=color, lw=2, zorder=2)


def tradeoff(key, label):
    def draw(tr):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
        for ax, (capture, title) in zip(axes, CAPTURES.items()):
            entries = summary(capture)
            for method in STYLE:
                curve(ax, entries, method, tr, key)
            if key == "aclr_float":
                base = load(capture)["without_dpd"]["aclr_db"]
                ax.axhline(base, color=MUTED, lw=1.2, ls=":")
                ax.annotate(tr("Without DPD"), (0.98, base), xycoords=("axes fraction", "data"),
                            xytext=(0, -12), textcoords="offset points", ha="right", color=MUTED)
            ax.set(xscale="log", title=tr(title), xlabel=tr("Operations per sample (paper's count)"))
            ax.set_xticks([100, 200, 500, 1000, 2000], ["100", "200", "500", "1000", "2000"])
            ax.minorticks_off()
        axes[0].set_ylabel(tr(label))
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        return fig
    return draw


def problem(tr):
    """What the amplifier does, and what predistortion repairs. / ゆがみと、直ったようす"""
    cap = bench.load("apa200")
    fs, band = cap.signal.sample_rate_hz, cap.signal.bandwidth_hz
    lists = json.loads((RESULTS / "features_apa200.json").read_text())
    model = SparseGMP(lists["gmp_terms"][:30]).fit(*cap.training("model")[0])
    x = cap.x["test"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    left.scatter(np.abs(x[::12]), np.abs(cap.y["test"][::12] / cap.gain), s=3, color="#257de0", alpha=0.5,
                 label=tr("Recorded amplifier A"), rasterized=True)
    left.plot([0, 1], [0, 1], color=INK, lw=1.2, ls="--", label=tr("Straight line = no distortion"))
    left.set(xlabel=tr("Input strength"), ylabel=tr("Output strength / gain"))
    left.legend(frameon=False, loc="upper left", markerscale=4)
    for signal, color, name in ((cap.y["test"], "#f47230", "Without DPD"),
                                (cap.amplify(model.run(x)), "#257de0", "With DPD (sparse GMP, 30 terms)"),
                                (cap.gain * x, MUTED, "Wanted signal")):
        f, p = welch(signal[200:-200] / cap.gain, fs=fs, nperseg=1024, return_onesided=False, detrend=False)
        order = np.argsort(f)
        right.plot(f[order] / 1e6, 10 * np.log10(p[order] / p.max()), color=color, lw=1.5, label=tr(name))
    width = band / cap.signal.n_sub_ch / 1e6
    for sign in (-1, 1):
        middle = sign * (band / 2e6 + width / 2)
        right.axvspan(middle - width / 2, middle + width / 2, color=GRID, zorder=0)
        right.text(middle, 5, tr("next channel"), ha="center", color=MUTED, fontsize=8)
    right.set(xlim=(-300, 300), ylim=(-75, 12), xlabel=tr("Frequency (MHz)"), ylabel=tr("Power (dB)"))
    right.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower center", fontsize=8)
    fig.tight_layout()
    return fig


FLOWS = [
    ("MP / GMP", "MP・GMP", [("Input", "入力"), ("Strength", "強さを測る"), ("All products\nx |x|^k", "掛け算の材料を\n全部作る"),
                            ("Weighted sum", "係数を掛けて\n足す"), ("Output", "出力")], "GMP"),
    ("Sparse GMP", "しぼったGMP", [("Input", "入力"), ("Strength", "強さを測る"), ("Only the products\nchosen by OMP", "OMPで選んだ\n材料だけ作る"),
                               ("Weighted sum", "係数を掛けて\n足す"), ("Output", "出力")], "sparse GMP"),
    ("PNN", "PNN", [("Input", "入力"), ("Turn to phase 0 *", "向きをそろえる\n（★）"), ("Small network", "小さいAI"),
                    ("Turn back *", "向きをもどす\n（★）"), ("Output", "出力")], "PNN"),
    ("Paper: FSNN", "論文の方法", [("Input", "入力"), ("Turn to phase 0 *", "向きをそろえる\n（★）"), ("Only selected\nfeatures", "選んだ材料\nだけ作る"),
                            ("Smaller network", "もっと小さい\nAI"), ("Turn back *,\noutput", "向きをもどす（★）\n→ 出力")], "FSNN-mrmr"),
    ("GainNet", "GainNet", [("Input", "入力"), ("Strengths only", "強さだけを\n見る"), ("Small network\n-> gains", "小さいAIが\n「何倍か」を答える"),
                            ("Gains x samples", "もとの信号に\n掛けて足す"), ("Output", "出力")], "GainNet"),
]


def flow(tr):
    """The steps of each method. / 方法ごとの仕事の流れ"""
    ja = tr is not str
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, name_ja, steps, key) in enumerate(FLOWS):
        y = len(FLOWS) - i
        ax.plot([-0.62, -0.62], [y - 0.3, y + 0.3], color=STYLE[key][0], lw=5, solid_capstyle="butt")
        ax.text(-0.55, y, name_ja if ja else name, va="center", weight="bold")
        for j, (en, jp) in enumerate(steps):
            x = 0.45 + j * 1.05
            ax.add_patch(FancyBboxPatch((x - 0.38, y - 0.26), 0.76, 0.52, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc="white", ec=MUTED, lw=1.1))
            ax.text(x, y, jp if ja else en, ha="center", va="center", fontsize=8.5)
            if j:
                ax.annotate("", (x - 0.4, y), (x - 0.65, y), arrowprops=dict(arrowstyle="->", color=MUTED))
    note = "★ 向きをそろえる部品には、特許がある（米国 12621068 B2）" if ja else "* Phase normalization is covered by US patent 12621068 B2"
    ax.text(-0.62, 0.45, note, color=MUTED, fontsize=9)
    ax.set(xlim=(-0.7, 5.1), ylim=(0.3, 5.5))
    ax.axis("off")
    fig.tight_layout()
    return fig


def selection(tr):
    """Which features each ranking buys, at equal network size. / 選び方による成績の差"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (capture, title) in zip(axes, CAPTURES.items()):
        for method, name in (("FSNN-mrmr", "Order from MRMR (paper)"), ("FSNN-omp", "Order from OMP (ours)")):
            color, _, marker = STYLE[method]
            best = {}
            for e in summary(capture):
                if e["method"] == method:
                    k = e["settings"][0]
                    best[k] = min(best.get(k, 0), e["val"])
            ax.plot(list(best), list(best.values()), color=color, marker=marker, lw=2, ms=7, mec="white", label=tr(name))
        ax.set(title=tr(title), xlabel=tr("Number of selected features"))
    axes[0].set_ylabel(tr("Inverse NMSE, validation (dB)"))
    axes[0].legend(frameon=False)
    fig.tight_layout()
    return fig


def paper(tr):
    """The paper's table next to ours; only the shape is comparable. / 論文の表と並べる"""
    table = json.loads((RESULTS / "published.json").read_text())["paper_table2"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for method, key in (("PNN", "PNN (paper)"), ("FSNN", "FSNN (paper)")):
        color, _, marker = STYLE["PNN" if method == "PNN" else "FSNN-mrmr"]
        rows = np.array(table[method])
        left.plot(rows[:, 0], rows[:, 2], color=color, marker=marker, lw=2, ms=7, mec="white", label=tr(key))
    entries = summary("apa200")
    for method in ("PNN", "FSNN-mrmr", "FSNN-omp", "sparse GMP"):
        curve(right, entries, method, tr)
    left.set(title=tr("Paper, measured (amplifier ADL9006)"), ylabel=tr("Inverse NMSE, validation (dB)"))
    right.set(title=tr("Ours, simulated (amplifier A)"))
    for ax in (left, right):
        ax.set(xlabel=tr("Operations per sample (paper's count)"), xlim=(0, 2600))
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


BITS = ("float", "int12", "int10", "int8")
# One size per method, about 300-900 operations. / 方法ごとに1つの大きさを代表にする
SHOWN = {"sparse GMP": 30, "PNN": [12, [8]], "FSNN-omp": [40, [6]], "GainNet": [6, 14, [8]]}


def bits(tr):
    """Loss from coarse arithmetic. / 計算を粗くしたときの成績"""
    entries = summary("apa200")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for method, settings in SHOWN.items():
        e = next(e for e in entries if e["method"] == method and e["settings"] == settings)
        color, name, marker = STYLE[method]
        ax.plot(range(4), [e[f"aclr_{b}"] for b in BITS], color=color, marker=marker, lw=2, ms=8, mec="white", label=tr(name))
    gru = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("gru_seed*.json"))]
    if gru:
        value = lambda b: np.median([next(r["aclr_db"] for r in run if r["bits"] == b) for run in gru])
        ax.plot(range(4), [value(b) for b in (32, 12, 10, 8)], color=INK, marker="*", lw=2, ms=11, mec="white",
                label=tr("MP-DPD (GRU, 502 weights)"))
    ax.set_xticks(range(4), [tr(t) for t in ("decimals", "12 bit", "10 bit", "8 bit")])
    ax.set(xlabel=tr("Arithmetic"), ylabel=tr("Leakage to the next channel, ACLR (dB)"))
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


LAYERS = [
    ("Added here (src/dpdtk)", "こちらで足した部品（src/dpdtk）", "#257de0",
     [("Sparse GMP,\nGainNet", "しぼったGMP・\nGainNet"), ("Term\nselection", "材料を選ぶ\nしくみ"),
      ("Fitting in\none go", "短い時間で\n育てる方法"), ("Rounding to\n6 to 12 bits", "6〜12ビットに\n丸めるしくみ")]),
    ("OpenDPD 2.5.0, unchanged", "OpenDPD 2.5.0（書き換えない）", MUTED,
     [("Recordings of\nreal amplifiers", "本物のアンプの\n記録"), ("Amplifier\nmodels", "アンプの\nまね役"),
      ("Metrics and\ncost rules", "ものさしと、\n計算の数え方"), ("Published table,\ntraining tools", "公開の成績表と\n練習の道具")]),
]


def layers(tr):
    """What OpenDPD supplies and what is added. / 土台と、足した部品"""
    ja = tr is not str
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for row, (name, name_ja, color, parts) in enumerate(LAYERS):
        y = 1.7 * (1 - row)
        ax.add_patch(FancyBboxPatch((0, y), 10, 1.4, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=color, lw=2))
        ax.text(0.2, y + 1.18, name_ja if ja else name, color=color, weight="bold", va="center")
        for i, (en, jp) in enumerate(parts):
            ax.add_patch(FancyBboxPatch((0.2 + 2.45 * i, y + 0.12), 2.2, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc="#f6f6f6", ec=GRID))
            ax.text(1.3 + 2.45 * i, y + 0.52, jp if ja else en, ha="center", va="center", fontsize=9)
    ax.set(xlim=(-0.1, 10.1), ylim=(-0.1, 3.2))
    ax.axis("off")
    fig.tight_layout()
    return fig


def table(tr):
    """Our designs among OpenDPD's published ones. / OpenDPDの公開の成績表に並べる"""
    fig, ax = plt.subplots(figsize=(8.6, 5))
    known = arena()
    ax.scatter([e["ops"] for e in known], [e["quality_db"] for e in known], s=26, color="#b5b5b5",
               label=tr("OpenDPD's published table (all backbones)"), zorder=2)
    entries = summary("apa200")
    for method in ("sparse GMP", "PNN", "FSNN-mrmr", "FSNN-omp", "GainNet"):
        color, name, marker = STYLE[method]
        e = [e for e in entries if e["method"] == method]
        ax.scatter([v["ops"] for v in e], [v["quality_db"] for v in e], s=40, color=color, marker=marker,
                   edgecolor="white", linewidth=0.8, label=tr(name), zorder=3)
    ax.set(xscale="log", xlabel=tr("Operations per sample (OpenDPD's count)"),
           ylabel=tr("Quality: mean gain in EVM and ACLR (dB)"))
    ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000], ["50", "100", "200", "500", "1000", "2000", "5000"])
    ax.minorticks_off()
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(frameon=False, fontsize=9, loc="lower center", ncol=3)
    return fig


FIGURES = {
    "arena": table, "layers": layers,
    "problem": problem, "flow": flow, "selection": selection, "paper": paper, "bits": bits,
    "inverse": tradeoff("val", "Inverse NMSE, validation (dB)"),
    "aclr": tradeoff("aclr_float", "Leakage to the next channel, ACLR (dB)"),
}


def main():
    plt.rcParams.update({
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.unicode_minus": False, "font.size": 10,
    })
    sets = [(str, HERE / "figures", None)]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in JA_FONTS if f in installed), None)
    if font:
        sets.append((lambda s: JA.get(s, s), HERE / "figures" / "ja", font))
    else:
        print("no Japanese font: Japanese figures skipped / 日本語の文字がないので、日本語の図は作りません")
    for tr, folder, family in sets:
        folder.mkdir(parents=True, exist_ok=True)
        if family:
            plt.rcParams["font.family"] = family
        for name, draw in FIGURES.items():
            fig = draw(tr)
            fig.savefig(folder / f"{name}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
