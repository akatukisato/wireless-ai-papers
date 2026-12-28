"""Draw the README figures from the files in results/.

The English set goes to figures/, the Japanese set to figures/ja/ (skipped if no
Japanese font is installed).

日本語: results/ の記録を読んで、説明書のグラフを描くファイルです。
英語のグラフは figures/ に、日本語のグラフは figures/ja/ に保存します。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window / 画面に出さず、ファイルに描く
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).parent
FULL_BAND = 10 * np.log10(8)  # in-band minus full-band SNR / 2つの測り方の差
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour, name, marker, line style. Purple and blue are the same as in ../unichirp-secon2026.
# 色、名前、印、線の種類。紫と青は、UniChirpの説明書と同じ意味
STYLE = {
    "magnitude": ("#6a4ce2", "Magnitude sum", "D", "-"),
    "clock": ("#257de0", "UniChirp, slope from CFO", "o", "-"),
    "dera1": ("#c98500", "DeRa stage 1", "s", "--"),
    "dera2": ("#d6336c", "DeRa stage 2", "^", "-"),
    "nelora": ("#191919", "NELoRa (published, real signals)", "*", "-"),
    "dechirp": ("#8a8a8a", "NELoRa paper's baseline (published)", "x", "-"),
    "raw": ("#6a4ce2", "Magnitude sum, no filter (ours)", "D", ":"),
}
JA_FONTS = ["Noto Sans CJK JP", "Noto Sans JP", "IPAPGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"]
JA = {
    "Magnitude sum": "紫：山の高さだけを足す",
    "UniChirp, slope from CFO": "青：ずれを合図で測ってそろえる",
    "DeRa stage 1": "黄：DeRaの1段目（計算だけでそろえる）",
    "DeRa stage 2": "桃：DeRaの2段目（全部のチャープをそろえる）",
    "NELoRa (published, real signals)": "黒：NELoRa（公開された結果、本物の電波）",
    "NELoRa paper's baseline (published)": "灰：NELoRaの論文の比較相手（公開された結果）",
    "Magnitude sum, no filter (ours)": "紫の点線：「ふるい」なしの紫（こちらの実験）",
    "Limit for one symbol at a time": "1個ずつ読む受信機の限界",
    "Symbol error rate": "読み間違える割合（下ほど良い）",
    "In-band SNR (dB)": "← 弱い　　信号の強さ SNR (dB)　　強い →",
    "No phase jump": "飛びのない機械",
    "Same jump at every wrap": "いつも同じだけ飛ぶ機械",
    "A new random jump each time": "毎回ばらばらに飛ぶ機械",
    "Phase jump at the wrap (degrees)": "折り返すときのタイミングの飛び（度）",
    "Time in packet (s)": "パケットの中の時間（秒）",
    "Phase between the tones (degrees)": "2つの山のタイミングのずれ（度）",
    "Packet {i}: measured": "パケット{i}：測った値",
    "Packet {i}: clock drift + {j:.0f}° jump": "パケット{i}：時計の狂い ＋ 飛び{j:.0f}度",
    "What the recording shows": "本物の機械のずれ方",
    "Recording + added noise (SF12)": "本物の電波に雑音を足した結果（SF12）",
    "Steady transmitter": "飛びも動きもない機械",
    "Frequency drifts by 6 Hz/s": "周波数が1秒に6 Hz動く機械",
    "45° jump at every wrap": "毎回45度ずつ飛ぶ機械",
    "first": "1個目",
    "last": "40個目",
    "9 of 10 symbols correct": "数字の10個に9個を読める強さ",
    "9 of 10 packets correct": "パケットの10個に9個を読める強さ",
    "SNR needed, full band (dB)": "必要な強さ SNR (dB)　下ほど良い",
    "CloudLoRa: paper": "CloudLoRa：論文",
    "CloudLoRa: ours": "CloudLoRa：こちら",
    "LoRaTrimmer: paper": "LoRaTrimmer：論文",
    "LoRaTrimmer: ours": "LoRaTrimmer：こちら",
    "DeRa: paper": "DeRa：論文",
    "DeRa: ours": "DeRa：こちら",
    "Offsets known exactly": "ずれの正解を教えた場合",
    "Each receiver measures the offsets": "ずれを自分で測った場合",
    "Gain of complete DeRa (dB)": "DeRaが何dB良いか（上ほど大差で勝ち）",
    "Over CloudLoRa: paper": "CloudLoRaとの差：論文",
    "Over CloudLoRa: ours": "CloudLoRaとの差：こちら",
    "Over LoRaTrimmer: paper": "LoRaTrimmerとの差：論文",
    "Over LoRaTrimmer: ours": "LoRaTrimmerとの差：こちら",
}
language = "en"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
})


def tr(text):
    """Text in the current language. / 日本語: 今の言語の文字を返します。"""
    return JA[text] if language == "ja" else text


def line(ax, x, y, name, **more):
    """Draw one receiver, skipping zero error counts. / 日本語: 受信機1つ分の線。"""
    color, label, marker, style = STYLE[name]
    x, y = np.asarray(x, float), np.asarray(y, float)
    ax.plot(x[y > 0], y[y > 0], color=color, marker=marker, ls=style, label=tr(label),
            markeredgecolor=color if marker == "x" else "white", **more)


def limit(ax, x, y):
    """Dashed line of the theory. / 日本語: 理論の限界の点線。"""
    ax.plot(x, y, color=INK, ls=(0, (2, 2)), lw=1.3, label=tr("Limit for one symbol at a time"))


def save(fig, name):
    """Write the image file. / 日本語: 画像として保存します。"""
    folder = HERE / "figures" / ("ja" if language == "ja" else "")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def common_phase():
    """Direction of the correct peak in 40 successive symbols, without noise.

    日本語: DeRaの2段目がうまくいく条件の説明図。雑音なしで、正解の山の向きを
    40個分ならべます。向きがそろっていれば、「その向きの山だけを信じる」ことができます。
    """
    sys.path.insert(0, str(HERE))
    import compare
    import dera
    from loratk.phy import Impairments, LoRaParams, modulate

    p = LoRaParams(sync_word=(8, 16), **compare.setup(10))
    symbols = np.random.default_rng(1).integers(0, p.n, p.n_payload)
    cases = (("Steady transmitter", 0, 0), ("Frequency drifts by 6 Hz/s", 6, 0), ("45° jump at every wrap", 0, 45))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (title, drift, jump) in zip(axes, cases):
        x = modulate(symbols, p, Impairments(0.3, 4.0, np.radians(jump), True))
        x = x * np.exp(1j * np.pi * drift * (np.arange(x.size) / p.fs) ** 2)
        sync = dera.synchronize(x, p)
        peaks = dera.stage2_spectrum(dera.uc.front_end(x, p, sync), sync, p)[np.arange(p.n_payload), symbols]
        peaks = peaks / abs(peaks[0]) * np.exp(-1j * np.angle(peaks[0]))
        for i, z in enumerate(peaks):
            shade = plt.cm.Blues(0.35 + 0.6 * i / p.n_payload)
            ax.annotate("", (z.real, z.imag), (0, 0), arrowprops={"arrowstyle": "-|>", "color": shade, "lw": 1.5})
        ax.set(xlim=(-1.3, 1.3), ylim=(-0.45, 1.3), aspect="equal", xticks=[], yticks=[])
        ax.set_title(tr(title), fontsize=11)
        ax.spines[:].set_visible(False)
        for i, name in ((0, "first"), (-1, "last")):
            z = peaks[i] / abs(peaks[i])
            nudge = 0.12 if i == 0 and title == "Steady transmitter" else -0.12 if title == "Steady transmitter" else 0
            ax.text(1.17 * z.real, 1.17 * z.imag + nudge, tr(name), fontsize=9, ha="center", va="center", color=INK)
    fig.tight_layout()
    save(fig, "common_phase.png")


def transmitters(res):
    """Error rate at SF7 for three kinds of transmitter. / 日本語: 3種類の機械での成績。"""
    titles = {"none": "No phase jump", "constant": "Same jump at every wrap", "random": "A new random jump each time"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (kind, title) in zip(axes, titles.items()):
        run = res["curve"][kind]
        for name in ("magnitude", "clock", "dera1", "dera2"):
            line(ax, run["snr_db"], run["ser"][name], name)
        limit(ax, run["snr_db"], run["bound"])
        ax.set_title(tr(title), fontsize=11)
        ax.set(yscale="log", ylim=(1e-3, 1.1), xlabel=tr("In-band SNR (dB)"))
    axes[0].set_ylabel(tr("Symbol error rate"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout()
    save(fig, "ser_by_transmitter.png")


def jump_size(res):
    """Error rate against the size of the jump. / 日本語: 飛びの大きさと、間違いの割合。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    for ax, sf in zip(axes, ("7", "10")):
        runs = {int(k.split("/")[1]): v for k, v in res["jump"].items() if k.startswith(sf + "/")}
        degrees = sorted(runs)
        for name in ("magnitude", "clock", "dera1", "dera2"):
            line(ax, degrees, [runs[d]["ser"][name][0] for d in degrees], name)
        limit(ax, degrees, [runs[d]["bound"][0] for d in degrees])
        ax.set_title(f"SF{sf}", fontsize=11)
        ax.set(xlabel=tr("Phase jump at the wrap (degrees)"), xticks=range(0, 181, 30), ylim=(0, 0.6))
    axes[0].set_ylabel(tr("Symbol error rate"))
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "jump_size.png")


def real_signal(real):
    """Phase measured on real packets, and decoding them with added noise.

    日本語: 本物の電波で測ったタイミングのずれと、雑音を足して読んだ成績。
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for i, (m, color, marker) in enumerate(zip(real["measured"], ("#0b7a75", "#a34700"), "os"), 1):
        t, y = np.array(m["wrap_time_s"]), np.array(m["phase_deg"])
        slope, intercept = np.polyfit(t, y, 1)
        ax.plot(t, y, marker, color=color, ms=6, markeredgecolor="white", label=tr("Packet {i}: measured").format(i=i))
        ax.plot([0, t[-1]], [intercept, intercept + slope * t[-1]], color=color, lw=1.5,
                label=tr("Packet {i}: clock drift + {j:.0f}° jump").format(i=i, j=m["jump_deg"]))
    ax.set(xlabel=tr("Time in packet (s)"), ylabel=tr("Phase between the tones (degrees)"), xlim=(0, None))
    ax.set_title(tr("What the recording shows"), fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left")
    ax = axes[1]
    for name in ("magnitude", "clock", "dera1", "dera2"):
        line(ax, real["snr_db"], real["ser"][name], name)
    limit(ax, real["snr_db"], real["bound"])
    ax.set(yscale="log", ylim=(1e-3, 1.1), xlabel=tr("In-band SNR (dB)"), ylabel=tr("Symbol error rate"))
    ax.set_title(tr("Recording + added noise (SF12)"), fontsize=11)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "real_signal.png")


def nelora(pub, uni):
    """Published NELoRa results on the same SNR scale. / 日本語: NELoRaの公開結果との比較。"""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name in ("dechirp", "nelora"):
        line(ax, pub[name]["snr_db"], pub[name]["ser"], name, **({"ms": 11} if name == "nelora" else {}))
    run = uni["main"]
    for name, key in (("raw", "magnitude|raw"), ("magnitude", "magnitude|filter"), ("clock", "clock|filter")):
        line(ax, run["snr_db"], run["ser"][key], name)
    limit(ax, run["snr_db"], run["bound"])
    ax.set(yscale="log", ylim=(1e-2, 1.1), xlim=(-17, -4), xlabel=tr("In-band SNR (dB)"), ylabel=tr("Symbol error rate"))
    ax.legend(fontsize=8.5, loc="lower left")
    save(fig, "nelora_published.png")


# Range over SF7 to SF12 of the gain at 10 % symbol error rate, from the text of the DeRa paper.
# DeRaの論文の文章にある、10回に9回正解する強さの差。SF7〜12での、いちばん小さい値と大きい値
PAPER_GAIN = {
    "perfect": {"cloudlora": (4.6, 4.7), "trimmer": (1.9, 2.0)},
    "estimated": {"cloudlora": (4.4, 5.2), "trimmer": (3.3, 3.9)},
}


def paper_gain(val):
    """Our gain over two earlier receivers beside the paper's. / 日本語: 論文の差と、こちらの差をならべます。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    titles = {"perfect": "Offsets known exactly", "estimated": "Each receiver measures the offsets"}
    looks = {"cloudlora": ("CloudLoRa", "#0b7a75", "o"), "trimmer": ("LoRaTrimmer", "#a34700", "s")}
    sfs = sorted(map(int, val["gains"]))
    for ax, (case, title) in zip(axes, titles.items()):
        for key, (name, color, marker) in looks.items():
            at = [val["gains"][str(sf)]["ser_threshold"] for sf in sfs]
            ax.axhspan(*PAPER_GAIN[case][key], color=color, alpha=0.25, lw=0, label=tr(f"Over {name}: paper"))
            ax.plot(sfs, [t[f"{case}|{key}"] - t[f"{case}|dera"] for t in at], color=color, marker=marker,
                    markeredgecolor="white", label=tr(f"Over {name}: ours"))
        ax.set_title(tr(title), fontsize=11)
        ax.set(xlabel="SF", xticks=sfs, ylim=(0, 6))
    axes[0].set_ylabel(tr("Gain of complete DeRa (dB)"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout()
    save(fig, "paper_gain.png")


def paper_level(val, paper):
    """Weakest readable signal, paper and ours. / 日本語: 何dBまで読めたかを、論文とこちらでならべます。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    looks = {"cloudlora": ("CloudLoRa", "#0b7a75", "o"), "trimmer": ("LoRaTrimmer", "#a34700", "s"), "dera": ("DeRa", INK, "^")}
    titles = {"ser_threshold": "9 of 10 symbols correct", "per_threshold": "9 of 10 packets correct"}
    ours = val["with_missed_packets"]
    for ax, (key, title) in zip(axes, titles.items()):
        for name, (label, color, marker) in looks.items():
            ax.plot(paper["sf"], paper[key][name], color=color, lw=1.5, ls="--", label=tr(f"{label}: paper"))
            ax.plot([int(sf) for sf in ours], [t[key][name] for t in ours.values()], marker, ms=9, color=color,
                    markeredgecolor="white", label=tr(f"{label}: ours"))
        ax.set_title(tr(title), fontsize=11)
        ax.set(xlabel="SF", xticks=paper["sf"])
    axes[0].set_ylabel(tr("SNR needed, full band (dB)"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout()
    save(fig, "paper_level.png")


def draw_all():
    """Every figure in the current language. / 日本語: 全部のグラフを描きます。"""
    def read(name, folder=HERE):
        return json.loads((folder / "results" / name).read_text())

    results = read("results.json")
    common_phase()
    transmitters(results)
    jump_size(results)
    real_signal(read("real_signal.json"))
    paper_gain(read("validation.json"))
    paper_level(read("validation.json"), read("paper_figures.json"))
    nelora(read("nelora_published.json"), read("results.json", HERE.parent / "unichirp-secon2026"))


if __name__ == "__main__":
    installed = {f.name for f in font_manager.fontManager.ttflist}
    ja_font = next((f for f in JA_FONTS if f in installed), None)
    draw_all()
    if ja_font:
        language = "ja"
        with plt.rc_context({"font.family": ja_font, "axes.unicode_minus": False}):
            draw_all()
    else:
        print("No Japanese font found; figures/ja was not updated.")
