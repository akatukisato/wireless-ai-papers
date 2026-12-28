"""Draw the figures that explain why a chirp wraps and how each method adds the peaks.

The phase lines come from one simulated SF10 packet, chosen because the methods
differ clearly in it. `error_table` gives the typical errors over many packets.

日本語: 説明用の図を描くファイルです。
「なぜチャープは折り返すのか」と、「紫・橙・緑・青の方法が、2つの山をどうやって
足しているのか」を絵にします。直線の図は、コンピュータの中で送った1つのパケットの
本当の計算結果です。ちがいが見やすいパケットを選んでいるので、たくさん試したときの
ふつうのずれも、表にして画面に出します。

    python explain_methods.py
"""

import matplotlib.pyplot as plt
import numpy as np

import make_figures as mf
import unichirp as uc
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import snr_at_ser

P = LoRaParams(sf=10)
SNR_DB = snr_at_ser(10) + 0.5  # same strength as the SF10 packet-length figure / グラフ3のSF10と同じ強さ
MODES = ("fit", "bounded", "clock")
MAX_PPM = 10.0
INK, MUTED = mf.INK, mf.MUTED

mf.JA.update({
    "Without wrapping: leaves the allowed band": "折り返さないと、使える幅からはみ出す",
    "With wrapping: stays inside": "折り返すと、使える幅の中に収まる",
    "Allowed band (125 kHz)": "使える幅（125 kHz）",
    "Number {h}": "数字 {h}",
    "Timing difference (degrees)": "2つの山のタイミングのずれ（度）",
    "Chirps since the packet start": "先頭から数えて何本目のチャープか",
    "Measured on the preamble": "合図で測った点（雑音でばらつく）",
    "True value": "本当のずれ",
    "Prediction": "この方法の予想",
    "Slopes a ±10 ppm clock allows": "時計の狂いでありえる範囲",
    "Preamble": "合図",
    "Data": "データ",
    "Predicting the timing": "① ずれを予想する",
    "Adding at the last data chirp": "② 最後のデータで、直してから足す",
    "Off by {e:.0f} degrees: height {s:.2f}": "予想が {e:.0f} 度はずれ → 高さ {s:.2f}",
    "Measured CFO: {hz:.0f} Hz\n= clock error {ppm:.1f} ppm\n= slope {slope:.1f} degrees per chirp":
        "測った周波数のずれ {hz:.0f} Hz\n→ 時計の狂い 100万分の{ppm:.1f}\n→ 傾き 1本あたり {slope:.1f} 度",
    "Right answer: both tones hold signal": "正解の候補：信号がある",
    "Wrong answer: only noise": "はずれの候補：雑音だけ",
    "Sum": "合計",
    "Add as arrows": "向きも考えて足す",
    "Add lengths only": "長さだけを足す（紫）",
})


def simulate(seed):
    """One packet: prediction error at the last data chirp, and what is needed to draw it.

    日本語: パケットを1つ送り、各方法の予想がどれだけ外れたかを調べます。
    """
    rng = np.random.default_rng([77, seed])
    imp = Impairments(rng.uniform(-2, 2), rng.uniform(-MAX_PPM, MAX_PPM), rng.uniform(0, 2 * np.pi))
    symbols = rng.integers(0, P.n, P.n_payload)
    r = awgn(modulate(symbols, P, imp), SNR_DB, P, rng)
    sync = uc.synchronize(r, P, max_ppm=MAX_PPM)
    s = uc.front_end(r, P, sync)

    def truth(t):
        return imp.jump + 2 * np.pi * (imp.timing - imp.ppm * 1e-6 * t)

    lines, errors = {}, {}
    for mode in MODES:
        # The prediction is a straight line, so two points define it.
        # 予想は直線なので、2点が分かれば描ける
        phase = uc.predict_phase(s, sync, mode, max_ppm=MAX_PPM)
        t0, t1 = s.wrap_time[0, 0], s.wrap_time[-1, 0]
        slope = (phase[-1, 0] - phase[0, 0]) / (t1 - t0)
        lines[mode] = (slope, phase[0, 0] - slope * t0)
        last = s.wrap_time[-1, P.n // 2]
        errors[mode] = np.angle(np.exp(1j * (phase[-1, P.n // 2] - truth(last))))
    return {"sync": sync, "s": s, "truth": truth, "lines": lines, "errors": errors}


def pick_example():
    """First packet in which the three methods differ clearly.

    日本語: 3つの方法のちがいが見やすいパケットを、順番に探します。
    """
    for seed in range(2000):
        d = simulate(seed)
        e = {m: abs(np.degrees(v)) for m, v in d["errors"].items()}
        turns = (np.unwrap(d["s"].pair_phase) - d["truth"](d["s"].pair_time)) / (2 * np.pi)
        # Keep phases that did not slip by a full turn, so that the points can be drawn.
        # 1回転分の数えまちがいがない例だけを使う（点を正しく描くため）
        steady = np.ptp(np.round(turns)) == 0
        visible = 4 < abs(d["sync"].ppm) < 8  # a slope one can see / 傾きが目で見て分かる
        if steady and visible and 110 < e["fit"] < 170 and 50 < e["bounded"] < 90 and e["clock"] < 20:
            return d
    raise RuntimeError("no clear example found")


def error_table(packets=300):
    """Median and 90th percentile of the prediction error, in degrees.

    日本語: たくさんのパケットで、予想のはずれ方のふつうの大きさを調べます。
    """
    errors = {m: [] for m in MODES}
    for seed in range(packets):
        for mode, e in simulate(seed)["errors"].items():
            errors[mode].append(abs(np.degrees(e)))
    print(f"SF{P.sf}, {SNR_DB:.1f} dB, {packets} packets: error at the last data chirp (degrees)")
    for mode, e in errors.items():
        print(f"  {mode:8s} median {np.median(e):5.1f}   90 % below {np.percentile(e, 90):5.1f}")


def why_wrap():
    """Different numbers start at different heights, so most chirps must wrap.

    日本語: 数字ごとに始まりの高さがちがうので、途中で上の端に届いてしまう、という図。
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    t = np.linspace(0, 1.024, 1025)
    for ax, wrap in zip(axes, (False, True)):
        ax.axhspan(-62.5, 62.5, color="#eeeeee", lw=0, label=mf.tr("Allowed band (125 kHz)"))
        for h, color, style in ((0, INK, "-"), (40, "#f2a600", "--"), (90, "#ee7fac", "-.")):
            f = -62.5 + 125 * (h / 128 + t / 1.024)
            if wrap:
                f = np.where(f > 62.5, f - 125, f)
                f[1:][np.abs(np.diff(f)) > 60] = np.nan
            ax.plot(t, f, color=color, ls=style, lw=2.5, label=mf.tr("Number {h}").format(h=h))
        ax.set(xlabel=mf.tr("Time (ms)"))
        ax.set_title(mf.tr("With wrapping: stays inside" if wrap else "Without wrapping: leaves the allowed band"),
                     fontsize=11, loc="left")
    axes[0].set_ylabel(mf.tr("Frequency (kHz)"))
    axes[1].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    mf.save(fig, "why_wrap.png")


def arrow(ax, start, end, color, width=0.012):
    """Arrow from one complex number to another. / 日本語: 矢印を1本描きます。"""
    ax.quiver(start.real, start.imag, (end - start).real, (end - start).imag, color=color,
              angles="xy", scale_units="xy", scale=1, width=width, zorder=3)


def draw_sum(ax, first, second, y=0.0, total=INK):
    """Two arrows head to tail, and their sum below. / 日本語: 矢印をつないで、合計を描きます。"""
    offset = 1j * y
    arrow(ax, offset, offset + first, "#f2a600")
    arrow(ax, offset + first, offset + first + second, "#ee7fac")
    arrow(ax, offset, offset + first + second, total, width=0.007)


def method_line(d, mode):
    """Left: the predicted line. Right: the two peaks added at the last data chirp.

    日本語: 左は、直線でずれを予想するところ。右は、直してから2つの山を足したところ。
    """
    color, _, marker = mf.STYLE[mode]
    s, truth = d["s"], d["truth"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=(1.5, 1))
    end = P.n_preamble + P.sfd + P.n_payload
    x = np.linspace(0, end, 200)
    t = x * P.n
    middle = s.pair_time.mean()

    def turn(value, reference):
        # Shift by whole turns to sit next to the reference. / 1回転単位で動かして、近くに描く
        return -2 * np.pi * np.round((value - reference) / (2 * np.pi))

    # Whole turns do not matter, so draw near zero. / 1回転は元に戻るのと同じなので、0の近くに描く
    zero = turn(truth(middle), 0)
    base = truth(middle) + zero
    slope, start = d["lines"][mode]
    line = slope * t + start
    line = line + turn(slope * middle + start, base)
    if mode == "bounded":
        spread = 2 * np.pi * MAX_PPM * 1e-6 * np.abs(t - middle)
        centre = slope * middle + start + turn(slope * middle + start, base)
        ax.fill_between(x, np.degrees(centre - spread), np.degrees(centre + spread), color=color, alpha=0.18,
                        lw=0, label=mf.tr("Slopes a ±10 ppm clock allows"))
    ax.plot(x, np.degrees(truth(t) + zero), color=MUTED, ls="--", lw=1.8, label=mf.tr("True value"))
    ax.plot(x, np.degrees(line), color=color, lw=2.8, label=mf.tr("Prediction"))
    points = np.unwrap(s.pair_phase)
    points = points + turn(points.mean(), base)
    ax.plot(s.pair_time / P.n, np.degrees(points), "o", color=INK, ms=6, label=mf.tr("Measured on the preamble"))
    ax.axvspan(0, P.n_preamble, color="#eeeeee", lw=0, zorder=0)
    centre = np.degrees(base)
    ax.set(xlim=(0, end), ylim=(centre - 260, centre + 260), xlabel=mf.tr("Chirps since the packet start"),
           ylabel=mf.tr("Timing difference (degrees)"))
    ax.text(P.n_preamble / 2, centre + 235, mf.tr("Preamble"), ha="center", va="top")
    ax.text(P.n_preamble + P.sfd + P.n_payload / 2, centre + 235, mf.tr("Data"), ha="center", va="top")
    if mode == "clock":
        sync = d["sync"]
        note = "Measured CFO: {hz:.0f} Hz\n= clock error {ppm:.1f} ppm\n= slope {slope:.1f} degrees per chirp"
        ax.text(end - 0.5, centre - 245, mf.tr(note).format(
            hz=sync.cfo_bins * P.bw / P.n, ppm=sync.ppm, slope=np.degrees(slope) * P.n),
            ha="right", va="bottom", fontsize=9)
    ax.set_title(mf.tr("Predicting the timing"), fontsize=11, loc="left")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    error = d["errors"][mode]
    first, second = 0.5 + 0j, 0.5 * np.exp(-1j * error)
    draw_sum(ax2, first, second, total=color)
    ax2.text(0, -0.72, mf.tr("Off by {e:.0f} degrees: height {s:.2f}").format(
        e=abs(np.degrees(error)), s=abs(first + second)), fontsize=11)
    peak_axes(ax2, (-0.15, 1.15), (-0.85, 0.65), color)
    ax2.set_title(mf.tr("Adding at the last data chirp"), fontsize=11, loc="left")
    fig.tight_layout()
    mf.save(fig, f"method_{mode}.png")


def peak_axes(ax, xlim, ylim, total=INK):
    """Blank square axes with a name for each arrow. / 日本語: 矢印を描く場所と、矢印の名前。"""
    ax.plot([], [], color="#f2a600", lw=3, label=mf.tr("Before the wrap"))
    ax.plot([], [], color="#ee7fac", lw=3, label=mf.tr("After the wrap"))
    ax.plot([], [], color=total, lw=2, label=mf.tr("Sum"))
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1)


def method_magnitude():
    """Adding lengths keeps the signal whole but also lifts the noise.

    日本語: 長さだけを足すと信号は消えないが、雑音の山も高くなる、という図。
    矢印の向きと長さは、説明のために決めた例です。
    """
    purple = mf.STYLE["magnitude"][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    cases = (
        ("Right answer: both tones hold signal", 0.5 + 0j, 0.5 * np.exp(2.2j)),
        ("Wrong answer: only noise", 0.32 + 0j, 0.28 * np.exp(-2.0j)),
    )
    for ax, (title, a, b) in zip(axes, cases):
        draw_sum(ax, a, b, y=0.45)
        ax.text(-0.02, 0.98, mf.tr("Add as arrows") + f": {abs(a + b):.2f}", fontsize=11)
        draw_sum(ax, abs(a) + 0j, abs(b) + 0j, y=-0.25, total=(0, 0, 0, 0))
        ax.plot([0, abs(a) + abs(b)], [-0.35, -0.35], color=purple, lw=4)
        ax.text(-0.02, -0.13, mf.tr("Add lengths only") + f": {abs(a) + abs(b):.2f}", fontsize=11)
        peak_axes(ax, (-0.1, 1.2), (-0.45, 1.1))
        ax.set_title(mf.tr(title), fontsize=11, loc="left")
    fig.tight_layout()
    mf.save(fig, "method_magnitude.png")


if __name__ == "__main__":
    example = pick_example()

    def draw_all():
        why_wrap()
        method_magnitude()
        for mode in MODES:
            method_line(example, mode)

    mf.in_each_language(draw_all)
    error_table()
