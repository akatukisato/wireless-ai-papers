"""Run the block inside GNU Radio: spectrum with and without DPD, and speed. Writes results.json.

Use the Python that has GNU Radio:

    PYTHONPATH=../../src python3 run_experiments.py

日本語
------
部品を本物のGNU Radioの中で動かして、調べるファイルです。
1. ためしの配線図と同じつなぎ方で、DPDを入れたときと切ったときのもれをくらべる
2. 1秒に何点を処理できるかを測る
"""

import json
import time
from pathlib import Path

import numpy as np
from gnuradio import analog, blocks, channels, filter, gr
from gnuradio.fft import window

from dpdtk.gnuradio_block import predistorter
from dpdtk.stream import find_compiler

HERE = Path(__file__).parent
DEMO = HERE / "examples" / "demo_12bit"
READY = HERE.parent / "gmp-dpd-c" / "designs"
RATE, BAND, BETA, BINS = 1e6, 100e3, -0.25, 1000


def signal(level=1.0):
    """The demo's source. / ためしの配線図と同じ信号"""
    taps = filter.firdes.low_pass(1, RATE, BAND, 20e3, window.WIN_BLACKMAN)
    return analog.noise_source_c(analog.GR_GAUSSIAN, 0.56 * level, 1), filter.fir_filter_ccf(1, taps)


def spectrum(active, level=1.0, n=1_000_000):
    """Power in each of BINS equal slices of frequency. / 周波数ごとの強さ"""
    flow, sink, dpd = gr.top_block(), blocks.vector_sink_c(), predistorter(DEMO, active)
    flow.connect(*signal(level), blocks.head(gr.sizeof_gr_complex, n), dpd, channels.distortion_3_gen(BETA), sink)
    flow.run()
    y = np.array(sink.data())[2000:]
    y = y[:len(y) // BINS * BINS].reshape(-1, BINS) * np.blackman(BINS)
    return np.fft.fftshift(np.mean(np.abs(np.fft.fft(y)) ** 2, 0))


def wanted(power):
    """Power inside the wanted band. / 送りたい場所の強さ"""
    f = np.fft.fftshift(np.fft.fftfreq(BINS, 1 / RATE))
    return power[np.abs(f) < BAND].sum()


def same_power(target):
    """DPD off, with the input turned down until the output is as strong as with DPD.

    日本語: DPDがあると出口が少し弱くなり、それだけでもゆがみが減る。公平にくらべるため、
    DPDなしの方も、入口を弱めて、出口の強さをそろえる。
    """
    level = 1.0
    for _ in range(5):
        power = spectrum(False, level)
        level *= np.sqrt(target / wanted(power))
    return power


def leakage(power):
    """Worse neighbour (same width, 40 kHz gap) over the wanted band, in dB. / となりへのもれ"""
    f = np.fft.fftshift(np.fft.fftfreq(BINS, 1 / RATE))
    part = lambda centre: power[np.abs(f - centre) < BAND].sum()
    step = 2 * BAND + 40e3
    return float(10 * np.log10(max(part(-step), part(step)) / part(0)))


def speed(design, buffer=0, seconds=2.0):
    """Million samples per second, best of 3. / 1秒に処理できる点の数（100万点）"""
    x = (0.25 * np.random.default_rng(0).standard_normal((100_000, 2)) @ [1, 1j]).tolist()
    best, n = 0, 2_000_000
    for attempt in range(4):
        flow = gr.top_block()
        head, dpd = blocks.head(gr.sizeof_gr_complex, n), predistorter(design)
        if buffer:
            head.set_min_output_buffer(buffer)
            dpd.set_min_output_buffer(buffer)
        flow.connect(blocks.vector_source_c(x, True), head, dpd, blocks.null_sink(gr.sizeof_gr_complex))
        start = time.perf_counter()
        flow.run()
        rate = n / (time.perf_counter() - start)
        if attempt:
            best = max(best, rate)
        n = int(rate * seconds)  # the first run only finds the length / 1回目は長さを決めるだけ
    return best / 1e6


def main():
    off, on = spectrum(False), spectrum(True)
    fair = same_power(wanted(on))
    result = {"gnuradio": gr.version(), "compiler": Path(find_compiler()).name,
              "leakage_db": {"off": leakage(off), "off, same output power": leakage(fair), "on": leakage(on)},
              "output_change_db": float(10 * np.log10(wanted(on) / wanted(off))),
              "speed_msps": {d.name: {"default": speed(d), "buffer 32768": speed(d, 32768)} for d in sorted(READY.iterdir())}}
    print(json.dumps(result, indent=1))
    level = lambda p: [round(v, 2) for v in (10 * np.log10(p / on.max())).tolist()]
    result["spectrum_db"] = {"off": level(fair), "on": level(on)}
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
