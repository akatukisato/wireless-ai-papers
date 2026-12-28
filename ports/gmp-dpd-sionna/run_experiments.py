"""A 5G-like link in Sionna with a distorting amplifier, without and with DPD. Writes results.json.

One antenna, 200 MHz OFDM signal, LDPC code, pilots, noise. Every case has the same received signal
quality before distortion (SNR), so differences come from the amplifier alone.

    python run_experiments.py

日本語
------
Sionnaの中で、データを電波で送って受け取るまでをまねて、DPDの効き目を調べるファイルです。
途中に「ゆがむまねアンプ」を入れ、受け取ったデータの読みまちがいがどれだけ増えるかを測ります。
"""

import json
from pathlib import Path

import numpy as np
import torch
from sionna.phy import config
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (LMMSEEqualizer, LSChannelEstimator, OFDMDemodulator, OFDMModulator, ResourceGrid,
                             ResourceGridMapper)

from dpdtk.sionna_blocks import AMPLIFIERS, Amplifier, IntegerPredistorter, Polynomial, limited

HERE = Path(__file__).parent
DESIGN = HERE.parent / "gmp-dpd-c" / "designs" / "apa200_12bit"
FFT, SPACING, ACTIVE = 8192, 120e3, 1650  # 983.04 MS/s, 198 MHz occupied / 198 MHz幅の信号
CODEWORDS, RATE = 24, 0.8
SNR = {6: np.arange(14, 24.1, 1.0), 8: np.arange(18, 32.1, 1.0)}  # bits per symbol: dB


def band_filter(wave):
    """Remove OFDM's own side lobes beyond the band, as every transmitter does.

    日本語: OFDMという送り方は、アンプがなくても少し外にもれる。本物の送信機と同じように、
    先にフィルターで消しておく。そうしないと、アンプのせいのもれが見えない。
    """
    f = torch.fft.fftfreq(wave.shape[-1], 1 / (FFT * SPACING / 1e6)).abs()
    keep = 0.5 + 0.5 * torch.cos(torch.pi * ((f - 99.2) / 2.8).clamp(0, 1))
    return torch.fft.ifft(torch.fft.fft(wave) * keep)


class Link:
    """Bits -> OFDM -> (DPD) -> amplifier -> noise -> bits. / 送ってから受け取るまで"""

    def __init__(self, bits):
        side = (FFT - ACTIVE) // 2
        grid = ResourceGrid(14, FFT, SPACING, num_guard_carriers=[side, FFT - ACTIVE - side - 1], dc_null=True,
                            cyclic_prefix_length=576, pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11])
        self.bits, self.grid = bits, grid
        n = int(grid.num_data_symbols) * bits // CODEWORDS
        self.source, self.encoder = BinarySource(), LDPC5GEncoder(int(n * RATE), n)
        self.decoder = LDPC5GDecoder(self.encoder, num_iter=20, hard_out=True)
        self.mapper, self.demapper = Mapper("qam", bits), Demapper("app", "qam", bits)
        self.to_grid, self.modulate = ResourceGridMapper(grid), OFDMModulator(grid.cyclic_prefix_length)
        self.demodulate = OFDMDemodulator(FFT, 0, grid.cyclic_prefix_length)
        self.estimate = LSChannelEstimator(grid, interpolation_type="lin_time_avg")
        self.equalize = LMMSEEqualizer(grid, StreamManagement(np.array([[1]]), 1))
        self.noise = AWGN()

    def send(self, slots):
        data = self.source([slots, 1, CODEWORDS, self.encoder.k])
        symbols = self.mapper(self.encoder(data).reshape(slots, 1, 1, -1))
        wave = band_filter(self.modulate(self.to_grid(symbols)))
        return data, symbols, wave / wave.abs().square().mean().sqrt()

    def receive(self, wave, symbols, snr_db):
        """Decoded bits and the error of the received symbols. / 読み取ったデータと、点のずれ"""
        clean = self.demodulate(wave)
        middle = clean[..., FFT // 2 - ACTIVE // 2:FFT // 2 + ACTIVE // 2]
        no = middle.abs().square().mean() / 10 ** (snr_db / 10)
        y = self.demodulate(self.noise(wave, no))
        h, error = self.estimate(y, no)
        got, _ = self.equalize(y, h, error, no)
        # Every case may use its true total error, noise plus distortion. / どの場合も、本当のずれを使って読む
        spread = (got - symbols).abs().square().mean()
        llr = self.demapper(got, spread).reshape(len(wave), 1, CODEWORDS, -1)
        return self.decoder(llr), float(10 * torch.log10(spread))


def leakage(wave):
    """Stronger 40 MHz neighbour over the average 40 MHz inside, in dB. / となりへのもれ"""
    pieces = wave.flatten()[:wave.numel() // FFT * FFT].reshape(-1, FFT) * torch.blackman_window(FFT, periodic=False)
    power = torch.fft.fftshift(torch.fft.fft(pieces), -1).abs().square().mean(0).double()
    f = (torch.arange(FFT) - FFT // 2) * SPACING / 1e6
    band = lambda low, high: power[(f >= low) & (f < high)].sum()
    # 2 MHz are left free for the edge of the window. / 境目の2 MHzはあける
    worst = max(band(102, 142), band(-142, -102))
    return float(10 * torch.log10(worst / (band(-100, 100) / 5))), (10 * torch.log10(power / power.max())).tolist()


def cases():
    """name -> function from unit-power waveform to amplifier output. / くらべる場合の一覧"""
    amplifier = Amplifier("apa200")
    level = AMPLIFIERS["apa200"]["recording_rms"]
    integer = IntegerPredistorter(DESIGN)
    wave = Link(8).send(1)[2] * level
    # Fit a DPD to this very amplifier: output -> input. / このアンプに合わせて、DPDを求める
    fitted = Polynomial(json.loads((HERE.parents[1] / "src" / "dpdtk" / "designs.json").read_text())["sparse_gmp"]["terms"])
    sent = wave
    for _ in range(3):  # refit on the predistorted signal / 直した信号で、求め直す
        fitted.fit(amplifier(sent), limited(sent))
        sent = fitted(wave)
    strength = lambda y: y.abs().square().mean()
    goal, low = strength(amplifier(integer(wave))), level
    for _ in range(8):  # weaker input until the outputs are equally strong / 出口の強さをそろえる
        low = low * float(torch.sqrt(goal / strength(amplifier(wave / level * low))))
    return {"ideal": lambda x: x * level, "none": lambda x: amplifier(x * level), "none, same output": lambda x: amplifier(x * low),
            "integer": lambda x: amplifier(integer(x * level)), "fitted": lambda x: amplifier(fitted(x * level))}


def needed(result, target=0.1):
    """SNR where a tenth of the blocks is lost, and what the measured distortion alone predicts.

    The prediction adds the distortion to the noise: 1.5 / SNR + distortion must equal the ideal
    amplifier's 1.5 / SNR (1.5: the noise of the symbol plus that of two averaged pilots).
    日本語: 10個に1個読めなくなる強さと、「ゆがみも雑音と同じ」と考えて計算した予想。たがいの検算になる。
    """
    table = {}
    for order, d in result["bler"].items():
        measured = {}
        for name in result["cases"]:
            i = next((i for i, v in enumerate(d[name]) if v <= target), None)
            if i:
                (x0, x1), (y0, y1) = d["snr_db"][i - 1:i + 1], d[name][i - 1:i + 1]
                measured[name] = x0 + (x1 - x0) * (y0 - target) / (y0 - y1)
        room = 1.5 / 10 ** (measured["ideal"] / 10)
        for name, case in result["cases"].items():
            left = room - (10 ** (case["evm_db"] / 10) if name != "ideal" else 0)
            table[f"{order}-QAM, {name}"] = {"measured_db": round(measured[name], 1) if name in measured else None,
                                             "predicted_db": round(10 * np.log10(1.5 / left), 1) if left > 0 else None}
    return table


def main(slots=3, rounds=4):
    config.seed = 1
    result = {"cases": {}, "bler": {}}
    chains = cases()
    link = Link(8)
    _, symbols, wave = link.send(2)
    for name, chain in chains.items():
        y = chain(wave)
        aclr, spectrum = leakage(y)
        result["cases"][name] = {"evm_db": link.receive(y, symbols, 80.0)[1], "aclr_db": aclr,
                                 "output_db": float(10 * torch.log10(y.abs().square().mean())),
                                 "spectrum_db": [round(v, 2) for v in spectrum]}
        print(name, {k: round(v, 2) for k, v in result["cases"][name].items() if k != "spectrum_db"}, flush=True)
    for bits, levels in SNR.items():
        link = Link(bits)
        wrong = {name: np.zeros(len(levels)) for name in chains}
        for _ in range(rounds):
            data, symbols, wave = link.send(slots)
            for name, chain in chains.items():
                y = chain(wave)
                for i, snr in enumerate(levels):
                    got, _ = link.receive(y, symbols, snr)
                    wrong[name][i] += float((got != data).any(-1).sum())
        total = rounds * slots * CODEWORDS
        result["bler"][str(2**bits)] = {"snr_db": levels.tolist(), "blocks": total, **{k: (v / total).tolist() for k, v in wrong.items()}}
        for name in chains:
            print(2**bits, name, np.round(wrong[name] / total, 2).tolist(), flush=True)
    result["needed_snr"] = needed(result)
    print(json.dumps(result["needed_snr"], indent=1))
    (HERE / "results.json").write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with torch.no_grad():
        main()
