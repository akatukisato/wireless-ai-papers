"""Tests for the UniChirp receiver and the shared blocks. Run with `pytest`.

日本語: プログラムが正しく動くかを自動で確かめる「答え合わせ」のファイルです。
答えが分かっている問題を解かせて、合っているかを調べます。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import environments
import unichirp as uc
import validate
from loratk.fixedpoint import fft_fixed, quantize
from loratk.phy import Impairments, LoRaParams, awgn, modulate
from loratk.theory import noncoherent_ser, snr_at_ser


def wrap(x):
    """Angle folded into one turn. / 日本語: 角度を1回転の中に収めます。"""
    return np.angle(np.exp(1j * x))


def receive(p, imp, snr_db, seed=0, **front):
    """Send one random packet and receive it.

    日本語: でたらめな数字を1パケット分送り、受信するところまで行います。
    """
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, p.n, p.n_payload)
    r = awgn(modulate(symbols, p, imp), snr_db, p, rng)
    sync = uc.synchronize(r, p)
    return symbols, sync, uc.front_end(r, p, sync, **front)


def test_critically_sampled_chirp_is_a_pure_tone():
    """Each symbol dechirps to one tone at its own value.

    日本語: 雑音がなければ、送った数字の場所にきれいな山が1つできるか。
    """
    p = LoRaParams(sf=7, osr=1, n_payload=4)
    symbols = np.array([0, 1, 64, 127])
    x = modulate(symbols, p, guard=0)[p.payload_start :].reshape(4, p.n)
    base = modulate(np.zeros(4, int), p, guard=0)[: p.n]
    spectrum = np.abs(np.fft.fft(x * base.conj())) / p.n
    assert np.array_equal(spectrum.argmax(axis=1), symbols)
    np.testing.assert_allclose(spectrum.max(axis=1), 1, atol=1e-9)


@pytest.mark.parametrize("sf", [7, 9, 12])
def test_phase_model_matches_the_waveform(sf):
    """Eq. (7)/(11): the measured phase between the tones follows jump + 2*pi*tau(t).

    日本語: 2つの山のタイミングのずれが、計算式どおりになっているか。
    """
    p = LoRaParams(sf=sf, n_payload=6)
    imp = Impairments(timing=1.3, ppm=8.0, jump=2.0)
    symbols, sync, s = receive(p, imp, 60, filtered=False)
    i = np.arange(p.n_payload)
    measured = np.angle(s.second[i, symbols] * s.first[i, symbols].conj())
    t = s.wrap_time[i, symbols]
    expected = imp.jump + 2 * np.pi * (imp.timing - imp.ppm * 1e-6 * t)
    assert np.abs(wrap(measured - expected)).max() < 0.15
    for mode in ("fit", "bounded", "clock"):
        predicted = uc.predict_phase(s, sync, mode)[i, symbols]
        assert np.abs(wrap(predicted - expected)).max() < 0.1


@pytest.mark.parametrize("ppm", [-9.0, 0.0, 9.0])
@pytest.mark.parametrize("sf", [7, 10])
def test_synchroniser(sf, ppm):
    """CFO and timing are recovered.

    日本語: 周波数と時刻のずれを、正しく測れるか。
    """
    p = LoRaParams(sf=sf)
    imp = Impairments(timing=-1.4, ppm=ppm)
    _, sync, _ = receive(p, imp, 20)
    assert sync.cfo_bins == pytest.approx(imp.cfo_bins(p), abs=0.05)
    assert sync.shift + sync.tau(0) == pytest.approx(imp.timing, abs=0.05)


@pytest.mark.parametrize("bw,osr", [(125e3, 8), (250e3, 4), (500e3, 2)])
def test_error_free_at_high_snr(bw, osr):
    """No errors when the signal is strong.

    日本語: 信号が十分に強ければ、1つも間違えないか。
    """
    p = LoRaParams(sf=8, bw=bw, osr=osr)
    symbols, sync, s = receive(p, Impairments(0.7, -6.0, 3.0), 5)
    for mode in ("fit", "bounded", "clock"):
        assert np.array_equal(uc.fuse_coherent(s, uc.predict_phase(s, sync, mode)), symbols)
    assert np.array_equal(uc.fuse_magnitude(s), symbols)
    assert np.array_equal(uc.fuse_search(s), symbols)


def test_opposite_phase_defeats_plain_addition():
    """Tones in opposite phase cancel.

    日本語: タイミングが正反対だと、そのまま足したときに消えてしまうか。
    """
    p = LoRaParams(sf=7, n_payload=4)
    symbols = np.full(4, 64)
    r = modulate(symbols, p, Impairments(jump=np.pi))
    sync = uc.Sync(0.0, 0.0, 0, 0.0, 0.0)
    s = uc.front_end(r, p, sync)
    i = np.arange(4)
    assert np.abs(s.first + s.second)[i, symbols].max() < 0.05
    assert np.abs(s.first - s.second)[i, symbols].min() > 0.9


def test_filter_halves_the_noise_after_fusion():
    """The filter gains 3 dB after the FFT, whatever the oversampling ratio.

    日本語: 「ふるい」を通すと、最後に残る雑音がちょうど半分になるか。
    """
    for osr in (4, 8):
        p = LoRaParams(sf=8, osr=osr, n_payload=200)
        rng = np.random.default_rng(0)
        noise = awgn(np.zeros((p.n_chips + 8) * osr), 0, p, rng)
        sync = uc.Sync(0.0, 0.0, 0, 0.0, 0.0)
        power = [
            np.mean(np.abs(s.first + s.second) ** 2)
            for s in (uc.front_end(noise, p, sync, filtered=f) for f in (False, True))
        ]
        assert 10 * np.log10(power[0] / power[1]) == pytest.approx(3.0, abs=0.3)


def test_theory_matches_direct_simulation():
    """The limit agrees with a direct count.

    日本語: 理論の限界の計算が、実際に数えた結果と合っているか。
    """
    sf, snr = 7, -11.0
    rng = np.random.default_rng(1)
    es = 2**sf * 10 ** (snr / 10)
    z = (rng.standard_normal((40000, 2**sf, 2)) @ [1, 1j]) / np.sqrt(2)
    z[:, 0] += np.sqrt(es)
    ser = np.mean(np.abs(z).argmax(axis=1) != 0)
    assert noncoherent_ser(snr, sf) == pytest.approx(ser, abs=0.006)
    assert noncoherent_ser(snr_at_ser(sf), sf) == pytest.approx(0.1, abs=1e-6)


def test_receiver_reaches_but_does_not_beat_the_limit():
    """Close to the limit, never past it.

    日本語: 限界に近い成績が出るか。限界を超えていたら、どこかがおかしい。
    """
    p = LoRaParams(sf=7)
    snr = snr_at_ser(7)
    wrong = 0
    for seed in range(100):
        rng = np.random.default_rng([5, seed])
        imp = Impairments(rng.uniform(-2, 2), rng.uniform(-10, 10), rng.uniform(0, 6.28))
        symbols, sync, s = receive(p, imp, snr, seed=seed + 1000)
        wrong += np.sum(uc.fuse_coherent(s, uc.predict_phase(s, sync, "clock")) != symbols)
    assert 0.08 < wrong / (100 * p.n_payload) < 0.15


def test_fixed_point_fft():
    """The coarse FFT converges as bits are added.

    日本語: 目の粗いFFTが、ビット数を増やすほど正確になるか。
    """
    rng = np.random.default_rng(2)
    x = 0.3 * (rng.standard_normal((3, 64)) + 1j * rng.standard_normal((3, 64)))
    x = np.clip(x.real, -0.7, 0.7) + 1j * np.clip(x.imag, -0.7, 0.7)
    exact = np.fft.fft(x) / 64
    np.testing.assert_allclose(fft_fixed(x, 24, 24), exact, atol=1e-5)
    error = [np.abs(fft_fixed(x, b, b) - exact).std() for b in (8, 10, 12)]
    assert error[0] > 2 * error[1] > 4 * error[2]


def test_quantizer_saturates():
    """Out-of-range values stop at the ends.

    日本語: ものさしの端を超えた数が、端の値になるか。
    """
    assert quantize(np.array([5.0]), 8)[0] == 127 / 128
    assert quantize(np.array([-5.0]), 8)[0] == -1


def test_decimation_costs_nothing():
    """Decimating after the filter loses nothing.

    日本語: 記録を間引いても、間違いが増えないか。
    """
    p = LoRaParams(sf=7, n_payload=40)
    wrong = {True: 0, False: 0}
    for seed in range(60):
        for decimate in wrong:
            symbols, sync, s = receive(p, Impairments(0.4, 5.0, 1.0), -11, seed, decimate=decimate)
            wrong[decimate] += np.sum(uc.fuse_coherent(s, uc.predict_phase(s, sync, "clock")) != symbols)
    assert abs(wrong[True] - wrong[False]) < 0.02 * 60 * p.n_payload


@pytest.mark.parametrize("condition", environments.CONDITIONS)
def test_environment_conditions_run(condition, monkeypatch):
    """Every condition is readable when the signal is strong enough.

    日本語: 信号が十分に強ければ、どの条件でもほとんど読み取れるか。
    """
    monkeypatch.setattr(environments, "MARGIN_DB", 12.0)
    errors = environments.receive_errors((condition, 7, 5, 0))
    assert errors["clock"] <= 5  # of 100 symbols / 100個のうち5個まで


def test_paper_snr_is_full_band():
    """Every gain on the slides beats the limit if the SNR is in-band, none if it is full-band.

    日本語: 論文のSNRは「1 MHzの幅で測った値」でないと、理論の限界をこえてしまうことを確かめる。
    """
    for row in validate.check_claims():
        assert row["limit_if_in_band"] < row["gain_points"] < row["limit_if_full_band"]


def test_filter_removes_nine_db_from_the_waveform():
    """The paper's 10 log10(Fs/BW) holds for the waveform itself.

    日本語: 波そのものから減る雑音は、論文の式と同じ約9 dBになるか。
    """
    assert abs(validate.noise_removed()["16"] - 9.03) < 0.3


def test_validation_changes_run():
    """Every changed condition runs, and a strong signal is read without errors.

    Coarse offset correction ("whole_bins") may still fail: it can miss by a full bin.

    日本語: 条件を変えた実験が動き、強い信号ならまちがえないか。
    ずれを粗くしか直さない条件（whole_bins）だけは、強い信号でも少しまちがえる。
    """
    for name, change in validate.FACTORS.items():
        symbols_wrong, _ = validate.simulate((7, 125e3, 12.0, change, 2, 0))
        assert symbols_wrong["clock"] <= (10 if name == "whole_bins" else 0), name
