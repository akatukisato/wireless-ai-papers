"""Tests for the DeRa comparison. Run with `pytest`.

日本語: DeRaのプログラムが正しく動くかを確かめる「答え合わせ」のファイルです。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import compare
import dera
import validate_dera as validate
from dera import uc
from loratk.phy import Impairments, LoRaParams, awgn, base_chirp_cycles, modulate
from loratk.theory import noncoherent_ser, snr_at_ser


def send(p, imp, snr_db, seed=0):
    """One noisy packet and its symbols. / 日本語: パケットを1つ作って、雑音を混ぜます。"""
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, p.n, p.n_payload)
    return symbols, awgn(modulate(symbols, p, imp), snr_db, p, rng)


@pytest.mark.parametrize("sf,ppm", [(7, -9.0), (7, 0.0), (10, 9.0)])
def test_coherent_synchroniser_is_much_finer(sf, ppm):
    """Without a phase jump the CFO error is far below that of the peak positions.

    日本語: 合図を全部そろえると、周波数のずれを何倍も細かく測れるか。
    """
    p = LoRaParams(sync_word=(8, 16), **compare.setup(sf))
    ours, plain = [], []
    for seed in range(10):
        imp = Impairments(1.3, ppm)
        _, r = send(p, imp, snr_at_ser(sf) + 2, seed)
        ours.append(dera.synchronize(r, p).cfo_bins - imp.cfo_bins(p))
        plain.append(uc.synchronize(r, p).cfo_bins - imp.cfo_bins(p))
    assert np.abs(ours).max() < 0.02
    assert np.std(ours) < np.std(plain) / 4


def test_error_free_at_high_snr():
    """Both stages read a strong packet. / 日本語: 強い信号なら、1つも間違えないか。"""
    p = LoRaParams(sync_word=(8, 16), **compare.setup(8))
    symbols, r = send(p, Impairments(-0.7, 6.0), 5)
    sync = dera.synchronize(r, p)
    s = uc.front_end(r, p, sync)
    assert np.array_equal(dera.stage1(s, sync), symbols)
    assert np.array_equal(dera.stage2(s, sync, p), symbols)


def test_sync_word_and_carried_phase():
    """Sync-word chirps carry their values, and jumps add up over the packet if asked.

    日本語: 同期語の数字が正しく入り、飛んだ分が正しく積み重なるか。
    """
    p = LoRaParams(sf=7, osr=1, n_payload=3, sync_word=(8, 16))
    x = modulate([0, 0, 0], p, Impairments(jump=0.5, carry_jump=True), guard=0)
    base = x[: p.n]
    spectrum = np.fft.fft(x[8 * p.n : 10 * p.n].reshape(2, -1) * base.conj())
    assert np.array_equal(np.abs(spectrum).argmax(axis=1), [8, 16])
    starts = np.angle((x[p.payload_start :].reshape(3, -1) * base.conj()).sum(axis=1))
    np.testing.assert_allclose(starts, [5.0 - 2 * np.pi, 5.5 - 2 * np.pi, 6.0 - 2 * np.pi], atol=1e-6)


def error_rates(kind, snr_offset, packets=60):
    """SER of all methods at SF7. / 日本語: SF7で、全部の方法の間違いの割合を調べます。"""
    total = dict.fromkeys(compare.METHODS, 0)
    snr = snr_at_ser(7) + snr_offset
    errors, _ = compare.simulate((compare.setup(7), snr, kind, {}, packets, 0))
    for m in total:
        total[m] = errors[m] / (packets * compare.PAYLOAD[7])
    return total, noncoherent_ser(snr, 7)


def test_stage_2_beats_the_symbol_by_symbol_limit_only_without_a_jump():
    """The common phase helps when nothing breaks it, and hurts when something does.

    日本語: 全体をそろえる読み方は、飛びがなければ限界を超え、飛びがあると失敗するか。
    """
    clean, limit = error_rates("none", 0.5)
    assert clean["dera2"] < 0.85 * limit
    assert clean["dera1"] == pytest.approx(clean["clock"], abs=0.02)
    jumping, _ = error_rates("constant", 0.5)
    assert jumping["dera2"] > 2 * jumping["clock"]


def test_random_jumps_leave_only_the_magnitude_sum():
    """A jump that changes every chirp cannot be predicted.

    日本語: 飛びが1本ごとにばらばらなら、予想する方法は紫に負けるか。
    """
    ser, _ = error_rates("random", 1.0, packets=30)
    assert ser["magnitude"] < min(ser["clock"], ser["dera1"], ser["dera2"])


def test_packet_repair_rule():
    """One wrong symbol per block of eight is repaired. / 日本語: 8個に1個の間違いは直せるか。"""
    wrong = np.zeros(20, bool)
    wrong[[0, 9, 19]] = True
    assert dera.packet_ok(wrong)
    wrong[1] = True
    assert not dera.packet_ok(wrong)


def test_trimming_equals_filtering():
    """Trimmed tones and filtered tones give nearly the same error rate.

    validate_dera.py builds LoRaTrimmer from the filtered spectra; this measures it directly.
    日本語: 「音が鳴っている間だけ測る」方法と「ふるい」を使う方法が、ほぼ同じ成績になるか。
    """
    p = LoRaParams(sync_word=(8, 16), **compare.setup(7))
    rng = np.random.default_rng(0)
    imp = Impairments(0.0, 0.0)
    k = np.arange(p.n * p.osr) / p.osr
    h = np.arange(p.n)[:, None]
    late = k >= p.n - h
    tone = np.exp(-2j * np.pi * h * k / p.n)
    first, second = tone * ~late, tone * np.exp(2j * np.pi * k) * late
    starts = p.payload_start + np.arange(p.n_payload) * p.n
    direct = filtered = 0
    for _ in range(100):
        symbols = rng.integers(0, p.n, p.n_payload)
        r = awgn(modulate(symbols, p, imp), -10, p, rng)
        windows = uc._windows(r, starts, p, p.osr, 4) * np.exp(-2j * np.pi * base_chirp_cycles(k, p.n))
        power = np.abs(windows @ first.T) ** 2 + np.abs(windows @ second.T) ** 2
        direct += np.mean(power.argmax(axis=1) != symbols) / 100
        filtered += np.mean(validate.trimmer(uc.front_end(r, p, validate.true_sync(imp, p))) != symbols) / 100
    assert filtered == pytest.approx(direct, abs=0.03)


def test_validation_without_noise():
    """Every receiver, baselines included, reads a strong packet. / 日本語: 強い信号なら、どの受信機も読めるか。"""
    count = validate.gains((7, 10, 4, 0))
    for case in ("perfect", "estimated"):
        for name in validate.RECEIVERS:
            assert count[f"{case}|{name}"] == [0, 0]


def test_thresholds_agree_with_the_papers_plots():
    """With missed packets counted as in the paper, saved thresholds stay within 1.5 dB of its plots.

    日本語: 論文と数え方をそろえると、「何dBまで読めたか」が論文と1.5 dB以内で合うか。
    """
    results = Path(__file__).parents[1] / "results"
    paper = json.loads((results / "paper_figures.json").read_text())
    ours = validate.with_missed_packets(json.loads((results / "validation.json").read_text())["gains"])
    for sf, thresholds in ours.items():
        for key, values in thresholds.items():
            for name, snr in values.items():
                assert snr == pytest.approx(paper[key][name][int(sf) - 7], abs=1.5)
