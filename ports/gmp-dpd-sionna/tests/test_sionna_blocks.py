"""Checks for the Sionna blocks. / Sionnaの部品の答え合わせ"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sionna.phy")

from dpdtk.backbones import SparseGMP
from dpdtk.integer import IntegerGMP, to_input
from dpdtk.sionna_blocks import AMPLIFIERS, Amplifier, IntegerPredistorter, Polynomial, limited

TERMS = [(0, 0, 0), (2, 0, 0), (0, 3, 3), (1, 4, 0), (3, 0, 5), (6, 1, 0)]


def signal(shape, size=0.3):
    v = np.random.default_rng(0).normal(0, size / np.sqrt(2), (*shape, 2)) @ [1, 1j]
    return torch.as_tensor(v, dtype=torch.complex64)


def mild():
    """A made-up predistorter. / 答え合わせ用のDPD"""
    c = [0.9 + 0.05j, 0.12 - 0.03j, 0.04j, -0.05, 0.06, 0.02]
    m = SparseGMP(TERMS)
    with torch.no_grad():
        m.coefficients.copy_(torch.view_as_real(torch.tensor(c, dtype=torch.complex128)))
    return m


@pytest.mark.parametrize("bits", [6, 8, 12])
def test_same_integers_as_the_reference(bits, tmp_path):
    """Many signals at once, also far too strong ones, equal the Python reference (and so C).

    日本語: たくさんの信号を同時に入れても、強すぎる信号でも、整数版のお手本と全部同じ。
    """
    reference = IntegerGMP(mild(), bits)
    (tmp_path / "gmp_design.h").write_text(reference.header(), encoding="utf-8")
    x = signal((2, 3, 4000))
    x[1] *= 6
    y = IntegerPredistorter(tmp_path)(x)
    assert y.shape == x.shape and y.dtype == torch.complex64
    for got, one in zip(y.reshape(6, -1), x.reshape(6, -1)):
        assert np.array_equal(got.numpy() * reference.high, reference.run(to_input(one.numpy().astype(complex))) @ [1, 1j])


def test_other_files_are_refused(tmp_path):
    (tmp_path / "gmp_design.h").write_text("#define DPD_BITS 8")
    with pytest.raises(ValueError):
        IntegerPredistorter(tmp_path)


def test_polynomial_starts_as_a_wire():
    x = signal((2, 500))
    assert torch.equal(Polynomial(TERMS)(x), x)


def in_band(amplifier, name, n=20000):
    """A signal like the recording: same width and level. / 記録と同じ幅と強さの信号"""
    f = torch.fft.fftfreq(n, 1 / amplifier.sample_rate).abs()
    x = torch.fft.ifft(torch.fft.fft(signal((2, n))) * (f < amplifier.bandwidth / 2))
    return x * AMPLIFIERS[name]["recording_rms"] / x.abs().square().mean().sqrt()


def error(y, x):
    """Error after the best single gain, in dB. / 倍率をそろえたあとの、ずれ"""
    x, y = x[..., 100:], y[..., 100:]
    gain = (x.conj() * y).sum() / x.abs().square().sum()
    return float(10 * torch.log10((y - gain * x).abs().square().sum() / y.abs().square().sum()))


@pytest.mark.parametrize("name,design", [("apa200", "apa200_12bit"), ("dpa160", "dpa160_10bit")])
def test_designs_correct_the_amplifiers(name, design):
    """Designs made earlier, on other amplifier models, still remove most distortion here.

    日本語: 前に別の「まね役」で作った設計でも、ゆがみが10 dB以上減る。
    """
    amplifier = Amplifier(name)
    x = in_band(amplifier, name)
    dpd = IntegerPredistorter(Path(__file__).parents[2] / "gmp-dpd-c" / "designs" / design)
    assert error(amplifier(dpd(x)), x) < error(amplifier(x), x) - 10


def test_amplifier_input_is_limited():
    amplifier = Amplifier("apa200")
    x = 3 * in_band(amplifier, "apa200")
    assert torch.allclose(amplifier(x), amplifier(limited(x)))


def test_fit_undoes_a_known_distortion():
    z = signal((3, 5000), 0.25)
    want = z + 0.2 * z * z.abs() ** 2 - 0.1j * z * z.abs()
    block = Polynomial([(0, 0, 0), (1, 0, 0), (2, 0, 0)]).fit(z, want)
    assert (block(z) - want).abs().max() < 1e-3


def test_learning_through_the_amplifier():
    """Gradients reach the predistorter through the amplifier. / アンプごしに学習できる"""
    amplifier, dpd = Amplifier("apa200"), Polynomial([(0, 0, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0)], trainable=True)
    x, losses = in_band(amplifier, "apa200", 4000), []
    rule = torch.optim.Adam(dpd.parameters(), 0.01)
    for _ in range(60):
        loss = (amplifier(dpd(x)) - x).abs().square().mean()
        rule.zero_grad()
        loss.backward()
        rule.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0]
