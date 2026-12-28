# Noise-shaped low-bit digital predistortion (DPD), built on OpenDPD

English | [日本語](README.ja.md)

> **日本語：** 8ビットの粗い計算で出る「丸め誤差」を、となりの電波の場所から追い出す提案です。やさしい説明は[日本語版](README.ja.md)にあります。

Error feedback, long used in audio and data converters, applied to every rounding step *inside* a
low-bit predistorter. Tested in simulation on two public amplifier recordings with
[OpenDPD](https://github.com/lab-emi/OpenDPD) 2.5.0.

## In short

- **Adjacent-channel leakage improves.** With 8-bit arithmetic on amplifier A, ACLR goes from −41.4
  to −46.2 dB (floating point: −48.2). That beats plain 9-bit arithmetic (−45.0 dB) at about 9%
  fewer bit operations.
- **Emission farther out rises by 1 to 2 dB.** Shaping can only move
  noise, not remove it.
- **In-band accuracy does not improve.** Only more bits help there.
- **Use it when the word length is fixed and the adjacent channel is the limit.** If bits are free
  to choose, 9 to 10 bits give a better overall result.

> **Not published:** the code of this proposal, its experiments and the filter design. This page gives the idea and the results,
> which cannot be reproduced from this repository alone.

We do not claim novelty; see [prior work and patents](#prior-work-and-patents).

## Background

A power amplifier distorts strong signals, which leaks power into neighbouring channels (measured as
ACLR; more negative is better). Digital predistortion (DPD) distorts the signal the opposite way first.

![Distortion and repair](../../papers/fsnn-dpd-2026/figures/problem.png)

*Left: a recorded amplifier. Right: simulated output spectrum with and without DPD; grey bands are the adjacent channels.*

A GMP sums many products "signal × envelope^k", with present and past samples, each
with its own coefficient. The *sparse* GMP keeps only the most useful of 2420 candidate terms, picked
one at a time by how much of the remaining error they explain (orthogonal matching pursuit). "30 terms"
means 30 such products. It is not a neural network.

Amplifiers A (200 MHz signal) and B (160 MHz) are two public recordings shipped with OpenDPD. Scores
use models of them, not the devices.

## The problem with existing methods

A polynomial predistorter rounds after every product. Plain rounding noise is white, so part of it
lands in the adjacent channels, where little else is present.

| Existing approach | Strength | Weakness |
|---|---|---|
| Plain 8-bit rounding | Simplest | ACLR 7 dB worse on amplifier A |
| More bits | Improves everything | Multiplier area grows with the square of the width; not possible on fixed 8-bit hardware |
| Shaping the output word only | Very cheap, well known | Noise from the inner products has already been mixed in |
| Quantization-aware training, e.g. [MP-DPD](https://arxiv.org/abs/2404.15364) | Keeps multipliers small | Does not control where the noise goes; needs retraining |

## Method

![One rounding step](figures/idea.png)

Every rounding step keeps its last errors and corrects the next samples, so the error leaves through a
transfer function N(z) that is small in the adjacent channels. The filter design is not published.

1. **All rounding steps over time are shaped**: input, distinct products x·|x|^k, and output. The output is linear in the products, so a notch in their error survives.
2. **The notch is kept narrow.** The mean of log|N| over frequency cannot be negative
   (Gerzon and Craven), so noise removed in one band must return elsewhere. The notch is as wide as
   needed and the increase elsewhere stays below 3 dB.
3. **No multipliers.** The weights need only shifts and additions.

Signal flow: shaped 8-bit input → envelope → shaped 8-bit products → 8-bit coefficients and wide
sum → shaped 8-bit output. Coefficient rounding is constant over time and cannot be shaped.

**Parallel form.** Hardware often computes several samples per clock, and a loop over one sample is
then hard to close. A second design uses only older errors, which allows four samples
side by side on amplifier A and three on B.

<details>
<summary>Limits of shaping, and what survives multiplication</summary>

For zeros and poles inside or on the unit circle,

```math
\frac{1}{2\pi}\int_{-\pi}^{\pi}\log\lvert N(e^{j\omega})\rvert\,d\omega=0
```

| | Amplifier A | Amplifier B |
|---|---|---|
| Error in the adjacent 40 MHz | −9.9 dB | −6.4 dB |
| Largest increase | +2.9 dB | +2.5 dB |
| Total error power | +1.5 dB | +1.2 dB |

By Jensen's inequality the total error power cannot fall. B gains less mainly because 40 MHz
is a larger share of its sample rate (6 % against 4 %).

The output is a fixed linear sum of delayed products, so a notch in the *product* errors survives. The error of the rounded *input*
is multiplied by envelope powers afterwards, which convolves the spectrum and fills the notch. Shaped error multiplied by
signals taken from the recordings:

| Multiplied by | A | B |
|---|---|---|
| 1 | −9.7 dB | −6.3 dB |
| \|x\| | −5.7 dB | −3.8 dB |
| \|x\|² | −3.1 dB | −1.9 dB |
| \|x\|⁴ | −1.0 dB | −0.1 dB |
| e^(jθ) | −1.0 dB | +0.2 dB |

Hence the products must be shaped again after the multiplication. The last row supports the explanation for PNN below: turning the
phase removes nearly all of the benefit. It is a calculation on the error alone, not a measurement inside a trained PNN.

</details>

## What is compared

The coefficients are fitted once in floating point by OpenDPD's Arena protocol. Only the rounding
changes. Recordings, amplifier models and metrics are OpenDPD's. "Far" is ours: the strongest
40 MHz band beyond the adjacent channels, relative to the strongest carrier.

| Rounding | Why it is included |
|---|---|
| Floating point | The best that can be reached |
| Plain, 6 to 12 bits | The simple method, and the "just add bits" alternative |
| Output only | Known use of noise shaping; shows whether the inner steps matter |
| **Shaped everywhere** | The proposal |
| **Shaped, parallel form** | For several samples per clock |

## Results

![Output spectrum at 8 bits](figures/spectrum.png)

**Amplifier A (200 MHz), sparse GMP with 30 terms.** dB; work in thousand bit operations per sample.

| Rounding | ACLR | In-band error | Far | Work |
|---|---|---|---|---|
| Floating point | −48.2 | −46.7 | −45.9 | – |
| 8 bit, plain | −41.4 | −36.5 | −39.6 | 12.7 |
| 8 bit, output only | −43.1 | −36.7 | −38.5 | 12.8 |
| **8 bit, shaped** | **−46.2** | −36.9 | −37.7 | 14.3 |
| 8 bit, shaped, parallel | −44.7 | −35.8 | −37.9 | 13.6 |
| 9 bit, plain | −45.0 | −40.8 | −43.1 | 15.7 |
| 10 bit, plain | −47.2 | −44.6 | −45.2 | 19.0 |
| 7 bit, plain → shaped | −35.8 → −42.3 | −31.5 → −32.0 | −34.3 → −32.1 | 10.0 → 11.6 |
| 6 bit, plain → shaped | −29.9 → −37.3 | −24.5 → −24.9 | −28.3 → −25.8 | 7.7 → 9.3 |

**Amplifier B (160 MHz), sparse GMP with 12 terms**

| Rounding | ACLR | In-band error | Far | Work |
|---|---|---|---|---|
| Floating point | −36.1 | −39.3 | −37.7 | – |
| 8 bit, plain | −35.4 | −35.5 | −36.4 | 5.1 |
| **8 bit, shaped** | **−36.0** | −35.2 | −35.6 | 5.7 |
| 9 bit, plain | −35.9 | −38.4 | −37.4 | 6.3 |
| 7 bit, plain → shaped | −33.5 → −35.5 | −30.3 → −29.8 | −32.1 → −30.7 | 4.0 → 4.6 |
| 6 bit, plain → shaped | −29.7 → −33.6 | −27.6 → −26.7 | −26.7 → −25.1 | 3.1 → 3.7 |

- Shaping the inner steps matters: 5 dB on A, against 2 dB for the output alone.
- At 6 and 7 bits the ACLR gain grows to about 7 dB, but the far emission then dominates.
- On B, 8 bits lose little to begin with, so only 0.6 dB can be gained.
- With a 12-bit output word the gain shrinks: 8 bits on A give −43.4 (plain) and −46.9 dB (shaped).

**Networks** (A, 8 bits, median of three seeds; ACLR / far). GainNet sees only envelopes and outputs
complex gains for the signal. PNN removes the signal's phase before the network and restores it afterwards.

| Predistorter | Float | Plain | Output only | Shaped | 9 bit, plain |
|---|---|---|---|---|---|
| GainNet (envelopes only) | −48.4 / −45.6 | −41.7 / −39.9 | −43.6 / −38.8 | **−46.1** / −38.4 | −45.6 / −43.7 |
| PNN (phase-normalized) | −47.2 / −46.0 | −39.5 / −37.1 | −40.6 / −36.6 | −41.6 / −34.2 | −43.8 / −41.9 |

On B, 8 bits, plain → shaped: GainNet −35.3 → −35.9 dB, PNN −34.6 → −35.2 dB.

It works for GainNet and poorly for PNN. A likely reason, not verified, is that PNN rotates its
signals, which moves the shaped error to other frequencies.

<details>
<summary>Error budget of all four ways of rounding</summary>

Amplifier A, 30 terms, 8 bits. The prediction adds the rounding error at the DPD output to the floating-point leakage of −48.2 dB in power.

| Rounding | Error in adjacent channel | Predicted | Simulated ACLR | Total error power (one output rounding = 1) |
|---|---|---|---|---|
| Plain | −42.8 dB | −41.7 dB | −41.4 dB | 3.1 |
| Output only | −44.9 dB | −43.2 dB | −43.1 dB | 3.5 |
| Shaped, parallel form | −47.4 dB | −44.8 dB | −44.7 dB | 3.8 |
| Shaped everywhere | −50.5 dB | −46.2 dB | −46.2 dB | 3.9 |

Output rounding alone contributes −46.3 dB, less than half of the plain total, so shaping only there cannot bring the error below −45.3 dB. Shaping everywhere lowers the adjacent error by 7.7 dB, worth about 1.3 bits
in that channel alone; one more bit lowers it by 6 dB at every frequency.

</details>

## Implementation cost

![Work against leakage](figures/cost.png)

| A, 30 terms | Mult. | Add | Extra words | Float | 12 bit | 10 bit | 8 bit | 8 bit shaped |
|---|---|---|---|---|---|---|---|---|
| Sparse GMP | 161 | 120 | – | −48.2 | −48.1 | −47.2 | −41.4 | – |
| + shaping | +0 | +266 (6 bit) | +152 (6 bit) | | | | | −46.2 |
| + shaping, parallel | +0 | +152 (6 bit) | +304 (6 bit) | | | | | −44.7 |

A product counts as b × b bit operations and an addition as its width. This indicates circuit size;
no circuit was built. Shaping adds 13%, a ninth bit 23%, a tenth 49%. It adds no signal latency, but
the basic form must close its loop within one sample (983 MS/s on A). On B the parallel form
hardly beats plain rounding at equal work.

<details>
<summary>How the work is counted</summary>

```math
W=M\,b^2+A\,(2b+4)+6\,S
```

M multiplications and A additions of b bits, and S = 266 six-bit additions for shaping on A. At 8 bits: 161·64 + 120·20 = 12,704,
plus 6·266 = 1,596 for shaping. In the parallel form, effort is spent where it is not needed, and the adjacent-channel reduction drops from 9.9 to 5.6 dB.

</details>

## Are the results plausible?

| Check (A, 8 bit) | Predicted from N(z) | Simulated | Verdict |
|---|---|---|---|
| Error in the adjacent channels | −9.9 dB | −7.9 dB | Plausible; coefficient rounding is not shaped |
| Next 40 MHz | −0.5 dB | −0.3 dB | Agrees |
| Everything beyond the adjacent channels | +2.4 dB | +2.5 dB | Agrees |
| OpenDPD's published 500-coefficient GMP, ACLR | −46.246 dB | −46.246 dB | The benchmark is reproduced |

<details>
<summary>Error budget for A, 30 terms, 8 bits</summary>

| Adjacent channel, relative to one carrier | Plain | Shaped |
|---|---|---|
| Residual in floating point | −48.2 dB | −48.2 dB |
| Rounding error at the DPD output | −42.8 dB | −50.5 dB |
| Power sum | −41.7 dB | −46.2 dB |
| Simulated ACLR | −41.4 dB | −46.2 dB |

Rounding noise simply adds to the residual. Coefficient rounding alone gives −55.9 dB, cannot be shaped and is about 30 % of the shaped
error. With shaping, the floating-point residual dominates, so a stronger filter could gain at most 2 dB more here.

</details>

Unknown: behaviour on a real amplifier or circuit, compliance with an emission mask (the
measurement bandwidths differ from those used here), and drift.

## Prior work and patents

Every ingredient is known. Error feedback on roundoff inside linear digital filters is classic
([example](https://ieeexplore.ieee.org/document/1296868/)), as is [optimizing the shaping
filter](http://ieeexplore.ieee.org/document/7769239/). Our searches found nothing that shapes the *inner* roundings of
a predistorter toward the adjacent channel and compares the cost with adding bits. That is not proof
that none exists.

| Found | Overlap | Difference, and what could be read |
|---|---|---|
| [US 9379742](https://patents.google.com/patent/US9379742B2/en), MediaTek | DPD combined with noise shaping | Control words of a digital PA. No rounding of inner products in the part read. Google lists it as expired for unpaid fees, not verified |
| [US 10044367](https://patents.google.com/patent/US10044367), Intel | Transmitter noise shaping with receive-band notches | The description covers the quantizer before the converter, but the claims are broad and overlap cannot be ruled out. Listed as active |
| [RX-band noise reduction](https://ieeexplore.ieee.org/document/6853405), 2014 | Configurable shaping of quantization error | Abstract only; appears to act on the output word |
| [SCALE-X](https://arxiv.org/abs/2609.08489), 2026 | Low-precision DPD | No shaping; 12 bits and up |
| [MP-DPD](https://arxiv.org/abs/2404.15364), 2024 | 8 to 16-bit neural DPD | Quantization-aware training, no shaping |
| [WO 2013/179399](https://patents.google.com/patent/WO2013179399A1/ja), [JP 2012-169696](https://patents.google.com/patent/JP2012169696A/ja) | DPD | No noise shaping |

We found no overlap in the parts read of US 10523937, 9647866, 9813086 and 9088319. Not read: CN 111034059B,
WO 2012/108421. This is not legal advice; consult a specialist before using this in a product.

<details>
<summary>How this differs from related uses of error feedback</summary>

| Use | Rounding point | Filter aimed at |
|---|---|---|
| ΔΣ converters, audio requantisation | Output | Signal band or hearing |
| Error feedback in IIR filters | Recursive sum | Noise near the filter poles |
| Transmitters protecting a band | Before the converter | Receive band |
| **This proposal** | Input, nonlinear products, output | Adjacent channel |

All follow Y = V + N(z)E. It works inside a GMP because everything after the products is linear and time-invariant; PNN's phase rotation is not.
The question for a patent check is whether a claim covers error feedback for *internal* DPD arithmetic. That is a legal question, which we leave open.

</details>

## Where it could be used

These are expectations, not tests.

| Situation | Fit | Reason |
|---|---|---|
| DPD on fixed 8-bit hardware (AI accelerators, small processors) | Good | Bits cannot be added |
| Small cells or factory radio with a close neighbour channel | Good | The adjacent channel improves; a filter after the amplifier can help farther out |
| Custom logic with free word length | Depends | 9 to 10 bits are better overall |
| Dense constellations | Poor | In-band error stays |
| A sensitive receiver farther away in frequency | Poor | Noise rises there; the filter would need a new design |
| Little oversampling | Poor | No empty band to move the noise to |

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | 説明書 |
| `results/`, `figures/`, `figures/ja/` | Results and figures | 結果と図 |
| [`../../src/dpdtk/fixedpoint.py`](../../src/dpdtk/fixedpoint.py) | `Rounder`: plain rounding only | ふつうに丸める部品 |
| [`../../src/dpdtk/`](../../src/dpdtk) | OpenDPD add-on, described in the [DPD README](../../papers/fsnn-dpd-2026#files) | OpenDPDに足す部品 |

## What you can run

Not this proposal. The sparse GMP with plain rounding runs with the code of the
[DPD paper](../../papers/fsnn-dpd-2026#run-it) and the [C port](../../ports/gmp-dpd-c#usage).

## About

A personal project, not affiliated with any employer or with the authors of OpenDPD. Recordings and
amplifier models are OpenDPD's (Apache-2.0) and are not copied here. This code is
[Apache-2.0](../../LICENSE), which does not cover third-party patents.
