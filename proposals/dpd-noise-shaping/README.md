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

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

A power amplifier distorts strong signals, which leaks power into neighbouring channels (measured as
ACLR; more negative is better). Digital predistortion (DPD) distorts the signal the opposite way first, so that
the two distortions cancel.

![Distortion and repair](../../papers/fsnn-dpd-2026/figures/problem.png)

*Left: a recorded amplifier. Right: simulated output spectrum with and without DPD; grey bands are the adjacent channels.*

### The predistorter used here: a sparse GMP

A GMP sums many products "signal × envelope^k", with present and past samples, each
with its own coefficient. The *sparse* GMP keeps only the most useful of 2420 candidate terms, picked
one at a time by how much of the remaining error they explain (orthogonal matching pursuit). "30 terms"
means 30 such products: more terms are usually more accurate and always cost more. It is not a neural network. In our
[earlier comparison](../../papers/fsnn-dpd-2026) it corrected well for few operations, which is why it is used here.

Amplifiers A (200 MHz signal) and B (160 MHz) are two public recordings shipped with OpenDPD. Scores
use models of them, not the devices.

### Terms used on this page

| Term | Meaning |
|---|---|
| ACLR | Power leaked into the adjacent channel, relative to the carrier |
| dB | Ratio of powers. All scores here are better when more negative; 10 dB less is a tenth of the power |
| Word length | Fineness of the arithmetic: 8 bits give 256 levels, 12 bits 4096 |
| Rounding error | Difference between a value and the nearest level |
| Shaping | Choosing at which frequencies the rounding error appears |
| Amplifier model | A program fitted to a recording, which distorts like the recorded amplifier |

## The problem with existing methods

A polynomial predistorter rounds after every product. Plain rounding noise is white, so part of it
lands in the adjacent channels. Under the signal nobody notices it, but those channels should be quiet.

| Existing approach | Strength | Weakness |
|---|---|---|
| Plain 8-bit rounding | Simplest | ACLR 7 dB worse on amplifier A |
| More bits | Improves everything | Multiplier area grows with the square of the width; not possible on fixed 8-bit hardware |
| Shaping the output word only | Very cheap, well known | Noise from the inner products has already been mixed in |
| Quantization-aware training, e.g. [MP-DPD](https://arxiv.org/abs/2404.15364) | Keeps multipliers small | Does not control where the noise goes; needs retraining |

## Method

![One rounding step](figures/idea.png)

**The idea in everyday terms.** A shop that always rounds a price up by 2 yen gains 2 yen on every sale. If it
remembers the 2 yen and corrects the next bill, the long-run error almost vanishes. Rounding with error feedback does the same
between samples. By choosing how much of the old errors is fed back, one chooses which frequencies become quiet.

Every rounding step keeps its last errors and corrects the next samples, so the error leaves through a
transfer function N(z) that is small in the adjacent channels. The filter design is not published.

1. **All rounding steps over time are shaped**: input, distinct products x·|x|^k, and output. The output is linear in the products, so a notch in their error survives.
2. **The notch is kept narrow.** The mean of log|N| over frequency cannot be negative
   (Gerzon and Craven), so noise removed in one band must return elsewhere. The notch is as wide as
   needed and the increase elsewhere stays below 3 dB.
3. **No multipliers.** The weights need only shifts and additions.

### Signal flow

1. Round the input to 8 bits, with shaping.
2. Compute the envelope.
3. Form the selected products "signal × envelope^k" and round each to 8 bits, with shaping.
4. Multiply by the 8-bit coefficients and add everything in a wide sum.
5. Round the output to 8 bits, with shaping, and send it to the amplifier.

The coefficients do not change over time, so their rounding error cannot be shaped and remains.

**Parallel form.** Hardware often computes several samples per clock, and a loop over one sample is
then hard to close. A second design uses only older errors, which allows four samples
side by side on amplifier A and three on B.

<details>
<summary>Why the noise must return elsewhere</summary>

With E the rounding error, the output is Y = V + N(z)E: the signal V passes unchanged and only the error is filtered. The first
coefficient of N(z) is 1, because the current error can no longer be changed.

For zeros and poles inside or on the unit circle,

```math
\frac{1}{2\pi}\int_{-\pi}^{\pi}\log\lvert N(e^{j\omega})\rvert\,d\omega=0
```

| | Amplifier A | Amplifier B |
|---|---|---|
| Error in the adjacent 40 MHz | −9.9 dB | −6.4 dB |
| Largest increase | +2.9 dB | +2.5 dB |
| Total error power | +1.5 dB | +1.2 dB |

In a plot in dB, the area of the dip therefore equals the area of the rise. By Jensen's inequality the total error power cannot fall. B gains less mainly because 40 MHz
is a larger share of its sample rate (6 % against 4 %).

The more the signal is oversampled, the wider and thinner the rise can be spread.

</details>

<details>
<summary>Why the inner notches survive to the output</summary>

The output is a fixed linear sum of delayed products p_i, with coefficients c_i and delays q_i:

```math
u(n)=\sum_i c_i\,p_i(n-q_i)
```

Delaying, scaling and adding do not change the shape of a spectrum, so a notch in the *product* errors survives. The error of the rounded *input*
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

| Rounding | What it does | Why it is included |
|---|---|---|
| Floating point | No rounding | The best that can be reached |
| Plain, 6 to 12 bits | Takes the nearest level at every step | The simple method, and the "just add bits" alternative |
| Output only | Shapes the last rounding only | Known use of noise shaping; shows whether the inner steps matter |
| **Shaped everywhere** | Shapes input, products and output | The proposal |
| **Shaped, parallel form** | The same, using only older errors | For several samples per clock |

## Results

*"Plain" takes the nearest level. "Output only" shapes the last rounding. "Shaped" moves the error out of the adjacent
channel at every rounding step (the proposal).*

![Output spectrum at 8 bits](figures/spectrum.png)

**How to read it:** in the grey adjacent channels blue (the proposal) lies below orange (plain rounding). Farther out blue
is slightly higher.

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
- With a 12-bit output word the gain shrinks: 8 bits on A give −43.4 (plain) and −46.9 dB (shaped), with −41.9 and −40.5 dB far out.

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
<summary>Why PNN gains little</summary>

PNN's output is z(n) + e^(jθ(n))·f(…), and the inputs of f are built from z(n−d)·e^(−jθ(n)). The shaped error on z is therefore
multiplied by a rotation that changes with time. The table under [Method](#method) shows that this alone reduces the
benefit on A from −9.7 to −1.0 dB: the phase of an OFDM-like signal moves about as fast as its bandwidth, which quickly fills a narrow notch.

GainNet multiplies the signal by a gain that depends on the envelope. Most of z passes unchanged and the varying part of the gain is small, so much of the
notch should survive.

For PNN it would be more consistent to shape only the roundings *after* the phase is restored, at the output and the additions just before it. That fits
the small difference between "output only" (−40.6 dB) and "shaped" (−41.6 dB). These are calculations on the error alone; the errors inside a
trained PNN were not measured separately.

</details>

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

**How to read it:** further left is cheaper and lower is better. Blue is the proposal, orange plain rounding, purple the parallel
form. In the upper panel (adjacent channel) blue lies below orange. **In the lower panel (far) orange is better.**

| A, 30 terms | Mult. | Add | Extra words | Float | 12 bit | 10 bit | 8 bit | 8 bit shaped |
|---|---|---|---|---|---|---|---|---|
| Sparse GMP | 161 | 120 | – | −48.2 | −48.1 | −47.2 | −41.4 | – |
| + shaping | +0 | +266 (6 bit) | +152 (6 bit) | | | | | −46.2 |
| + shaping, parallel | +0 | +152 (6 bit) | +304 (6 bit) | | | | | −44.7 |

- **Work:** a product counts as b × b bit operations and an addition as its width. This indicates circuit size; no
  circuit was built. Shaping adds 13%, a ninth bit 23%, a tenth 49%.
- **Latency:** none is added to the signal, but the basic form must close its loop within one sample (983 MS/s on A), which
  is hard.
- **Parallel form:** four samples side by side on A and three on B, so the circuit may run that much slower. The gain on A
  shrinks from about 5 to about 3 dB. On B it hardly beats plain rounding at equal work.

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

The higher far emission is not a flaw of the implementation: the theorem of Gerzon and Craven says that error removed in
one band must return in another.

**Still unknown**

- Behaviour on a real amplifier or in a real circuit.
- Compliance with an emission mask, because the measurement bandwidths differ from those used here.
- Behaviour when the amplifier drifts, for example with temperature.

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
