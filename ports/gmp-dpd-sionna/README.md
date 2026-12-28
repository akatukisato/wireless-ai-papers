# Power amplifier models and digital predistortion for Sionna

English | [日本語](README.ja.md)

Digital predistortion (DPD) distorts a signal in advance so that the power amplifier's own distortion cancels it.
This folder adds to [Sionna](https://github.com/NVlabs/sionna) 2 (PyTorch) two amplifier models fitted to recordings
of real amplifiers, and an integer-only predistorter based on a sparse generalized memory polynomial (GMP: a sum of
coefficient × signal × envelope^k, keeping only the useful terms).

In a 198 MHz coded OFDM link, compared at equal amplifier output power, the 12-bit predistorter

- lowers adjacent-channel leakage (ACLR) by **13 dB** (−28.2 to −41.0 dB),
- lowers the SNR needed for 10 % block errors with 256-QAM by **5 dB**, to that of an ideal amplifier.

These are **simulations**. No radio hardware was used.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

A power amplifier distorts strong signals more than weak ones. This has two effects: power leaks into neighbouring
channels, and the received constellation points move, so data is misread. DPD fits the distortion beforehand and applies the
opposite one, so that both cancel at the amplifier output.

| Term | Meaning |
|---|---|
| Amplifier model | A formula fitted to the recorded input and output of a real amplifier, so that it distorts alike |
| ACLR | Power leaked into the adjacent channel, in dB. More negative is better |
| EVM | Error vector magnitude: how far received points lie from the sent ones, in dB. More negative is better |
| BLER | Block error rate: share of coded data blocks that cannot be decoded |
| 64-QAM, 256-QAM | Constellations carrying 6 and 8 bits per symbol. The denser one tolerates less distortion and noise |
| Sparse GMP | Only the few dozen most useful terms of a memory polynomial. Not a neural network |
| Design | Coefficients and scales fitted to one amplifier, in a file `gmp_design.h` |
| Sionna | NVIDIA's free link simulator for 5G and 6G research, from data bits to decoded bits |

## Why these blocks

| Existing way | Weakness | Here |
|---|---|---|
| Sionna alone | 2.2.1 has no RF power amplifier block (checked December 2026) | Two models from recordings |
| A public [DPD demo](https://srikanthpagadarai.github.io/nextgen-wireless-dl-demos/demos/dpd.html) on Sionna signals | Teaches DPD; no integer arithmetic | Same integers as the target |
| DPD tools such as OpenDPD | Report leakage and EVM, not block errors | Full link with block errors |

Coefficients are fitted beforehand; nothing adapts while running.

<details>
<summary>Which layer each tool looks at</summary>

| Tool | Amplifier | Result |
|---|---|---|
| Link simulation with an ideal amplifier | y = x | BLER |
| Textbook models (Rapp, Saleh) | Memoryless | BLER, EVM, ACLR |
| DPD tools such as OpenDPD | Fitted to recordings | ACLR, EVM, NMSE |
| **These blocks** | Fitted, with memory | BLER, EVM, ACLR, with the integers of the C version |

- **Why memory matters:** at 200 MHz the amplifier's response cannot follow the signal, so the same input level gives different outputs depending on
  the samples before it. A memoryless DPD cannot remove that part. In our [comparison](../../papers/fsnn-dpd-2026#results-leakage-and-constellation-error), MP, with short memory
  and no cross terms, reached −42.9 dB of leakage and the sparse GMP −48.2 dB.
- **Why EVM is not enough:** the same EVM causes different error rates depending on modulation, code rate and receiver. Block errors express the benefit of
  DPD in dB of signal power.

Phase noise, IQ imbalance, coupling between antennas and temperature drift are not modelled.

</details>

## Signal flow

![Link](figures/link.png)

1. **LDPC encoder**, the code family used in 5G, adds redundancy.
2. **QAM and OFDM** put the bits on 1650 subcarriers (8192-point, 120 kHz) and add two pilot symbols.
3. **A filter** removes the side lobes that OFDM has even without an amplifier, as in a real transmitter.
4. **DPD** distorts the signal the opposite way.
5. **The amplifier model** distorts it.
6. **Noise** is added.
7. **The receiver** demodulates OFDM, estimates the channel from the pilots (least squares), equalises (LMMSE), demaps and decodes.

Three blocks are provided:

| Block | Purpose |
|---|---|
| `Amplifier` | `"apa200"` (200 MHz at 983.04 MS/s) or `"dpa160"` (160 MHz at 640 MS/s), 40 terms each |
| `IntegerPredistorter` | Runs a `gmp_design.h` with the same integers as the [C version](../gmp-dpd-c); no gradient |
| `Polynomial` | Floating-point sparse GMP; least-squares `fit`, or trainable with the rest of a link |

<details>
<summary>Link settings and amplifier model</summary>

| Item | Value |
|---|---|
| OFDM | 8192-point FFT, 120 kHz spacing, 1650 subcarriers (198 MHz), 983.04 MS/s |
| Slot | 14 symbols, cyclic prefix 576, pilots on symbols 2 and 11 (counted from 0) |
| Code | 5G NR LDPC, rate 0.8, 20 iterations, 24 blocks per slot |
| Channel | White Gaussian noise only, no fading |
| Filter | Cosine roll-off from 99.2 to 102 MHz |

```math
y(n)=\sum_{(k,q,m)}c_{kqm}\,x(n-q)\,\lvert x(n-m)\rvert^k,\qquad \lvert x\rvert\le 1
```

The 40 terms are chosen by orthogonal matching pursuit. Output is divided by the DPD's target gain, so perfect DPD gives unit gain. Delays are in
samples, which is why the sample rate must match the recording. A wider or stronger signal extrapolates the polynomial. `Amplifier` and
`Polynomial` pass gradients; `IntegerPredistorter` does not.

</details>

## Results

Amplifier `apa200`, five cases:

| Case | What it does | Why it is included |
|---|---|---|
| Ideal amplifier | Passes the signal unchanged | The bound |
| No DPD | Signal goes straight into the amplifier model | Shows the size of the distortion |
| No DPD, same output power | Input lowered until the output is as strong as with DPD | The fair comparison, because lower drive alone reduces distortion |
| 12-bit integer DPD | The existing design of the [C version](../gmp-dpd-c), unchanged | The form that would go on a chip |
| Refitted DPD | The same 30 terms, coefficients refitted to this very model in floating point | Shows whether the existing design suits this model |

### Leakage and EVM

![Spectrum](figures/spectrum.png)

**How to read it:** the plateau in the middle is the wanted signal and the grey areas are the neighbouring channels. Lower
is better there.

| | ACLR | EVM | Output power |
|---|---|---|---|
| Ideal amplifier | −103.4 dB | −42.9 dB | −10.0 dB |
| No DPD | −26.5 dB | −21.8 dB | −8.7 dB |
| No DPD, same output power | −28.2 dB | −23.4 dB | −10.0 dB |
| **12-bit integer DPD** | **−41.0 dB** | **−40.2 dB** | −10.0 dB |
| Refitted DPD | −43.4 dB | −39.8 dB | −10.0 dB |

The EVM of the ideal amplifier comes from the side-lobe filter at the band edge.

<details>
<summary>How leakage and EVM are measured</summary>

ACLR: 8192-sample blocks, Blackman window, the worse of ±(102 to 142) MHz over the mean power per 40 MHz within ±100 MHz. This is not the 5G conformance measurement. EVM: demodulated points after channel estimation and equalisation, without noise, against the sent points.
Constant gain and slow frequency response are thus removed, leaving mainly nonlinear distortion.

```math
\mathrm{EVM}=10\log_{10}\frac{\mathbb E\lvert\hat s-s\rvert^2}{\mathbb E\lvert s\rvert^2}
```

The refitted DPD leaks less but has a slightly worse EVM. Least squares minimises the total error, and the two designs were fitted to different models, so they
split it differently over frequency. A difference of 0.4 dB in EVM is finer than the amplifier model's own accuracy (−37.8 dB) allows us to interpret.

For pure third-order distortion, 1.3 dB less output would improve both ratios by about 2.6 dB; we see 1.6 to 1.7 dB, so higher orders and memory matter. Taking the filter's −42.9 dB out of −40.2 dB leaves about −43.5 dB for the integer DPD and amplifier.

At 10 % block errors, 288 blocks give a standard error of 1.8 points. The curves are steep, so linear interpolation over 1 dB steps matters more and may shift a threshold by a few tenths of a dB.

</details>

### Block errors

![Block errors](figures/errors.png)

**How to read it:** further left is better, because the data is readable at a lower SNR. The dotted grey line (ideal
amplifier) and the blue one (DPD) nearly coincide.

SNR for 10 % block errors (code rate 0.8):

| | 64-QAM | 256-QAM |
|---|---|---|
| Ideal amplifier | 18.6 dB | 23.9 dB |
| No DPD | 20.5 dB | more than half lost even at 32 dB |
| No DPD, same output power | 19.8 dB | 29.0 dB |
| **12-bit integer DPD** | **18.5 dB** | **23.9 dB** |
| Refitted DPD | 18.6 dB | 23.9 dB |

- **256-QAM gains about 5 dB.** Without DPD and at full drive, no signal strength is enough, because the distortion grows with
  the signal.
- **64-QAM gains only about 1 dB.** Its points are further apart. There DPD mainly serves the neighbouring channels.
- **Differences of 0.1 dB mean nothing.** Each point has 288 blocks in steps of 1 dB with linear interpolation. That the integer
  DPD appears 0.1 dB better than the ideal amplifier is such scatter.

<details>
<summary>Predicting the SNR from EVM, and the error floor</summary>

Treat distortion D as Gaussian noise independent of the signal (Bussgang decomposition):

```math
\frac{\kappa}{\mathrm{SNR}}+D=\frac{\kappa}{\mathrm{SNR}_{\mathrm{ideal}}},\qquad D=10^{\mathrm{EVM}/10},\qquad \kappa=1+\tfrac12
```

κ holds the noise of the symbol and of the average of two pilots.

| 256-QAM | EVM | Predicted | Simulated |
|---|---|---|---|
| No DPD, same output power | −23.4 dB | 29.7 dB | 29.0 dB |
| 12-bit integer DPD | −40.2 dB | 24.0 dB | 23.9 dB |
| No DPD | −21.8 dB | unreachable | unreachable |

Even at infinite SNR the target is missed when D exceeds κ/SNR_ideal, that is above

```math
\mathrm{EVM}_{\max}=10\log_{10}1.5-23.9\approx-22.1\ \mathrm{dB}
```

The last row is just above this, so it is an error floor and not a lack of measurements. Real distortion is not Gaussian and
grows with the level; we have not checked why the first row is 0.7 dB pessimistic.

EVM describes the distortion inside the band and decides block errors; ACLR describes the part outside and decides how much neighbours are disturbed. With 64-QAM, D is already well below the
noise, so the value of DPD lies mostly in ACLR.

</details>

## Implementation cost

`IntegerPredistorter` does the same arithmetic as the [C version](../gmp-dpd-c#implementation-cost). For the 200 MHz amplifier,
30 terms, 12 bits:

| Quantity | Value |
|---|---|
| Operations per sample | 161 multiplications, 120 additions |
| Memory in dedicated hardware | 2280 bits |
| Look-ahead | None |
| ACLR lost against floating point | 0.1 dB at 12 bits, 1.2 dB at 10, 6.9 dB at 8 (measured for the C version on another amplifier model) |

Inside Sionna on a 4-core CPU the predistorter runs at 1.6 MS/s and the amplifier at 2.3 MS/s. The block imitates a chip's
arithmetic exactly and is therefore slower than the C program (more than 10 MS/s). It was not measured on a GPU.

## Is it valid?

We judge that the **blocks work correctly and the results are consistent**:

1. At 6, 8 and 12 bits the predistorter equals our integer reference in every sample, for batches and overdriven input.
   That reference was already shown to equal the C program.
2. The design was fitted on a different (neural) model of the same recorded amplifier, not on the model used here.
3. Treating the measured distortion as extra noise predicts the required SNR within 0.2 dB for 64-QAM and 0.7 dB for
   256-QAM.

The models differ from the recordings by −37.8 dB (`apa200`) and −39.0 dB (`dpa160`), so **figures below about −38 dB may
change with the real amplifier**, including the difference between the two predistorters. On the neural model with the
recorded signal, the same design reached −48.1 dB ACLR; signal and model differ. There is no paper to compare with.
**Unknown:** performance with real hardware, GPU speed, other Sionna versions.

## Where it could be used (expectation, untested)

| Situation | Fit | Reason |
|---|---|---|
| 5G and 6G receiver research | Likely good | Realistic distortion instead of an ideal amplifier |
| Choosing how hard to drive a small base station's amplifier | Likely good | Shows leakage and block errors together. Needs a recording of that amplifier |
| Choosing word lengths before building a chip | Likely good | Shows how rounding affects block errors |
| Sample rates or bandwidths other than the recordings' | Poor | The models are valid only under the recorded conditions |
| Amplifiers that drift, e.g. with temperature | Poor | No adaptation |

## Usage

Python 3.11 or newer, from the repository root:

```sh
pip install -e ".[dpd,sionna,dev]"
```

```python
from dpdtk.sionna_blocks import AMPLIFIERS, Amplifier, IntegerPredistorter

amplifier = Amplifier("apa200")
dpd = IntegerPredistorter("ports/gmp-dpd-c/designs/apa200_12bit")
level = AMPLIFIERS["apa200"]["recording_rms"]   # 0.315

y = amplifier(dpd(x * level))   # x: unit average power, time on the last axis
```

Keep the recording's sample rate (983.04 MS/s for `apa200`, 640 MS/s for `dpa160`), and do not exceed its bandwidth or RMS level.

To redo the results:

```sh
cd ports/gmp-dpd-sionna
python run_experiments.py      # about 13 minutes on 4 CPU cores
python make_figures.py
python -m pytest tests
python make_amplifiers.py      # only to refit the amplifiers, about a minute
```

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | 説明書 |
| `run_experiments.py`, `results.json` | Link simulation and results | もれと読みまちがいを測る |
| `make_amplifiers.py` | Fits the amplifier models | まねアンプを作る |
| `make_figures.py`, `figures/`, `figures/ja/` | Figures | 図 |
| `tests/test_sionna_blocks.py` | Tests | 答え合わせ |
| [`src/dpdtk/sionna_blocks.py`](../../src/dpdtk/sionna_blocks.py) | The blocks | Sionnaの部品 |
| [`src/dpdtk/amplifiers.json`](../../src/dpdtk/amplifiers.json) | Amplifier coefficients | まねアンプの係数 |

## Licence and patents

The methods are known; this only packages them. Our code, Sionna and [OpenDPD](https://github.com/lab-emi/OpenDPD) (the
source of the recordings) are Apache-2.0. Patents were not fully searched; two older ones close to GMP,
[US 7269231](https://uspto.report/patent/grant/7269231) and [US 7847631](https://patents.google.com/patent/US7847631), are
listed as expired by Google. Get advice before using this in a product.

## Status

A personal project, not
affiliated with any employer, NVIDIA or the Sionna project.
