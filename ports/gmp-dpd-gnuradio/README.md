# GNU Radio block for digital predistortion (integer-only sparse GMP)

English | [日本語](README.ja.md)

Digital predistortion (DPD) distorts a signal in advance so that the power amplifier's own distortion
cancels it, which reduces leakage into neighbouring channels. This block runs a sparse generalized memory
polynomial (GMP: a sum of coefficient × signal × envelope^k, keeping only the useful terms) in 6 to 12-bit
integer arithmetic inside GNU Radio.

- In the demo flowgraph it lowers adjacent-channel leakage by **14 dB** at equal output power (−48.9 to −62.8 dB).
- Its samples are **identical** to those of our plain [C program](../gmp-dpd-c).
- It handles **18 to 47 million samples per second** with plain rounding, depending on design and buffer size.
- It runs on **Linux and Windows**; both give the same samples and the same leakage.

These are **simulations** with GNU Radio's own distortion block as the amplifier. No radio hardware was used.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

A power amplifier distorts strong signals more than weak ones. The distortion widens the spectrum and leaks power into
neighbouring channels. DPD fits this behaviour beforehand and feeds the amplifier a signal distorted the opposite way, so
that both cancel at the output.

| Term | Meaning |
|---|---|
| Leakage | Power in the neighbouring channel relative to the wanted one, in dB. More negative is better |
| GMP | Generalized memory polynomial: a sum of coefficient × signal × envelope^k over present and past samples |
| Sparse GMP | Only the few dozen most useful terms of a GMP. Not a neural network. The method with the fewest operations in our [comparison](../../papers/fsnn-dpd-2026) at the accuracies tested |
| Design | Coefficients, delays and scales fitted to one amplifier, in a file `gmp_design.h`. Another amplifier needs another design |
| GNU Radio | Free software that builds radios by wiring blocks into a flowgraph |

## Why another block

| Existing way | Weakness | Here |
|---|---|---|
| [gr-dpd](https://github.com/gnuradio/gr-dpd) | No commits since October 2021 (checked December 2026); we did not test it on 3.10 | Runs on GNU Radio 3.10.9 (Linux) and 3.10.12 (Windows) |
| Wiring C code in yourself | Needs glue code | Choose a design file |
| Floating-point DPD | Says nothing about a chip's result | Same integers as the target |

gr-dpd adapts its coefficients while running. **This block does not**; coefficients are fitted beforehand.

<details>
<summary>Adaptive or fixed coefficients</summary>

| | Adaptive (e.g. gr-dpd) | Fixed (this block) |
|---|---|---|
| Needs | A receiver on the amplifier output, time and level alignment | A recording made beforehand |
| Computes | Predistorter and coefficient update | Predistorter only |
| When temperature or frequency changes | Follows | Error remains |
| Failure | The update can diverge and raise leakage suddenly | Same input always gives the same output |

With φ the vector of products, z the measured output divided by the gain and u the signal sent to the amplifier, a common update is

```math
e(n)=u(n)-\mathbf c^{\mathsf T}\boldsymbol\varphi_z(n),\qquad \mathbf c\leftarrow\mathbf c+\mathbf K(n)\,e(n)
```

The update costs on the order of K₀ operations for LMS and K₀² for RLS with K₀ coefficients, about a thousand complex multiplications for 30 terms.
Updates can be slow, so many systems instead collect a short recording and solve least squares again. With this block, slow changes can be handled by recording again and loading a new design; there is no live swap.

</details>

## Signal flow

1. A complex float sample arrives from GNU Radio, full scale 1.0.
2. It becomes a 16-bit integer and is rounded to the word length of the design, 6 to 12 bits.
3. The envelope and its powers are computed and multiplied with the signal.
4. The products are multiplied by the coefficients and summed.
5. The sum is rounded, limited in level, and returned as complex float.

One sample out per sample in, no delay, tags stay in place. The chosen `gmp_design.h` is compiled when the
flowgraph starts. `Active` can be switched while running; when off, the signal passes unchanged.

<details>
<summary>Streaming and number formats</summary>

Input is complex64, scaled so that 1.0 = 2^15, rounded and saturated to 16 bits. Output is the b-bit integer divided by 2^(b−1). The block is a
`sync_block` that keeps old samples and products in the C state, not through `set_history`, so results do not depend on how
the scheduler cuts the stream. With N samples per call, a fixed cost T₀ and a cost per sample T₁,

```math
\mathrm{throughput}=\frac{N}{T_0+N\,T_1}
```

Larger buffers therefore help little when T₁ is large, as with shaping. At 1 MS/s, 32768 buffered samples are 33 ms.

</details>

## Results

### Leakage

![Demo flowgraph](figures/wiring.png)

The amplifier is GNU Radio's "Distortion 3" with beta = −0.25: out = in − 0.25 in |in|². Strong samples are weakened most.

![Spectrum](figures/spectrum.png)

**How to read it:** the hill in the middle is the wanted signal and the grey areas are the neighbouring channels. Lower is
better there.

| | Leakage into the next channel |
|---|---|
| DPD off | −44.1 dB |
| DPD off, input lowered to the same output power | −48.9 dB |
| **DPD on** | **−62.8 dB** |

- **Rows 2 and 3 are the fair comparison.** DPD lowers the output by 2.2 dB, and that alone reduces distortion.
- **Far out (beyond ±300 kHz)** the spectrum is higher with DPD than without, because 12-bit rounding noise spreads over all
  frequencies.
- **Expect less with a real amplifier.** This one has no memory; real ones do.

With a model of a recorded 200 MHz amplifier the same arithmetic reaches
−48.1 dB (see the [C version](../gmp-dpd-c)).

<details>
<summary>The demo amplifier and its inverse</summary>

```math
r=v-0.25\,v^3,\qquad \frac{dr}{dv}=1-0.75\,v^2
```

r rises up to v = 2/√3 ≈ 1.155, so the inverse is unique in the range used. The DPD aims at output = 0.75 × input, which makes full scale map to
full scale. Weak signals therefore lose 2.5 dB; the average loss is 2.2 dB because strong samples were already compressed. The
inverse is fitted with seven memoryless terms, k = 0, 2, …, 12, to within 0.2 % of full scale. The coefficient is real, so this amplifier turns no phase
(no AM-PM); a real one does and also has memory.

</details>

### Speed

| Design | Default buffers | Min Output Buffer 32768 |
|---|---|---|
| 200 MHz amplifier, 30 terms, 12 bits | 18 MS/s | 29 MS/s |
| 160 MHz amplifier, 12 terms, 10 bits | 21 MS/s | 47 MS/s |
| 200 MHz amplifier, 30 terms, 8 bits, noise-shaped rounding | 2.0 MS/s | 2.1 MS/s |

Measured on an Intel Xeon at 2.3 GHz with clang on Linux. A GitHub Windows machine with gcc 16 gave 19 / 28 / 1.6 MS/s
with default and 25 / 42 / 1.7 MS/s with large buffers. Hosted machines vary: on another one, some designs were 20 to 35 % slower. Set the buffer on this block and the one before it; it adds
latency. Noise-shaped rounding moves the rounding error away from the next channel, but its feedback is slow in
software. Its code is not published, so that row cannot be reproduced from this repository alone.

<details>
<summary>How leakage is measured, and what the numbers mean</summary>

The signal is Gaussian noise filtered to the band, whose level distribution resembles OFDM. One million samples, blocks of 1000, Blackman window, 1 kHz per bin. Wanted band ±100 kHz; neighbours 200 kHz wide, centred at ±240 kHz; the worse one counts.

Third-order distortion falls 3 dB per dB of input, so its ratio to the signal improves by 2 dB per dB. Lowering the output by 2.2 dB should give about 4.5 dB; we measure 4.8 dB.
The −62.8 dB with DPD contains the fit error of the inverse and 12-bit rounding, not separated here.

The 200 MHz design takes 54 ns per sample with default and 34 ns with large buffers, against about 20 ns for the C program alone. The rest is number conversion and GNU Radio's own handling.

</details>

## Implementation cost

The arithmetic is that of the [C version](../gmp-dpd-c#implementation-cost). For the 200 MHz amplifier, 30 terms, 12 bits:

| Quantity | Value |
|---|---|
| Operations per sample | 161 multiplications, 120 additions |
| Memory in dedicated hardware | 2280 bits |
| Look-ahead | None (GNU Radio's buffers add waiting time) |
| Leakage lost against floating point | 0.1 dB at 12 bits, 1.2 dB at 10, 6.9 dB at 8 |

## Is it valid?

We judge that the **block works correctly**, for three reasons:

1. For four designs its output equals the C program's in every sample, also for signals cut into pieces and for
   overdriven input.
2. The same holds inside a running GNU Radio (3.10.9 on Linux, 3.10.12 on Windows, where the demo leakage is again
   −62.8 dB).
3. The demo amplifier's formula is known, so its inverse can be checked: the fit is within 0.2 % of full scale.

This is not a paper reproduction, so there are no published numbers to compare with.
**Unknown:** performance with real radios, macOS, other GNU Radio versions. Windows was tested on GitHub's hosted machines, not
on a home PC.

## Where it could be used (expectation, untested)

| Situation | Fit | Reason |
|---|---|---|
| Teaching radio or distortion | Likely good | One switch shows the leakage fall |
| SDR with a small amplifier | Likely good | Fast enough for signals a few MHz wide. Needs a recording of the amplifier and a design first |
| Trying a chip's arithmetic before building it | Likely good | The same integers run inside a flowgraph |
| Amplifiers whose behaviour drifts, e.g. with temperature | Poor | No adaptation |
| Signals wider than 100 MHz | Poor | Too slow |

Follow your local radio regulations when transmitting.

## Usage

**Windows.** Install [Radioconda](https://github.com/radioconda/radioconda-installer/releases) (`…Windows-x86_64.exe`), download
this repository, open "radioconda Prompt" from the Start menu and run:

```bat
mamba install gcc
cd /d C:\path\to\ports\gmp-dpd-gnuradio
set PYTHONPATH=%CD%\..\..\src
set GRC_BLOCKS_PATH=%CD%\grc
gnuradio-companion examples\dpd_demo.grc
```

`mamba install gcc` is needed once. The two `set` lines are forgotten when the window closes, so repeat them next time.
Checked with Radioconda 2025.03.14 on a GitHub machine in December 2026: the demo opens and all tests pass. On Windows the block always uses this gcc (MinGW-w64), never cl or clang.

**Linux.** Tested on Ubuntu 24.04.

```sh
sudo apt install gnuradio clang         # gcc also works, a little slower
cd ports/gmp-dpd-gnuradio
export PYTHONPATH=$PWD/../../src
export GRC_BLOCKS_PATH=$PWD/grc
gnuradio-companion examples/dpd_demo.grc
```

**Then** press run, toggle "DPD" and watch the shoulders of the spectrum.

**In your own flowgraph:**

1. Place "DPD (integer sparse GMP)" from the category "dpdtk".
2. Choose a `gmp_design.h` under `Design folder`.
3. Keep the input level within 1.0.

The ready-made designs fit only the two recorded amplifiers and the demo. For yours, record input and output and
follow [`examples/make_demo_design.py`](examples/make_demo_design.py). **A design is compiled as code: use only files you
trust.**

To redo the results:

```sh
python3 run_experiments.py      # with GNU Radio's Python, about a minute
python make_figures.py          # needs matplotlib
python3 -m pytest tests
```

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | 説明書 |
| `grc/dpdtk_predistorter.block.yml` | Block description for GNU Radio Companion | 部品の名前と設定 |
| `examples/dpd_demo.grc` | Demo flowgraph | ためしの配線図 |
| `examples/make_demo_design.py`, `examples/demo_12bit/` | Fits the demo design; the design | まねアンプ用の設計 |
| `run_experiments.py`, `results.json` | Measurements and results | もれと速さを測る |
| `results_windows.json` | Leakage and speed on Windows | Windowsで測った結果 |
| `make_figures.py`, `figures/`, `figures/ja/` | Figures | 図 |
| `tests/test_gnuradio_block.py` | Tests | 答え合わせ |
| [`.github/workflows/windows.yml`](../../.github/workflows/windows.yml) | Runs the tests on Windows when the block changes | Windowsでの答え合わせ |
| [`src/dpdtk/gnuradio_block.py`](../../src/dpdtk/gnuradio_block.py) | The block | GNU Radioの部品 |
| [`src/dpdtk/stream.py`](../../src/dpdtk/stream.py) | Streaming interface, usable without GNU Radio | 信号を細切れで計算する道具 |
| [`src/dpdtk/c/shared.c`](../../src/dpdtk/c/shared.c) | Float interface of the C program | C言語の入口 |

## Licence and patents

The method is known; this only packages it. Our code is Apache-2.0. GNU Radio is GPL-3.0-or-later, so distributing both
together must follow the GPL. No gr-dpd code is used. Patents were not fully searched; two older ones close to GMP,
[US 7269231](https://uspto.report/patent/grant/7269231) and [US 7847631](https://patents.google.com/patent/US7847631), are
listed as expired by Google. Get advice before using this in a product.

## Status

A personal project, not
affiliated with any employer.
