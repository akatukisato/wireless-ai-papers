# Integer-only DPD in C: a bit-exact sparse GMP predistorter

English | [日本語](README.ja.md)

A digital predistorter in portable C99 that uses integers only: no floating point, no `malloc`,
6 to 12 bits. It runs the sparse generalized memory polynomial (GMP), the lightest method in our
[DPD comparison](../../papers/fsnn-dpd-2026), and is bit-exact with a Python reference.

- **12 bits lose at most 0.3 dB of ACLR** against floating point, 10 bits about 1 dB.
- **The C output equals the reference bit for bit** on the test recordings and on inputs that hit every limit.
- **Small:** 0.7–1.4 kB of code and tables and 0.7–2.6 kB of state on a Cortex-M4 (compiled, not run).
- **Speed:** about 50 (30 terms) to 100 (12 terms) million samples per second on one PC core with clang,
  about half with gcc. Amplifier A was recorded at 983 MS/s, so wideband signals still need an FPGA or ASIC.

Scores are **simulations** with amplifier models of real recordings.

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

"Shaped" rounding feeds each rounding error back into the next samples. This moves
the error out of the adjacent channels and raises it elsewhere. **Its code is not published**; the "shaped" rows below are for
comparison and cannot be reproduced from this repository alone.

## Why

| Before | Weakness | Here |
|---|---|---|
| Python with floating point | Does not fit embedded targets | C99 with shifts, additions and multiplications |
| Rounding emulated in floating point | May differ from real integer hardware | Integers from input to output |
| OpenDPD's C export | Covers its GRU only | Covers sparse GMP |

## Signal flow

![Signal flow](figures/flow.png)

1. Round the 16-bit input to `DPD_BITS` bits.
2. Envelope by integer square root, then its powers.
3. Each distinct product signal × envelope^k, rounded once, stored, and only read back for older samples.
4. Coefficient × product, summed exactly.
5. One final rounding and a circular limiter at the peak of the recording.

All scales are powers of two; the only division is in the limiter. The exporter computes the worst-case
sum and picks 32- or 64-bit accumulators. `DPD_BLOCK` sets how many samples are processed together
(64 for vector units, 1 for least memory and no waiting) and never changes the output.
For the "shaped" rows, see the [proposal](../../proposals/dpd-noise-shaping).

<details>
<summary>Number formats, overflow and portability</summary>

With F = bits − 1 and [·]_s meaning division by 2^s, rounded to nearest with halves away from zero (final limiter omitted):

```math
\begin{aligned}
x&=\mathrm{sat}_b\,[x_{16}]_{16-b},\qquad a=\min\bigl(\mathrm{round}\sqrt{x_I^2+x_Q^2},\,2^{F}\bigr),\qquad a_k=[a_{k-1}\,a]_F\\
p_i(n)&=\mathrm{sat}_b\,\bigl[2^{g_i}\,x(n-d_i)\,a_{k_i}(n-e_i)\bigr]_F\\
u(n)&=\mathrm{sat}_b\,\Bigl[\sum_j w_j\,p_{i(j)}(n-q_j)\Bigr]_S
\end{aligned}
```

- The gain 2^(g_i) of each product comes from its peak on the training signal; S is the largest shift for which all coefficients fit.
- The sum is bounded by 2^F·Σ(|w_I| + |w_Q|). For amplifier A at 12 bits with 30 terms this needs 27 bits, a product 24, so `int32_t` is enough.
- Terms with equal k and equal delay difference share one product: 30 terms need 17 products.
- The square root is found bit by bit without branches, then rounded using the remainder.
- Right-shifting negative numbers is implementation-defined in C99, so the sign is removed before each shift.

</details>

## Results

![Leakage against bits](figures/leakage.png)

The two panels have different vertical scales. Lower is better throughout.

| Amplifier | Terms | Arithmetic | ACLR (dB) | In-band error (dB) | Far leakage (dB) | C program |
|---|---|---|---|---|---|---|
| A | 12 | floating point | −42.7 | −41.6 | −41.3 | – |
| A | 12 | 12-bit integer | −42.7 | −41.5 | −41.4 | identical |
| A | 12 | 10-bit integer | −42.4 | −41.1 | −41.1 | identical |
| A | 12 | 8-bit integer | −39.7 | −36.5 | −37.6 | identical |
| A | 12 | 8-bit integer, shaped | −42.0 | −36.8 | −37.2 | identical |
| A | 30 | floating point | −48.2 | −46.7 | −45.8 | – |
| A | 30 | 12-bit integer | −48.1 | −46.5 | −45.8 | identical |
| A | 30 | 10-bit integer | −47.0 | −43.8 | −44.9 | identical |
| A | 30 | 8-bit integer | −41.3 | −37.5 | −40.1 | identical |
| A | 30 | 8-bit integer, shaped | −46.0 | −38.0 | −37.7 | identical |
| B | 12 | floating point | −36.1 | −39.3 | −37.7 | – |
| B | 12 | 12-bit integer | −36.1 | −39.2 | −37.6 | identical |
| B | 12 | 10-bit integer | −36.0 | −38.8 | −37.5 | identical |
| B | 12 | 8-bit integer | −35.1 | −36.4 | −36.2 | identical |
| B | 12 | 8-bit integer, shaped | −35.7 | −35.8 | −35.4 | identical |
| B | 30 | floating point | −35.4 | −39.4 | −37.2 | – |
| B | 30 | 12-bit integer | −35.1 | −38.5 | −37.0 | identical |
| B | 30 | 10-bit integer | −35.0 | −37.7 | −36.7 | identical |
| B | 30 | 8-bit integer | −34.0 | −31.0 | −34.9 | identical |
| B | 30 | 8-bit integer, shaped | −34.6 | −30.8 | −33.9 | identical |

At 10 bits the in-band error grows by up to 3 dB. At 8 bits the 30-term design loses 7 dB on amplifier A; shaping recovers 5 dB of it but raises the far
leakage. On amplifier B 12 terms beat 30.

<details>
<summary>Predicting loss from word length</summary>

With L₀ the floating-point leakage and R₈ the 8-bit rounding error,

```math
L_b=10\log_{10}\Bigl(10^{L_0/10}+10^{(R_8-6.02(b-8))/10}\Bigr)
```

For A with 30 terms (L₀ = −48.2, R₈ = −42.8 dB) this gives −41.7, −47.3 and −48.1 dB at 8, 10 and 12 bits, against −41.3, −47.0 and −48.1 dB measured. A loss of 0.4 dB needs about 11 bits.

Leakage and in-band error have different causes. Error at the DPD output, 8 bits, 30 terms, relative to the mean carrier (floating-point emulation):

| | In-band, coefficients only | In-band, all | Adjacent, coefficients only | Adjacent, all |
|---|---|---|---|---|
| A | −38.5 dB | −37.2 dB | −53.1 dB | −41.9 dB |
| B | −36.1 dB | −34.3 dB | −55.2 dB | −41.1 dB |

Coefficient errors do not change with time and mostly stay inside the signal's band; signal and product rounding spreads like noise. More coefficient bits should therefore help in-band error and more signal bits leakage. This version uses one width for both, so we have not tested that.

</details>

## Implementation cost

| Amplifier | Terms | Bits | Mult. / add | Smallest memory | ns per sample: clang | gcc | clang, one at a time | Cortex-M4 bytes: program / state |
|---|---|---|---|---|---|---|---|---|
| A | 12 | 12 | 67 / 48 | 1116 bits | 10 | 22 | 46 | 726 / 672 |
| A | 12 | 10 | 67 / 48 | 930 bits | 10 | 21 | 65 | 726 / 672 |
| A | 12 | 8 | 67 / 48 | 744 bits | 9 | 21 | 55 | 706 / 672 |
| A | 12 | 8, shaped | 67 / 48 + shaping adds | 1224 bits | 187 | 184 | 250 | 1206 / 928 |
| A | 30 | 12 | 161 / 120 | 2280 bits | 20 | 50 | 103 | 880 / 1720 |
| A | 30 | 10 | 161 / 120 | 1900 bits | 20 | 50 | 120 | 880 / 1720 |
| A | 30 | 8 | 161 / 120 | 1520 bits | 19 | 49 | 97 | 864 / 1720 |
| A | 30 | 8, shaped | 161 / 120 + shaping adds | 2660 bits | 453 | 433 | 524 | 1356 / 2328 |
| B | 12 | 12 | 65 / 48 | 768 bits | 10 | 21 | 48 | 736 / 760 |
| B | 12 | 10 | 65 / 48 | 640 bits | 10 | 21 | 63 | 736 / 760 |
| B | 12 | 8 | 65 / 48 | 512 bits | 9 | 21 | 52 | 720 / 760 |
| B | 12 | 8, shaped | 65 / 48 + shaping adds | 932 bits | 162 | 159 | 205 | 1208 / 984 |
| B | 30 | 12 | 165 / 120 | 1752 bits | 21 | 51 | 114 | 886 / 1880 |
| B | 30 | 10 | 165 / 120 | 1460 bits | 21 | 51 | 111 | 890 / 1880 |
| B | 30 | 8 | 165 / 120 | 1168 bits | 20 | 51 | 107 | 870 / 1880 |
| B | 30 | 8, shaped | 165 / 120 + shaping adds | 2428 bits | 481 | 449 | 578 | 1358 / 2552 |

Operations follow OpenDPD's counting. "Smallest memory" is coefficients plus delay lines in dedicated
hardware. Times: one core of Intel(R) Xeon(R) Processor @ 2.30GHz, `-O3 -march=native`. Cortex-M4: `-Os`, `DPD_BLOCK=1`.
No look-ahead; with blocks of 64 the latency is the block.

**Shaping is slow in software**: its feedback cannot be vectorized and costs 8 to 24 times the time. Since 8 and
10 bits run equally fast on a CPU, plain rounding at 10 bits or more is the better choice there. Shaping
is meant for dedicated hardware.

<details>
<summary>Memory breakdown and the feedback bottleneck</summary>

The 2280 bits for A (30 terms, 12 bits) are 30 × 2 × 12 = 720 bits of coefficients and 130 delayed 12-bit words. The C state is larger
(1720 bytes with `DPD_BLOCK=1`) because every product has the same 19-sample history in 16-bit words, which keeps addressing simple.

Plain rounding is feed-forward, so samples can be processed in parallel and hardware can be pipelined freely. Shaping needs the error of one sample
before rounding the next, which prevents that along time. The rounding points are independent of each other, so vectorizing across products
is possible; we have not tried it.

At 983 MS/s one sample lasts 1.02 ns. At 20 ns per sample that is about 20 such cores, ignoring the cost of parallel work.

</details>

## Is it valid?

This is a port, not a paper reproduction, so the reference is an emulation in floating point (8 bits, amplifier A,
30 terms): −41.4 dB emulated and −41.3 dB with integers for plain rounding, −46.2 and −46.0 dB with shaping. **We judge it
valid**: two independent formulations agree within 0.2 dB, C and Python agree in every bit, and the
address and undefined-behaviour sanitizers find nothing. Behaviour with a real amplifier or on a real
microcontroller is **unknown**.

## Where it could be used (expectation, untested)

SDR experiments up to tens of MS/s on one core; a golden model for checking an FPGA design; very narrowband
signals on a microcontroller. Not a 200 MHz base station on a CPU.

## Files

| File | What it does | 日本語 |
|---|---|---|
| `run_experiments.py` | Scores, bit comparison, timing, code size | 成績、答え合わせ、速さ、大きさを調べる |
| `make_figures.py` | Figures | 図を描く |
| `results.json` | Results | 調べた結果 |
| `designs/*/gmp_design.h` | Two ready-made designs | すぐ使える設計 |
| `figures/`, `figures/ja/` | Figures in English and Japanese | 図 |
| `tests/test_gmp_dpd_c.py` | Tests | 答え合わせ |
| [`src/dpdtk/integer.py`](../../src/dpdtk/integer.py) | Integer reference and C export | 整数版のお手本と、Cへの書き出し |
| [`src/dpdtk/c/`](../../src/dpdtk/c) | `gmp_dpd.h`, `gmp_dpd.c` and the example `main.c` | C言語のDPDと、ためしのプログラム |

## Usage

C only, from the repository root:

```sh
cc -std=c99 -O3 -march=native -I ports/gmp-dpd-c/designs/apa200_12bit \
   -o dpd src/dpdtk/c/gmp_dpd.c src/dpdtk/c/main.c
./dpd in.i16 out.i16      # interleaved 16-bit I/Q
```

```c
static dpd_state state;
dpd_reset(&state);              /* once */
dpd_run(&state, in, out, n);    /* for every n samples */
```

Input 32768 and output 2^(DPD_BITS-1) stand for 1.0. **The ready-made designs fit the two recorded amplifiers
only**; fit your own coefficients for yours and export them:

```python
from dpdtk.integer import IntegerGMP
IntegerGMP(model, bits=12).export("my_dpd")   # model: a fitted SparseGMP
```

To redo the results: `pip install -e ".[dev,dpd]"`, then `python run_experiments.py` (about 2 minutes, needs gcc or
clang), `python make_figures.py` and `pytest` in this folder.

## Related work, licence, patents

- [OpenDPD](https://github.com/lab-emi/OpenDPD) exports its GRU to C.
  [digital-predistortion-rtl](https://github.com/nicholaskip-sudo/digital-predistortion-rtl) describes a fixed-point memory
  polynomial in SystemVerilog (description read only, not compared). Nothing here is claimed as new.
- Apache-2.0. The designs derive from recordings distributed with OpenDPD (Apache-2.0).
- Phase normalization (US 12621068 B2) is not used. Two older related patents,
  [US 7269231](https://uspto.report/patent/grant/7269231) (filed 2002) and
  [US 7847631](https://patents.google.com/patent/US7847631), are listed as expired by Google. Others may exist; get advice
  before using this in a product. The licence grants no rights to third-party patents.

<details>
<summary>Other ways to build a DPD</summary>

| Structure | Strength | Weakness |
|---|---|---|
| **Envelope powers (this version)** | New amplifier: only new coefficients | One multiplication chain per power and term; high powers are small and sensitive to rounding |
| Look-up tables | One complex multiplication per delay pair, whatever the order | Table memory and updates, sometimes interpolation |
| Exported networks | Flexible shapes | Recurrent state must be updated in time order |

With tables, all terms of one delay pair merge: Σ_k c_kqm x(n−q) a(n−m)^k = x(n−q)·T_qm[a(n−m)]. Selecting single terms, as here, gains little from this unless they share pairs; for tables one would select pairs instead. We did not build a table version.

</details>

## Status

A personal project, not
affiliated with any employer.
