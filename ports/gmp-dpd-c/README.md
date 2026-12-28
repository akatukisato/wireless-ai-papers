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

Scores are **simulations** with amplifier models of real recordings. No microcontroller was run; only the size of the
compiled code was measured.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

### Digital predistortion (DPD)

The power amplifier in a radio transmitter distorts strong signals more than weak ones. This widens the spectrum and
leaks power into neighbouring channels, where it disturbs other users. DPD computes the distortion in advance and
applies the opposite one to the signal, so that the two cancel at the amplifier output. It runs on every sample, which
is why the cost per sample matters.

![Distortion and repair](../../papers/fsnn-dpd-2026/figures/problem.png)

*Left: a recorded amplifier. Right: simulated output spectrum with and without DPD; grey bands are the adjacent channels.*

### The sparse GMP

A generalized memory polynomial (GMP) sums many products "signal × envelope^k", with present and past samples, each
with its own coefficient. The past samples are needed because an amplifier has memory: its output also depends on what
was sent shortly before. The *sparse* GMP keeps only the most useful of 2420 candidate terms, picked
one at a time by how much of the remaining error they explain (orthogonal matching pursuit). "30 terms"
means 30 such products: more terms are usually more accurate and always cost more. It is not a neural network. In our
[comparison](../../papers/fsnn-dpd-2026) with small neural networks it reached a given accuracy with the fewest operations
on both amplifiers at the targets tested, which is why it was chosen here.

Amplifiers A (200 MHz signal) and B (160 MHz) are two public recordings shipped with OpenDPD. Scores
use models of them, not the devices.

"Shaped" rounding feeds each rounding error back into the next samples. This moves
the error out of the adjacent channels and raises it elsewhere. **Its code is not published**; the "shaped" rows below are for
comparison and cannot be reproduced from this repository alone.

### Terms used on this page

| Term | Meaning |
|---|---|
| ACLR | Adjacent-channel leakage ratio: power leaked into the next channel, relative to a wanted carrier. The worse side counts |
| In-band error | Error of the wanted signal itself, inside its own band |
| Far leakage | The strongest leakage beyond the adjacent channels |
| dB | All scores here are better when more negative. 10 dB less means a tenth of the power |
| Word length (bits) | Fineness of the arithmetic: 256 levels at 8 bits, 4096 at 12 bits |
| Rounding error | The small difference left when a value is moved to the nearest level |
| Amplifier model | A program fitted to a recording, which distorts like the recorded amplifier |
| Design | The coefficients, delays and scales fitted to one amplifier, stored in `gmp_design.h` |

## Why integers and C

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

Three decisions make this suitable for small hardware:

- **Shifts instead of divisions.** Every scale is a power of two.
- **Overflow is excluded beforehand.** The exporter computes the largest sum that can occur and picks the accumulator
  width from it. Nothing has to be checked at run time.
- **Block processing is optional.** Computing 64 samples together is faster on a PC; computing one at a time needs the
  least memory and adds no waiting. Both give the same output.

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

| Value | Format | How it is chosen |
|---|---|---|
| Signal x | Q0.F, 1.0 = 2^F | 16-bit input rounded to b bits |
| Envelope a and its powers a_k | 0 to 2^F | Clipped at 1.0 |
| Product p_i | Scale multiplied by 2^(−g_i) | From its peak on the training signal, to use as many of the b bits as possible |
| Coefficient w_j | One common scale 2^(−S) | Largest S for which the largest coefficient still fits b bits |

- The gain 2^(g_i) of each product comes from its peak on the training signal; S is the largest shift for which all coefficients fit.
- The sum is bounded by 2^F·Σ(|w_I| + |w_Q|). For amplifier A at 12 bits with 30 terms this needs 27 bits, a product 24, so `int32_t` is enough.
- Terms with equal k and equal delay difference share one product: 30 terms need 17 products.
- The square root is found bit by bit without branches, then rounded using the remainder.
- Right-shifting negative numbers is implementation-defined in C99, so the sign is removed before each shift and restored
  afterwards. Every compiler therefore gives the same result.

</details>

## Results

![Leakage against bits](figures/leakage.png)

**How to read it:** the closer a point lies to the dotted floating-point line, the less the integers cost. Lower is better
throughout. The two panels have different vertical scales; the differences on amplifier B are only about 1 dB.

"C program" says whether the C output equals the Python integer reference in every sample.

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

- **12 bits are practically as good as floating point** in leakage.
- **At 10 bits** leakage grows by up to about 1 dB and the in-band error by up to 3 dB.
- **At 8 bits** the 30-term design loses 7 dB on amplifier A. Shaping recovers 5 dB of it but raises the far leakage.
- **On amplifier B 12 terms beat 30**, so the smaller design is enough there.

<details>
<summary>Predicting loss from word length</summary>

With L₀ the floating-point leakage and R₈ the 8-bit rounding error,

```math
L_b=10\log_{10}\Bigl(10^{L_0/10}+10^{(R_8-6.02(b-8))/10}\Bigr)
```

Each extra bit lowers the rounding power by 6.02 dB. For A with 30 terms (L₀ = −48.2, R₈ = −42.8 dB, the latter from an emulation in floating point):

| Bits | Predicted | This version |
|---|---|---|
| 8 | −41.7 dB | −41.3 dB |
| 10 | −47.3 dB | −47.0 dB |
| 12 | −48.1 dB | −48.1 dB |

The agreement within 0.4 dB shows that rounding explains nearly all of the loss; no harm from overflow or clipping is visible.
As a rule of thumb, rounding noise 10 dB below the floating-point leakage costs about 0.4 dB. For A with 30 terms this needs about 11 bits.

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

- **Mult. / add:** real operations per sample, by OpenDPD's counting.
- **Smallest memory:** coefficients plus delay lines, as needed in dedicated hardware.
- **Time:** one core of Intel(R) Xeon(R) Processor @ 2.30GHz, `-O3 -march=native`, in blocks of 64 unless stated.
- **Cortex-M4 bytes:** compiled with `-Os` and `DPD_BLOCK=1`. The code was not run on a microcontroller.
- **Latency:** no look-ahead. With blocks of 64, the latency is the time to fill the block.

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
address and undefined-behaviour sanitizers find nothing.

| 8 bits, amplifier A, 30 terms | Emulation | Real integers | Verdict |
|---|---|---|---|
| Plain rounding | −41.4 dB | −41.3 dB | Practically equal |
| Shaped rounding | −46.2 dB | −46.0 dB | Practically equal |

Behaviour with a real amplifier or on a real
microcontroller is **unknown**.

## Where it could be used (expectation, untested)

| Situation | Fit | Reason |
|---|---|---|
| SDR experiments on a PC | Likely good | One core handles tens of MS/s |
| Reference ("golden model") for an FPGA design | Likely good | The integer output is fully defined, so a circuit can be checked bit by bit |
| Small microcontroller | Very narrowband signals only | The code is small, but each sample needs hundreds of operations |
| 200 MHz base station on a CPU | Poor | Needs about a billion samples per second |

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | 説明書 |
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

Input 32768 and output 2^(DPD_BITS-1), for example 2048 at 12 bits, stand for 1.0. **The ready-made designs fit the two recorded amplifiers
only**; fit your own coefficients for yours and export them:

```python
from dpdtk.integer import IntegerGMP
IntegerGMP(model, bits=12).export("my_dpd")   # model: a fitted SparseGMP
```

To redo the results, from the repository root:

```sh
pip install -e ".[dev,dpd]"
cd ports/gmp-dpd-c
python run_experiments.py   # about 2 minutes, needs gcc or clang
python make_figures.py
pytest
```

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

**How correctness is checked.** The Python and the C version are written separately from the same formulas and must agree in every bit. That cannot
reveal an error in the formulas themselves, so the comparison with the floating-point emulation [above](#is-it-valid) serves as a second check.

</details>

## Status

A personal project, not
affiliated with any employer.
