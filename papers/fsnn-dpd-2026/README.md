# Low-complexity neural DPD through feature selection: a reproduction and comparison

English | [日本語](README.ja.md)

> **日本語：** アンプのゆがみを、材料を選んで軽くしたAIで直す論文を、動かして確かめたものです。やさしい説明は[日本語版](README.ja.md)にあります。

An independent reproduction, built on [OpenDPD](https://github.com/lab-emi/OpenDPD) and two public amplifier
recordings, of

> M. Thys et al., Low Complexity Neural Network Digital Predistortion of Wideband Power
> Amplifiers through Feature Selection, July 2026. [arXiv 2607.15441](https://arxiv.org/abs/2607.15441)

compared with memory polynomials (MP, GMP), a sparse GMP, the phase-normalized network (PNN)
and the integer GRU of [MP-DPD](https://arxiv.org/abs/2404.15364).

## In short

Digital predistortion (DPD) distorts a signal in advance so that a power amplifier's own distortion
cancels. The paper feeds a small neural network only a few selected features instead of all past samples.

- **Feature selection does save operations on amplifier A**: about 40% against PNN, a network fed
  with every past sample, at equal accuracy. On amplifier B it helps only at low accuracy.
- **The paper's final step, MRMR ranking, did not work in our reproduction.** MRMR orders features by
  relevance to the target minus similarity to those already chosen. Among 13 variants,
  replacing MRMR by the plain LASSO order or by OMP recovers the accuracy. Whether an unstated
  detail explains this is unknown.
- **A sparse GMP without any network is a strong baseline**, and the cheapest method on A. It sums a few
  dozen products "signal × envelope^k", chosen from 2420 candidates.
- **Every method loses accuracy at 8 bits.** Our proposal for this weakness is
  [noise-shaped rounding](../../proposals/dpd-noise-shaping).
- **OpenDPD supplies recordings, amplifier models, metrics and cost rules.** We only add the methods it
  does not have, so our numbers stand next to its published table.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

| Term | Meaning |
|---|---|
| Feature, term | One input of a network, or one product in a polynomial, e.g. signal × envelope² |
| ACLR | Power leaked into the adjacent channel. The worse side counts |
| EVM | Error of the received constellation points |
| Inverse NMSE | How accurately the inverse of the amplifier was fitted |
| FLOPs | Operations per sample by the counting rules of the paper's Table I |
| Amplifier model | A program fitted to a recording, which distorts like the recorded amplifier |
| GRU | A small recurrent network that carries a memory from sample to sample |

All dB scores here are better when more negative. 10 dB less means a tenth of the power.


## The problem with existing methods

A power amplifier distorts strong signals, and the distortion depends on recent samples
(memory). The result is leakage into the neighbouring channels (ACLR) and wrong constellation
points (EVM). Digital predistortion (DPD) distorts the signal the opposite way first.

![Distortion and repair](figures/problem.png)

*Left: recorded amplifier A; the spread around the curve is memory. Right: output spectrum in
simulation; the grey bands are the adjacent channels.*

DPD runs on every sample, hundreds of millions of times per second, so operations per sample
decide the power bill.

| Existing approach | Strength | Weakness |
|---|---|---|
| MP | Simplest; coefficients by least squares | Ignores products with neighbouring envelopes, so accuracy is limited |
| GMP | Adds those products; common industrial starting point | Grows quickly with memory and order |
| PNN | Flexible shapes with few neurons | Feeds every delayed sample to the network, so its first layer is large |
| Recurrent networks (MP-DPD) | Compact memory, and trained for integers | The state is rewritten at every sample, which is hard to parallelise |

The paper's answer is to keep the network but give it only the inputs that matter.

<details>
<summary>Why distortion leaks, in complex baseband</summary>

Only odd-order products fall near the carrier. For third order

```math
y(n)=g\,\bigl(x(n)+c_3\,x(n)\lvert x(n)\rvert^2\bigr)
```

and x\|x\|² is up to three times as wide as x, which fills the adjacent channels. The part that stays in band raises EVM.
The predistorted signal is widened in the same way, so DPD runs at several times the bandwidth (4.9 times on A).
Rotating x by a constant phase rotates y by the same phase; all structures here keep this property: GMP uses the
signal once per term, PNN and FSNN remove and restore the phase, and GainNet's network sees envelopes only.

</details>

## The methods compared

![Processing steps](figures/flow.png)

| Method | What it does | Why it is included |
|---|---|---|
| MP | Σ c·x(n−q)·\|x(n−q)\|^k | The basic method |
| GMP | MP plus terms with leading and lagging envelopes | The usual industrial starting point |
| Sparse GMP | 6 to 60 of 2420 GMP terms, chosen by orthogonal matching pursuit (OMP) | Separates the benefit of *selection* from that of a *network*. Not in the paper |
| PNN | Phase of z(n) removed, delayed I/Q into a small tanh network, phase restored | The paper's baseline |
| FSNN-MRMR (paper) | 321,200 candidate features, LASSO to about 2000, MRMR ranking, smaller network | The proposal |
| FSNN-OMP | Same, but the ranking step is OMP | Shows how much the ranking matters |
| GainNet | A network sees envelopes only and outputs complex gains for delayed samples | A network without phase normalization, which is patented |
| MP-DPD | 502-weight GRU trained with integer rounding in the loop | The public low-precision baseline |

**The paper's pipeline**

1. **Build features.** Signals and envelopes of the past 200 samples are combined to w(n−l)·\|z(n−m)\|^p, where w is the
   phase-normalized signal.
2. **LASSO** fits the target with a penalty on every coefficient used. Useless features get the coefficient 0, and about 2000
   remain.
3. **MRMR** ranks these by relevance to the target minus similarity to the features already chosen.
4. **Train** a small network on the first few dozen.

Steps 1 to 3 run once, offline. In use, only the chosen features are computed.

**How OMP differs.** MRMR compares features in pairs and does not see what the chosen set as a whole still lacks. OMP adds
the feature that best explains the *remaining* error. It is a classic method, not a new one, and has been used
for DPD before ([Becerra et al., 2018](https://researchgate.net/publication/325983655_A_Doubly_Orthogonal_Matching_Pursuit_Algorithm_for_Sparse_Predistortion_of_Power_Amplifiers)).

Sizes in the tables: MP (5, 4) means envelope powers 0 to 4 at 4 delays. The first two numbers of a GMP mean
the same, the other four set the reach of its cross terms. "30 terms" of a sparse GMP are 30 products. "12 delays, 8 units" of a
network are 12 past samples and 8 neurons; "40 features, 6 units" are 40 chosen inputs and 6 neurons.

<details>
<summary>Formulas: the structures</summary>

With a(n) = \|z(n)\| and θ(n) the phase of z(n):

```math
\begin{aligned}
\text{GMP:}\quad & u(n)=\sum_{k,q}\alpha_{kq}z(n-q)a(n-q)^k+\sum_{k,q,m}\beta_{kqm}z(n-q)a(n-q-m)^k\\
&\qquad\quad\ +\sum_{k,q,m}\gamma_{kqm}z(n-q)a(n-q+m)^k\\
\text{PNN:}\quad & u(n)=z(n)+e^{j\theta(n)}f\bigl(a(n),\,z(n-1)e^{-j\theta(n)},\dots,z(n-T)e^{-j\theta(n)}\bigr)\\
\text{GainNet:}\quad & u(n)=z(n)+\sum_{d}g_d\bigl(a(n),\dots,a(n-E+1)\bigr)\,z(n-d)
\end{aligned}
```

FSNN replaces the inputs of PNN by selected products. GMP (5, 14, 3, 12, 3, 2) has 5·14 + 3·12·(3+2) = 250 complex terms.
The sparse GMP picks from z(n−q)·a(n−m)^k: 20 for k = 0 plus 6·20·20 for k = 1 to 6, together 2420, all causal.
The FSNN candidates are 2M + 4M + 2M·4M = 321,200 for M = 200 and four powers: 400 phase-normalized signals, 800 envelope powers and their 320,000 products.
GMP is linear in its coefficients, so one least-squares solution gives them. GainNet can also be read as an FIR filter whose taps depend on the level.

</details>

<details>
<summary>Formulas: LASSO, MRMR and OMP</summary>

```math
\begin{aligned}
\text{LASSO:}\quad & \min_{w}\ \tfrac{1}{2n}\Bigl\lVert t-\sum_i w_i\varphi_i\Bigr\rVert_2^2+\lambda\lVert w\rVert_1\\
\text{MRMR:}\quad & \arg\max_{i\notin S}\ I(\varphi_i;t)-\tfrac{1}{\lvert S\rvert}\sum_{s\in S}I(\varphi_i;\varphi_s)\\
\text{OMP:}\quad & \arg\max_{i\notin S}\ \frac{\lvert\langle(\mathbf I-P_S)\varphi_i,(\mathbf I-P_S)t\rangle\rvert^2}{\lVert(\mathbf I-P_S)\varphi_i\rVert^2}
\end{aligned}
```

t is the wanted correction (x − z)e^(−jθ). Our OMP also projects the candidates (orthogonal least squares), so each step maximises the
actual drop in squared error. MRMR cannot see features that help only in combination, which are common among correlated delayed samples.

I is the mutual information, counted in 16 bins. It also captures nonlinear relations, which could favour MRMR when the network can use them; we saw no such benefit here.

</details>

<details>
<summary>What runs per sample, and why the phase is removed</summary>

- An amplifier turns its output by the same constant angle as its input. Removing the phase of z(n) builds this in, so the network need not learn it.
- The price: z(n − l)e^(−jθ(n)) changes for every l at every n and cannot be reused. GMP products z(n)·a(n)^k can be stored and read back later, one reason why the sparse GMP is so cheap.
- With H neurons and S inputs the first layer costs S·H multiplications, so fewer inputs help most.
- One selected feature with delay 200 needs 200 stored samples. The selection has no penalty for this, which explains the memory of the FSNN rows below.

</details>

## Evaluation protocol

The protocol is that of OpenDPD's DPD Arena (version 2.5.0). `src/dpdtk` is a thin add-on that registers
our predistorters in OpenDPD at run time; no OpenDPD file is changed.

![OpenDPD and the add-on](figures/layers.png)

| Item | Choice |
|---|---|
| Amplifier A | OpenDPD `APA_200MHz_b` recording (200 MHz, 5 carriers); OpenDPD's frozen TRes-GRU as the amplifier model |
| Amplifier B | OpenDPD `DPA_160MHz` recording (160 MHz, 4 carriers); not in the Arena; an OpenDPD GMP fitted here as the amplifier model |
| Splits | Training, validation, test. Selection and fitting use training data only |
| Learning | Indirect learning (amplifier output → input), as in the paper; at most 30,000 training samples |
| Training output | Inverse NMSE: the **measured** recording, as in the paper. Leakage, EVM, integers: the amplifier model's output, as the Arena requires |
| Networks | Three seeds, median reported; same Levenberg-Marquardt training for all |
| Yardsticks | Inverse NMSE (the paper's validation NMSE), ACLR (worse side), EVM (A only), in-band error |
| Cost | The paper's Table I FLOPs; OpenDPD's multiplications and additions; stored words; look-ahead |
| Integers | Inputs, coefficients, products and output rounded to 12, 10 and 8 bits |

| Yardstick | What it tells |
|---|---|
| Inverse NMSE | How well the inverse was fitted, over all frequencies. Used for "operations at equal accuracy" |
| ACLR | How much neighbours are disturbed |
| EVM, in-band error | How much the wanted signal itself is wrong |
| Operations, words | What the method costs per sample, and what it must store |

OpenDPD's published 500-parameter GMP row is
reproduced to three decimals (ACLR −46.246, EVM −47.546, NMSE −36.998 dB).

**Leakage and EVM are simulation**: the predistorted signal goes into a model of the recorded
amplifier, not into an amplifier.

<details>
<summary>Formulas: training, metrics and score</summary>

Indirect learning fits a post-inverse G from z = y/g to x and uses it as u = G{x}. This is exact only if an exact inverse exists;
noise on y biases the coefficients, and x peaks higher than z. Direct learning through an amplifier model could reduce leakage itself;
we stay with the paper's choice. Networks are updated by Levenberg-Marquardt:

```math
\delta=\bigl(J^{\mathsf T}J+\mu I+\lambda\,\mathrm{diag}(J^{\mathsf T}J+\mu I)\bigr)^{-1}\bigl(J^{\mathsf T}e-\mu w\bigr)
```

```math
\mathrm{NMSE}=10\log_{10}\frac{\sum\lvert\hat x-x\rvert^2}{\sum\lvert x\rvert^2},\qquad
\mathrm{ACLR}=\max_{\text{left, right}}10\log_{10}\frac{P_{\mathrm{adjacent}}}{P_{\mathrm{carrier}}}
```

OpenDPD's score, with Q the mean improvement of EVM and ACLR in dB, P the parameters and OPs the multiplications plus additions:

```math
\mathrm{FoM}=Q-5\log_{10}\frac{P}{1000}-5\log_{10}\frac{\mathrm{OPs}}{2000}
```

For the sparse GMP with 30 terms this is 23.6 + 6.1 + 4.3 = 34.0. Halving both operations and parameters earns 3 dB, which is why the score favours small designs.

</details>

## Results: operations at equal accuracy

*FSNN is the paper's network on selected features, ranked by MRMR (paper) or OMP (ours). PNN gets every
past sample. GainNet sees envelopes only. MP, GMP and sparse GMP are polynomials without a network.*

![Operations against inverse NMSE](figures/inverse.png)

**How to read it:** lower left is better, meaning few operations and an accurate inverse.

| Method | A: FLOPs at −38 dB | vs PNN | B: FLOPs at −35 dB | vs PNN |
|---|---|---|---|---|
| Sparse GMP | 139 | −76% | 119 | −60% |
| FSNN-OMP | 358 | −39% | 323 | +9% |
| PNN | 589 | – | 296 | – |
| GainNet | 678 | +15% | 235 | −21% |
| MP | not reached | – | 268 | −9% |
| GMP | 1706 | +190% | 523 | +77% |
| FSNN-MRMR (paper) | not reached | – | not reached | – |

FLOPs are read on straight lines between the measured sizes. A negative percentage means fewer operations than PNN.

- **Amplifier A:** the sparse GMP is cheapest, without any network. FSNN with OMP ranking also
  beats PNN, which confirms the paper's idea that selecting features saves operations. With the
  MRMR ranking of the paper it loses to PNN; see the next sections. Above about 700 FLOPs,
  FSNN-OMP is about 0.6 dB more accurate than the best sparse GMP.
- **Amplifier B:** at −35 dB the sparse GMP needs less than half of PNN's operations, but both
  OMP-based methods stop near −35.5 dB. PNN and GainNet go further (GainNet: −36.3 dB at 368 FLOPs).
  The best method depends on the amplifier.

<details>
<summary>How equal accuracy is computed, and what sets the floor</summary>

For each method only sizes that no cheaper size beats are kept, and the operation count at the target is read by linear interpolation. The count need not belong to a real design.

The inverse error contains model error, measurement noise in the recorded output and information lost in compression. Only the first shrinks with size. On B the sparse GMP and the OMP network stop near −35.5 dB while GainNet reaches −36.3 dB,
so the first two still had model error left. Whether GainNet has reached the limit of the recording is unknown.

</details>

## Results: leakage and constellation error

*FSNN is the paper's network on selected features, ranked by MRMR (paper) or OMP (ours). PNN gets every
past sample. GainNet sees envelopes only. MP, GMP and sparse GMP are polynomials without a network.*

![ACLR against operations](figures/aclr.png)

**How to read it:** lower is better. The dotted line is the leakage without DPD.

**Amplifier A**

| Method | Size | FLOPs | ACLR (dB) | In-band error | EVM (dB) |
|---|---|---|---|---|---|
| No DPD | – | 0 | −28.7 | −19.2 | −19.9 |
| MP | (5, 4) | 176 | −42.9 | −29.9 | −29.9 |
| GMP | (5, 14, 3, 12, 3, 2) | 2046 | −46.2 | −46.5 | −47.5 |
| Sparse GMP | 30 terms | 282 | −48.2 | −46.7 | −47.7 |
| PNN | 12 delays, 8 units | 590 | −47.2 | −43.7 | −44.2 |
| PNN | 16 delays, 12 units | 1062 | −49.4 | −47.3 | −48.3 |
| FSNN-MRMR (paper) | 40 features, 6 units | 752 | −40.8 | −32.3 | −32.3 |
| FSNN-OMP | 20 features, 6 units | 404 | −46.8 | −45.2 | −45.8 |
| FSNN-OMP | 40 features, 6 units | 706 | −49.1 | −48.5 | −49.6 |
| GainNet | 14 taps, 8 units | 740 | −48.4 | −45.3 | −46.0 |

**Amplifier B**

| Method | Size | FLOPs | ACLR (dB) | In-band error | EVM (dB) |
|---|---|---|---|---|---|
| No DPD | – | 0 | −33.1 | −19.5 | – |
| MP | (5, 8) | 336 | −36.6 | −38.8 | – |
| GMP | (5, 8, 3, 4, 2, 2) | 744 | −36.5 | −39.1 | – |
| Sparse GMP | 16 terms | 152 | −36.4 | −39.7 | – |
| PNN | 5 delays, 9 units | 360 | −36.2 | −39.7 | – |
| PNN | 8 delays, 8 units | 438 | −36.5 | −39.9 | – |
| FSNN-MRMR (paper) | 40 features, 6 units | 657 | −33.2 | −31.4 | – |
| FSNN-OMP | 20 features, 6 units | 419 | −36.6 | −39.1 | – |
| FSNN-OMP | 40 features, 6 units | 706 | −36.0 | −38.8 | – |
| GainNet | 8 taps, 6 units | 368 | −36.4 | −39.8 | – |

All methods except FSNN-MRMR are equal on amplifier B (−35.3 to −36.7 dB). The input signal
itself has −38.3 dB, and the amplifier model is of limited accuracy, so small differences there
mean nothing. FSNN-MRMR hardly improves on no DPD there.

**Why the order differs from the previous section.** That section measures how well the inverse is fitted, this one what
comes out of the amplifier. On A, small PNNs leak little although their inverse is poor: their error stays in
band, as EVM shows.

**Does the training data matter?** Training on the measured recording instead of the amplifier model's output changes the ACLR of the
designs above by at most 1.5 dB, so the conclusions do not depend on that choice.

<details>
<summary>How NMSE, EVM and ACLR relate</summary>

Split the remaining error by frequency: NMSE sees all of it, EVM the in-band part, ACLR the adjacent part. Plain least squares works first on the strongest, in-band, part. A weighted fit could favour leakage; we did not use one, to keep conditions equal.

On B the input itself leaks −38.3 dB, and it is the target, so no DPD can do better. Taking this out of a −36.5 dB result in power leaves about −41.2 dB for amplifier and DPD.
Designs here are fitted to and scored on the same amplifier model, which can flatter them compared with the device.

</details>

### Why the ranking matters

![Number of features against accuracy](figures/selection.png)

Both curves start from the same 2000 LASSO survivors, so the ranking alone makes the difference. MRMR scores each feature on its own and
in pairs, so features that help only in combination come late.

## Implementation cost

What each method would need on a chip, and how much leakage it gives away with coarse integers. MP-DPD is a small
recurrent network (GRU) trained with rounding in the loop.

| Method | Size | Mult. | Add | Words | Look-ahead | Float | 12 bit | 10 bit | 8 bit |
|---|---|---|---|---|---|---|---|---|---|
| MP | (5, 4) | 93 | 80 | 76 | 0 | −42.9 | −42.7 | −41.8 | −34.3 |
| GMP | (5, 14, 3, 12, 3, 2) | 1043 | 1000 | 962 | 2 | −46.2 | −45.6 | −42.3 | −32.5 |
| Sparse GMP | 12 terms | 67 | 48 | 126 | 0 | −42.7 | −42.7 | −42.5 | −40.0 |
| Sparse GMP | 30 terms | 161 | 120 | 268 | 0 | −48.2 | −48.1 | −47.2 | −41.4 |
| PNN | 12 delays, 8 units | 282 | 255 | 252 | 0 | −47.2 | −47.1 | −46.5 | −39.5 |
| PNN | 16 delays, 12 units | 506 | 471 | 468 | 0 | −49.4 | −49.3 | −47.9 | −40.8 |
| FSNN-MRMR (paper) | 40 features, 6 units | 391 | 307 | 1454 | 0 | −40.8 | −30.1 | −22.3 | −16.3 |
| FSNN-OMP | 20 features, 6 units | 191 | 161 | 230 | 0 | −46.8 | −46.6 | −46.3 | −41.1 |
| FSNN-OMP | 40 features, 6 units | 357 | 295 | 1076 | 0 | −49.1 | −48.8 | −46.6 | −35.0 |
| GainNet | 14 taps, 8 units | 339 | 338 | 342 | 0 | −48.4 | −48.3 | −47.6 | −41.7 |
| MP-DPD (GRU) | 502 weights | 504 | 522 | 512 | 0 | −43.6 | −43.5 | −42.2 | −34.8 |

Real multiplications and additions per sample by OpenDPD's rules (a table lookup such as tanh counts
as one of each); "words" counts coefficients and stored past
values; look-ahead is in samples. The ACLR columns are for amplifier A. Pipeline latency was
not measured, because no hardware was built. At A's 983 Msample/s, 161 multiplications per
sample are about 160 billion per second.

![Loss from coarse arithmetic](figures/bits.png)

- **12 bits** cost under 1 dB, except for FSNN-MRMR.
- **10 bits** cost up to 3 dB for the sparse GMP, PNN, GainNet and FSNN-OMP.
- **8 bits** bring all of these to −35 to −42 dB, whatever they reached in floating point:
  rounding noise becomes the common limit. The 500-parameter GMP loses 14 dB, because many small rounding errors
  add up.
- FSNN-MRMR can become worse than no DPD in integers, probably because large weights cancel;
  this was not studied further.
- MP-DPD, trained with rounding in the loop, loses 9 dB at 8 bits. Its paper reports 8 to 10 dB
  with 8-bit weights and activations.

<details>
<summary>Predicting the 8-bit floor</summary>

One rounding to b bits (step Δ = 2^(1−b), full scale ±1) adds Δ²/6 to a complex signal, spread over the sample rate, so the
adjacent channel receives (Δ²/6)·(B_ch/F_s)/P_c relative to one carrier. Amplifier A, 30 terms, 8 bits:

| Contribution | Adjacent channel |
|---|---|
| Output rounding alone (formula) | −46.3 dB |
| All rounding steps, measured at the DPD output | −42.8 dB |
| Residual leakage in floating point | −48.2 dB |
| Sum of the last two | −41.7 dB |
| Simulated 8-bit ACLR | −41.4 dB |

Each bit lowers the rounding part by 6 dB. Large coefficients that cancel amplify inner rounding errors.

</details>

All methods but MP-DPD are trained in floating point and rounded afterwards, with a separate
scale per input. Moving the rounding noise out of the adjacent channels recovers much of the loss;
see the [proposal](../../proposals/dpd-noise-shaping).

## Do the results agree with the paper?

**Verdict: the central claim, that selecting features makes the network cheaper, is plausible on
amplifier A. The final MRMR step could not be reproduced from the description.**

![The paper's table next to ours](figures/paper.png)

### Directly comparable

| Quantity | Paper | Ours | Verdict |
|---|---|---|---|
| Smallest PNN | 360 FLOPs, 128 coefficients | 360, 128 (5 delays, 9 units) | Exact |
| Number of candidate features | 321,200 | 321,200 | Exact |
| FLOPs saved against PNN, LASSO ranking alone | 29–48% | 41% (A); none on B (21% more) | Plausible on A only |
| Same, LASSO then OMP | 29–48% | 39–69% (A, −34 to −40 dB); 36% at −34 dB, none from −35 dB (B) | Plausible on A, only partly on B |
| Same, LASSO then MRMR (as in the paper) | 29–48% | none (41% more at −30 dB on A) | **Does not agree** |

The 29–48% are computed here from the rows of Table II with similar NMSE. The text itself
states 25% and 32% for simulations.

### Not directly comparable

| Quantity | Paper | Ours (A) | Reason |
|---|---|---|---|
| Inverse NMSE of FSNN | −35.4 to −41.2 dB | −25.7 to −40.6 dB | Other amplifier and signal |
| ACLR of FSNN | −41.2 to −43.8 dB, measured | −31.8 to −50.4 dB | Real amplifier against a model |
| EVM of FSNN | 1.08 to 1.38% (−39.3 to −37.2 dB) | −27.4 to −50.7 dB | Includes the limits of the instruments |

### Why our numbers can be trusted

OpenDPD's public 500-parameter GMP row is reproduced to three decimals with our fitting and
predistorter code. The feature table,
network gradients and both rankings were tested; the MRMR tests are not included.

### The MRMR disagreement

We varied what the paper leaves open, with 20 features and the same network size:

| Memory M | LASSO survivors (A / B) | Ranking | Bins | Inverse NMSE: A | B |
|---|---|---|---|---|---|
| 200 | 1979 / 1958 | MRMR | 16 | −29.6 dB | −28.0 dB |
| 200 | 1979 / 1958 | MRMR | 8 | −30.4 dB | −28.0 dB |
| 200 | 1979 / 1958 | MRMR | 32 | −29.9 dB | −28.3 dB |
| 200 | 297 / 280 | MRMR | 16 | −29.0 dB | −31.5 dB |
| 50 | 1926 / 1915 | MRMR | 16 | −29.1 dB | −28.5 dB |
| 20 | 1620 / 1670 | MRMR | 16 | −27.8 dB | −28.8 dB |
| 20 | 277 / 281 | MRMR | 16 | −28.4 dB | −31.0 dB |
| 20 | 95 / 85 | MRMR | 16 | −31.6 dB | −32.0 dB |
| 200 | 20 / 19 | none (LASSO weights) | – | −38.5 dB | −35.3 dB |
| 20 | 20 / 19 | none (LASSO weights) | – | −38.5 dB | −35.3 dB |
| 200 | 1979 / 1958 | OMP | – | −39.5 dB | −35.5 dB |
| 20 | 1620 / 1670 | OMP | – | −39.1 dB | −35.7 dB |
| 20 | 277 / 281 | OMP | – | −39.4 dB | −35.8 dB |

**No MRMR variant clearly beats a PNN of similar cost** (−31.7 dB on A, −36.1 dB on B). Simply taking the 20 largest LASSO weights is 7 to 11 dB better on
A, so feature generation and LASSO work and the loss arises in the ranking. Whether the authors'
MRMR differs in an unstated detail, whether it suits their amplifiers better, or whether their
larger networks hide the effect is **unknown**. The authors' code or data would settle it.

### Other published numbers

| Reference | Published | Ours | Verdict |
|---|---|---|---|
| OpenDPD GRU, 442 weights, same amplifier A | ACLR −44.6 to −46.8 dB (mean of both sides) | −43.0 to −45.3 dB (502 weights, worse side) | About 1.5 dB worse; shorter training and a stricter yardstick |
| MP-DPD loss from float to 8 bits | 8 to 10 dB, measured | 9 dB | Agrees, although amplifier and method of measurement differ |

### Next to OpenDPD's published table

![Our designs among OpenDPD's](figures/arena.png)

**How to read it:** upper left is better, meaning few operations and a large improvement. Grey points are OpenDPD's
published designs.

| Design | Size | Weights | Operations | Quality (dB) | FoM (dB) |
|---|---|---|---|---|---|
| Sparse GMP | 30 terms | 60 | 281 | 23.6 | 34.0 |
| FSNN-OMP | 40 features, 6 units | 260 | 652 | 25.1 | 30.4 |
| FSNN-OMP | 20 features, 6 units | 140 | 352 | 22.0 | 30.0 |
| PNN | 16 delays, 12 units | 434 | 977 | 24.7 | 28.1 |
| OpenDPD's table: TRes-GRU | best FoM | 447 | 987 | 24.7 | 28.0 |
| GainNet | 14 taps, 8 units | 308 | 677 | 22.9 | 27.8 |
| OpenDPD's table: qgru_amp1 | best quality | 1894 | 3834 | 29.4 | 26.6 |
| FSNN-MRMR (paper) | 40 features, 6 units | 260 | 698 | 12.4 | 17.6 |

Quality is the mean improvement of EVM and ACLR. FoM is OpenDPD's score, which subtracts the cost in
weights and operations.

- **Below about 600 operations the sparse GMP gives the best quality.** The lightest published design uses
  390 operations. Against the published design with the
  best FoM it has a seventh of the weights and under a third of the operations, at about 1 dB less quality.
- **The best quality overall is still OpenDPD's.**
- This is not a claim to beat the table: its networks use OpenDPD's long training through the amplifier
  model, the FoM strongly favours small designs, and the list of chosen terms is not counted as
  weights. Sparse GMP for DPD is known work.

<details>
<summary>Where the paper stands among DPD methods</summary>

| Line of work | Example here | Coefficients |
|---|---|---|
| Pruned Volterra series | MP, GMP | Least squares, unique |
| Automatic term selection | Sparse GMP (OMP) | Least squares at each step |
| Networks with phase normalisation | PNN | Iterative training |
| Selected inputs for such networks | **The paper (FSNN)** | Selection first, then training |
| Recurrent networks | MP-DPD, OpenDPD's GRU | Training through time |
| Level-dependent filters | GainNet | Iterative training |

The paper combines the second and third lines. Its fair rivals are thus the network with all inputs *and* a polynomial with selected terms, which is why the sparse GMP is included.

GMP has one least-squares solution, which also makes updates in operation easy. Networks can represent more shapes with the same number of operations, but the result depends on the starting values,
hence the median of three seeds.

The table orders the methods read or run here and is not a survey.

</details>

## Where it could be used

These are expectations from the simulation, not field results.

| Situation | Candidate | Reason |
|---|---|---|
| Small cells, private 5G | Sparse GMP | Fewest operations; coefficients re-estimated in closed form |
| SDR experiments | Sparse GMP, MP | Short code, no GPU |
| Large base stations saving energy | Sparse GMP or FSNN with a better ranking | Cost scales with the sample rate |
| Products avoiding the phase-normalization patent | Sparse GMP, GainNet | No phase normalization; other patents still need a check |
| Strongly varying temperature or frequency | Unknown | Terms may need re-selection; the recordings cover one condition |
| Amplifiers driven far into saturation | Unknown | Networks may gain an advantage |

With little distortion or very narrow signals, DPD may cost more energy than it saves.

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | この説明書 |
| `feature_selection.py` | Chooses the sparse GMP terms by OMP | しぼったGMPの項を選ぶ |
| `run_experiments.py` | Trains and scores MP, GMP, sparse GMP and GainNet | 育ててはかる |
| `gru_dpd.py` | Trains MP-DPD | MP-DPDを育てる |
| `train_in_opendpd.py` | Trains our designs with OpenDPD's Arena schedule (optional) | OpenDPDの育て方で育てる |
| `compare_paper.py` | Tables and comparison with the paper | 表と、論文との比較 |
| `make_figures.py` | Draws the figures | 図を描く |
| `results/` | Results, also of PNN and FSNN; `published.json` holds published numbers | 計算の結果 |
| `figures/`, `figures/ja/` | Figures in English and Japanese | 図 |
| `tests/test_dpd.py` | Tests | 答え合わせ |
| `src/dpdtk/__init__.py` | Marks the package | 部品の箱の目印 |
| `src/dpdtk/backbones.py` | Sparse GMP and GainNet as OpenDPD backbones | 足した2つのDPD |
| `src/dpdtk/designs.json` | Their default designs | 2つの設計 |
| `src/dpdtk/register.py` | Adds them to OpenDPD and its command line | OpenDPDに部品の名前を教える |
| `src/dpdtk/bench.py` | The benchmark, built from OpenDPD's parts | 試験場 |
| `src/dpdtk/net.py` | Small networks and their training | 小さいAIと育て方 |
| `src/dpdtk/integer.py`, `src/dpdtk/c/` | Integer-only sparse GMP and its [C program](../../ports/gmp-dpd-c) | 整数版とC言語版 |
| `src/dpdtk/fixedpoint.py` | Integer rounding and peak limiting | 整数に丸める |

## Choices the paper leaves open

| Not stated, or inconsistent | Our choice |
|---|---|
| Hidden layer sizes | Own grid. Only the first PNN row is matched exactly: 5 delays, 9 units give 360 FLOPs and 128 coefficients |
| Cost of computing the features | Table I rules applied to them |
| Candidate count 321,200 | Equals 2M+4M+8M², which leaves no room for Eq. 9; Eq. 9 features are omitted |
| Mutual information estimate in MRMR | 16 equal-count bins; 8 and 32 also tried |
| "100 to 200 features are optimal" | Cannot hold for the 98-coefficient network of Table II; we tried 6 to 100 |
| SGD settings | Levenberg-Marquardt for every network instead |

## Run it

The code of PNN, FSNN and the LASSO and MRMR feature selection is not included because of a
[patent](#source-licence-and-status), so their results cannot be reproduced from this repository alone. Everything else runs.

```sh
pip install -e ".[dev,dpd]"         # in the repository root
cd papers/fsnn-dpd-2026
python feature_selection.py         # sparse GMP terms
python run_experiments.py           # keeps the measured rows of PNN and FSNN
python compare_paper.py             # tables
python make_figures.py
pytest .
```

Python 3.11 or later. The first line also installs OpenDPD with the recordings, and PyTorch. No GPU is
needed. Optional:

```sh
python train_in_opendpd.py --design sparse_gmp --seed 0   # OpenDPD's Arena training, 1-2 h on a CPU (estimate)
python gru_dpd.py --seed 0                                # MP-DPD; seeds 0, 1, 2
python -m dpdtk.register --step train_dpd --dataset_name APA_200MHz_b --DPD_backbone gainnet  # OpenDPD's own CLI
```

The last command needs an amplifier model from OpenDPD's `--step train_pa` first.

## Source, licence and status

- Paper: M. Thys et al., [Low Complexity Neural Network Digital Predistortion of Wideband Power
  Amplifiers through Feature Selection](https://arxiv.org/abs/2607.15441), arXiv, July 2026,
  CC BY 4.0. No author code was found; this is written from the text.
- Baseline: [MP-DPD](https://arxiv.org/abs/2404.15364), TU Delft, IMS 2024.
- Recordings and amplifier model A: [OpenDPD](https://github.com/lab-emi/OpenDPD), Apache-2.0,
  version 2.5.0, installed as a package and unchanged.
- The authors' [measurements](https://doi.org/10.48804/306IIM) required a login and were not used.
- **Patents.** Phase normalization, used by PNN and FSNN, is the subject of
  [US 12621068 B2](https://patents.google.com/patent/US12621068B2/en). Both networks come close to
  its claims, so **their code is not published**; only results measured to verify the research are. The
  situation in Japan is unchecked. This is not legal advice. The Apache-2.0 licence grants no rights to third-party patents.
- Personal project, not affiliated with any employer, organisation or the authors.
