# DeRa against UniChirp's "blue": which reads weaker LoRa signals?

English | [日本語](README.ja.md)

> **日本語：** 「青の方法」を、よく似た研究DeRaや、AIを使うNELoRaと比べたものです。やさしい説明は[日本語版](README.ja.md)にあります。

An independent NumPy reproduction, by simulation and on one public recording, of the payload
decoder in

> DeRa: Deep-Range Low-Power Wide Area IoT via Ultra-sensitive Signal Detection, ACM MobiCom 2026.
> [author copy](https://cse.msu.edu/~caozc/papers/mobicom26-du.pdf) ·
> [DOI](https://doi.org/10.1145/3795866.3844157)

It is compared with the receivers of [../unichirp-secon2026](../unichirp-secon2026), above all
"blue" (`clock`: phase slope from the CFO, intercept measured on the preamble), and with the
published results of NELoRa (SenSys 2021).

## In short

A LoRa receiver sees each symbol split into two tones, which must be added in phase to read weak
signals. This page compares ways to find the phase offset between them:

- **Blue** is our variant of UniChirp, named after its colour in the plots. It takes how fast the
  offset changes from the clock error, and measures where it starts on the known preamble.
- **DeRa** computes the whole offset without measuring it (stage 1), then also aligns the symbols of
  a packet with each other (stage 2).
- **NELoRa** cleans the signal with a neural network before deciding.

**We found no setting where blue clearly beats DeRa.**

- **Blue ties with DeRa stage 1**, within 0.1 dB at every SF.
- **DeRa wins under clean conditions.** With no phase jump and no frequency drift, its stage 2
  reads signals 0.4 to 0.7 dB weaker than blue can.
- **Stage 2 is fragile.** A drift of 6 Hz/s at SF10, or a jump above about 30° at each wrap,
  breaks it. DeRa then falls back to stage 1, which makes it a tie, not a win for blue.
- **On a real SF12 recording the plain magnitude sum was at least as good as blue.**
- **Blue needs about 2.3 dB less signal than NELoRa's published SF7 result**, but that is not a
  test on the same signals.

**Against the paper:** the decoding gain agrees within about 0.2 dB and the weakest readable
signal within 1.4 dB, with two differences unexplained; see [below](#do-the-results-agree-with-the-paper).

What blue does offer is simplicity: little memory, and an answer after every symbol.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

LoRa is a low-power, long-range radio. Each symbol is a chirp whose start frequency carries the
data; it rises, reaches the top of the band and wraps to the bottom. The spreading factor
(SF, 7 to 12) sets its length: higher is slower and reaches further.

![How one chirp becomes two tones, and what adding them does](../unichirp-secon2026/figures/two_peaks.png)

After dechirping, the parts before and after the wrap appear as two tones, each with part of the
symbol's energy. Added in phase they recover all of it; in opposite phase they cancel. (Colours in
this drawing are unrelated to those of the methods.)

### Terms used on this page

| Term | Meaning |
|---|---|
| Tone, peak | One of the two parts of a dechirped symbol, and its maximum in the spectrum |
| Phase | Timing of a wave within its cycle; 180° is opposite |
| Phase jump | A sudden phase change by the transmitter at the wrap |
| CFO | Carrier frequency offset between transmitter and receiver |
| Drift | Change of the CFO during a packet |
| Preamble | Known chirps at the start of a packet |
| Channel filter | Removes noise outside the LoRa band before anything else is computed |
| SER | Symbol error rate: share of symbols read wrongly |
| CRC | Check value that tells whether a packet was read correctly |

### What "blue" does

The phase offset between the tones follows a straight line over the packet, because the clocks of
transmitter and receiver run at slightly different speeds.

![Blue: slope from the CFO, intercept from the preamble](../unichirp-secon2026/figures/method_clock.png)

1. **Slope, computed.** Carrier frequency offset (CFO) divided by carrier frequency gives the clock
   error. In the example 2341 Hz / 470 MHz is 5.0 ppm, or -1.8° per chirp.
2. **Intercept, measured.** Seven phase measurements on the preamble (black dots) set the height of the line.
3. **Correct and add.** The line is extended over the payload, the second tone is rotated back by the
   prediction, and the tones are added.

UniChirp fits the slope to the noisy preamble points too, which often fails on weak signals; blue
replaces only that step.

- *Strength:* the slope does not depend on noisy measurements, so the prediction stays right late in the packet.
- *Weakness:* it needs a carrier and sampling rate from the same clock, and a phase jump
  at the wrap that stays constant in the packet.

The shared-clock idea is not new: DeRa uses it as well.

## The problem with existing methods

Dechirping an oversampled LoRa symbol gives two tones, one before and one after the frequency
wrap. They must be added in phase. With X₁ and X₂ the tones,

    angle(X₂ / X₁) = 2π·BW·τ(t) + φ₀

Three things cause the offset:

| Cause | Effect |
|---|---|
| Timing offset at the start, τ₀ | A constant part, 2π·BW·τ₀ |
| Clock error between the devices | τ(t) drifts linearly through the packet |
| Phase jump φ₀ of the transmitter at the wrap, if it has one | A further offset that timing does not explain |

The papers disagree about φ₀:

| Paper | Assumption about φ₀ |
|---|---|
| Ostinato work ([ToSN 2023](https://tong-shuai.github.io/assets/files/PDF/ToSN23.pdf)) | Random between 0 and 2π on low-cost devices |
| UniChirp (SECON 2026) | Constant in a packet, measurable on the preamble |
| DeRa (MobiCom 2026) | None: the phase is continuous, so everything follows from CFO and τ |

So the ranking should depend on the transmitter, and all three kinds are simulated.

<details>
<summary>What each receiver estimates</summary>

With t in chips and one shared clock, ε = CFO / f_c and

```math
\Delta\varphi(t)=2\pi(\tau_0-\varepsilon t)+\phi_0
```

Both take ε from the CFO. Blue measures only the sum 2πτ₀ + φ₀, from seven phase readings, which is all the fusion needs.
DeRa estimates τ₀ from all preamble energy and sets φ₀ = 0. They still tie, because a phase error δ costs only
sin²(δ/2) of the power for a wrap halfway: 20° cost 0.13 dB. If φ₀ is random per symbol, only the magnitudes
stay useful and \|X₁\| + \|X₂\| is close to the best rule.

</details>

<details>
<summary>Earlier receivers by decision statistic</summary>

| Receiver | Statistic | Source of loss |
|---|---|---|
| Classic, sampled at BW | \|X₁ + X₂\| | Tones cancel when Δφ is not zero |
| CloudLoRa (as described) | \|X₁\| + \|X₂\| | Each tone carries the noise of a whole symbol |
| LoRaTrimmer (as described) | \|V₁\|² + \|V₂\|² | Noise of one symbol in total, but phase unused |
| Purple | \|X₁\| + \|X₂\| after the filter | Phase unused, about 0.5 dB |
| Blue, DeRa stage 1 | \|X₁ + X₂e^(−jΔφ)\| | Error of the predicted Δφ |
| DeRa stage 2 | Re{(X₁ + X₂e^(−jΔφ))e^(−jθ)} | Error of the phase θ over the whole packet |

Each step down adds an assumption and gains sensitivity when it holds. Trimming and filtering remove the same noise, to about 0.15 dB in our check.

</details>

## How DeRa works

| Step | What it does | Code |
|---|---|---|
| Coarse offsets | CFO and τ from up- and down-chirp peaks (Eqs. 16-17) | `uc.synchronize` |
| Fine CFO | Phase rotation of the peak across the preamble, modulo one bin (Eqs. 13-14) | `dera.synchronize` |
| Coherent score | Maximise \|Σ Vᵢ·e^(−jPᵢ)\| over CFO and τ on a 5×5 grid (Eq. 12) | `dera.synchronize` |
| Stage 1 | Correct the tone pair by the computed 2π·τ(t), take the largest magnitude (Eqs. 20-23) | `dera.stage1` |
| Stage 2 | Predict the phase of every symbol, take the largest real part (Eq. 7) | `dera.stage2` |
| Stage 3 | If the CRC fails, repeat with the next of five offset candidates | `compare.decode` |

DeRa's packet detector is not reproduced: packets are assumed to be located to within 2 chips.

**The difference from blue.** Both assume one clock and take the slope of the phase line from the CFO. They differ in the
height of the line. Blue measures it on the preamble, which also captures a constant jump. DeRa computes it from the
arrival time and assumes there is no jump.

**Why stage 2 is strong, and why it breaks.** It works because, with every predictable phase removed, the correct peak points the same
way in all symbols. Drift or jumps undo that:

![Direction of the correct peak in 40 symbols](figures/common_phase.png)

*SF10, no noise, darker is later. At 470 MHz a drift of 6 Hz is about 0.01 ppm.*

- **Left:** all arrows agree, so a peak that points elsewhere can be rejected as noise.
- **Middle:** a drift of only 6 Hz per second turns the arrows steadily.
- **Right:** a jump of 45° at each wrap scatters them.

When the arrows disagree, stage 2 rejects correct peaks. Stage 1 is unaffected, because it only compares the two tones
within one symbol.

<details>
<summary>Stage 2 in formulas, and how much it can gain</summary>

Z_k[h] is the stage-1 sum of symbol k and θ_k(h) its phase predicted from CFO and timing. One common phase α is left:

```math
\hat\alpha=\arg\sum_k Z_k[\hat h_k]\,e^{-j\theta_k(\hat h_k)},\qquad \hat h_k^{(2)}=\arg\max_h\ \mathrm{Re}\left\{Z_k[h]\,e^{-j(\theta_k(h)+\hat\alpha)}\right\}
```

With α known this is coherent detection:

```math
P_e=1-\int_{-\infty}^{\infty}\varphi\!\left(x-\sqrt{2E_s/N_0}\right)\Phi(x)^{M-1}dx
```

| SF | Non-coherent limit (dB) | Coherent limit (dB) | Possible gain (dB) | Gain of stage 2 here (dB) |
|---|---|---|---|---|
| 7 | −11.0 | −12.1 | 1.1 | 0.3 |
| 10 | −19.0 | −19.8 | 0.9 | 0.5 |
| 12 | −24.4 | −25.2 | 0.8 | 0.6 |

(10 % symbol errors.) The rest is presumably lost to errors in CFO, timing and α; we did not split it.
A drift of r Hz/s moves the phase by πrt². At 6 Hz/s that is about 4° at the end of an SF7 payload and 116° at SF10,
which matches where stage 2 breaks.

</details>

<details>
<summary>The synchronisation search</summary>

Each of the 12 windows (8 preamble, 2 sync word, 2 down-chirps) is dechirped to v_i(t) and turned back by the phase P_i that a trial CFO c and delay τ predict:

```math
(\hat c,\hat\tau)=\arg\max_{c,\tau}\Bigl\lvert\sum_i\int v_i(t)\,e^{-j2\pi P_i(t;c,\tau)}\,dt\Bigr\rvert
```

This is maximum likelihood when one common phase is unknown. Rotation between chirps gives c only modulo one bin, so five integer offsets are tried. Up-chirp peaks fix c − τ, so only
a narrow strip is searched. The last grid step is about 0.0007 bin and 0.002 chip. Stage 1 needs only 2πτ(t); stage 2 accumulates 2πΔc per symbol and is far more sensitive.

</details>

## Methods compared

| Colour | Name | What it does | Why it is here |
|---|---|---|---|
| Purple | `magnitude` | Adds the peak heights and ignores phase: \|X₁\| + \|X₂\| | The simplest method; extra work must beat it |
| Orange (tables) | `fit` | Slope and intercept both fitted to the preamble phases | UniChirp's formula taken literally |
| Blue | `clock` | Slope from the CFO, intercept measured on the preamble, tones added in phase | The method under test |
| Yellow | `dera1` | Slope and intercept both computed from CFO and timing, tones added in phase | Closest relative of blue |
| Pink | `dera2` | Stage 1, plus one common phase for all payload symbols | DeRa's strongest step |
| Tables only | `dera` | Stages 1, 2 and 3 in turn | DeRa as its paper uses it |
| Dashed black | Limit | Best possible decision on one symbol at a time | Reference. Pink uses all symbols jointly and may pass it |

Every method gets the same packets and noise, and the same channel filter. Settings follow the
DeRa paper: 903.9 MHz, 125 kHz, 1 MHz sampling, 8 preamble and 2 sync-word chirps, 16-byte
payload at rate 4/8. Clock error is up to 10 ppm (9 kHz) and timing offset up to 2 chips.
SNR is in-band, Ps / (N0·BW).

## Results: simulation

*Colours: purple adds the magnitudes of the two tones; blue takes the slope of their phase offset from the CFO, measures the intercept on the preamble, and adds in phase; yellow (DeRa stage 1) computes the whole offset; pink (stage 2) also aligns all symbols.*

![SER at SF7 for three kinds of transmitter](figures/ser_by_transmitter.png)

**How to read it:** further left and lower is better.

- **No jump:** stage 2 is best and passes the symbol-by-symbol limit. Blue and stage 1 coincide.
- **Constant jump:** stage 2 fails. Blue and stage 1 coincide again.
- **Random jumps:** every prediction fails; only the magnitude sum survives.

The tie under a constant jump was not expected, since DeRa has no term for φ₀. A jump that
repeats every chirp looks almost exactly like an extra CFO and an extra delay. DeRa's coherent
search absorbs it into both: the estimates are wrong, yet the tones line up.

![SER against the size of the jump](figures/jump_size.png)

*0.5 dB above the limit. Blue overtakes stage 2 at about 30°.*

<details>
<summary>Why a constant jump looks like a timing offset</summary>

A jump φ₀ that accumulates chirp by chirp turns the preamble like an extra CFO of φ₀/2π bins. Up-chirp peaks fix
CFO − τ, so τ rises by φ₀/2π chips as well, and stage 1 corrects 2πτ + φ₀, the right value. One noiseless SF7 packet:

| φ₀ | φ₀/2π | CFO error (bins) | τ error (chips) |
|---|---|---|---|
| 45° | 0.125 | 0.121 | 0.082 |
| 90° | 0.250 | 0.244 | 0.198 |
| 150° | 0.417 | 0.419 | 0.419 |

Down-chirps have no jump and pull the estimate back a little. Stage 1 does not mind. Stage 2 does: at 45° the CFO is
0.004 bin short, about 1.5° per symbol or 80° over 56 symbols, and the term −2πτh/N adds an error that depends on the data.

</details>

### SNR for 10 % symbol error rate (dB, in-band)

| SF | Limit | Purple | Blue | Stage 1 | Stage 2 | Blue, constant jump | Stage 1, constant jump | Stage 2, constant jump |
|---|---|---|---|---|---|---|---|---|
| 7 | -11.0 | -10.3 | -10.8 | -10.9 | -11.3 | -10.9 | -10.9 | – |
| 8 | -13.6 | -13.0 | -13.5 | -13.5 | -14.0 | -13.5 | -13.5 | – |
| 9 | -16.3 | -15.7 | -16.1 | -16.2 | -16.8 | -16.2 | -16.2 | – |
| 10 | -19.0 | -18.4 | -18.8 | -18.9 | -19.5 | -18.8 | -18.8 | – |
| 11 | -21.7 | -21.1 | -21.6 | -21.6 | -22.2 | -21.6 | -21.5 | – |
| 12 | -24.4 | -24.0 | -24.3 | -24.4 | -25.0 | -24.4 | -24.5 | – |

More negative is better. A dash means the target was not reached in the range tested.

### SNR for 90 % packet delivery (dB, in-band, no jump)

A packet counts as delivered with at most one wrong symbol in each interleaver block of eight,
which rate 4/8 coding always repairs.

| SF | Purple | Blue | Stage 1 | Stage 2 | Complete DeRa |
|---|---|---|---|---|---|
| 7 | -8.8 | -9.7 | -9.7 | -9.7 | -10.2 |
| 8 | -11.9 | -12.4 | -12.4 | -12.7 | -13.0 |
| 9 | -14.5 | -15.1 | -15.0 | -15.5 | -15.7 |
| 10 | -17.4 | -17.9 | -17.9 | -18.4 | -18.4 |
| 11 | -20.4 | -20.6 | -20.7 | -21.0 | -21.1 |
| 12 | -22.8 | -23.3 | -23.4 | -24.1 | -24.4 |

<details>
<summary>From symbol errors to packets</summary>

With independent symbol errors of probability p and B blocks of eight,

```math
P_{\mathrm{packet}}=\bigl[(1-p)^8+8p(1-p)^7\bigr]^B
```

90 % needs p = 2.4 % at SF7 (B = 7) and 2.9 % elsewhere (B = 5). The single-symbol limit reaches these at −9.6, −12.5, −17.9 and −23.4 dB for SF7, 8, 10 and 12; blue measures −9.7, −12.4, −17.9 and −23.3 dB.
Its errors are therefore close to independent. Stage 2 fails in bursts when its phase prediction is wrong, so the formula does not apply. This probably explains why its advantage at SF7 vanishes at packet level.

</details>

### One condition changed at a time

Symbol error rate in %, no jump, 0.5 dB above the limit.

| Change | SF | Purple | Orange | Blue | Stage 1 | Stage 2 | Lost packets, blue | Lost packets, complete DeRa |
|---|---|---|---|---|---|---|---|---|
| Nothing | 7 | 12.1 | 30.7 | 7.3 | 7.2 | 5.2 | 56 | 17 |
| Nothing | 10 | 10.7 | 28.8 | 6.9 | 6.7 | 3.2 | 38 | 10 |
| Nothing | 12 | 9.8 | 24.8 | 6.1 | 6.3 | 3.2 | 25 | 2 |
| Carrier drifts by 6 Hz/s | 7 | 11.9 | 30.4 | 7.4 | 7.2 | 5.0 | 56 | 21 |
| Carrier drifts by 6 Hz/s | 10 | 10.8 | 28.1 | 6.6 | 6.4 | 31.6 | 36 | 32 |
| Carrier drifts by 6 Hz/s | 12 | 14.9 | 31.2 | 11.5 | 10.4 | 71.9 | 68 | 55 |
| Carrier drifts by 20 Hz/s | 7 | 11.8 | 30.5 | 7.4 | 7.2 | 5.0 | 56 | 19 |
| Carrier drifts by 20 Hz/s | 10 | 10.9 | 27.4 | 6.8 | 6.7 | 53.6 | 41 | 36 |
| Carrier drifts by 20 Hz/s | 12 | 67.8 | 64.4 | 70.7 | 67.4 | 89.3 | 100 | 100 |
| Carrier drifts by 100 Hz/s | 7 | 11.8 | 30.6 | 7.3 | 7.1 | 10.1 | 59 | 32 |
| Carrier drifts by 100 Hz/s | 10 | 17.3 | 33.0 | 14.1 | 13.0 | 70.7 | 89 | 82 |
| Carrier and sampling use separate clocks | 7 | 12.7 | 30.7 | 7.7 | 7.6 | 5.3 | 58 | 21 |
| Carrier and sampling use separate clocks | 10 | 19.9 | 32.2 | 17.8 | 16.7 | 10.7 | 68 | 40 |
| Carrier and sampling use separate clocks | 12 | 56.6 | 58.6 | 56.4 | 54.2 | 50.6 | 95 | 85 |
| 2.4 GHz, 203 kHz bandwidth, CFO up to 40 kHz | 7 | 12.1 | 30.2 | 7.3 | 7.2 | 4.7 | 59 | 22 |
| 2.4 GHz, 203 kHz bandwidth, CFO up to 40 kHz | 10 | 10.1 | 29.2 | 6.5 | 6.5 | 3.2 | 33 | 7 |
| 2.4 GHz, 203 kHz bandwidth, CFO up to 40 kHz | 12 | 9.4 | 25.4 | 6.1 | 6.0 | 3.7 | 35 | 10 |
| Short packet, 16 payload symbols | 7 | 12.5 | 23.8 | 7.5 | 7.3 | 3.0 | 22 | 3 |
| Short packet, 16 payload symbols | 10 | 11.4 | 17.4 | 6.9 | 7.1 | 2.9 | 16 | 2 |
| Short packet, 16 payload symbols | 12 | 11.1 | 21.2 | 7.2 | 7.2 | 3.1 | 18 | 2 |

- **Blue and stage 1 stay together** throughout.
- **Stage 2 breaks at 6 Hz/s** from SF10 upwards.
- **At SF12 even slow drift hurts every method**, because the frequency moves during the packet by a sizeable part of a bin.
- **Complete DeRa was never worse than blue** by more than the statistical scatter. When stage 2 fails, the answer of
  stage 1 remains.

<details>
<summary>Drift counted in bins</summary>

The CFO is measured once per packet. Drift over the packet length T, in bins of BW/2^SF:

| SF | T (s) | Bin (Hz) | 6 Hz/s | 20 Hz/s | 100 Hz/s |
|---|---|---|---|---|---|
| 7 | 0.070 | 977 | 0.000 | 0.001 | 0.007 |
| 10 | 0.43 | 122 | 0.02 | 0.07 | 0.35 |
| 12 | 1.71 | 30.5 | 0.34 | 1.12 | 5.6 |

It grows with 4^SF, because both the packet length and the inverse bin width double with each SF. Stage 2 breaks much earlier, since its phase error πrt² already exceeds
100° at SF10 and 6 Hz/s, where the frequency has moved by only 0.02 bin.

Every method fails near one bin (SF12 at 20 Hz/s). LoRa's low data rate optimisation, which uses every
fourth symbol value, exists to tolerate this; the simulations do not use it, so they are harsher than real SF12.

</details>

## Results: a real recording

*Colours: purple adds the magnitudes of the two tones; blue takes the slope of their phase offset from the CFO, measures the intercept on the preamble, and adds in phase; yellow (DeRa stage 1) computes the whole offset; pink (stage 2) also aligns all symbols.*

The NELoRa authors publish [a recording](https://github.com/hanqingguo/NELoRa-Sensys) with two
SF12 packets from a commodity LoRa node.

![Phase measured on the recording, and decoding with added noise](figures/real_signal.png)

### Does a real device jump?

**This device shows almost no phase jump.** The phase between the tones follows a straight line
with less than 2° of scatter. After subtracting timing and clock drift, −1° and about −6° remain, about
the accuracy of the measurement. The line's slope gives a clock error of 1.8 ppm, and the CFO gives
1.9 ppm, which supports the shared-clock assumption of both blue and DeRa. The carrier drifts by
4 to 6 Hz/s. This is one recording of two packets, not a statement about LoRa devices in general.

### Decoding with added noise

SNR for 10 % symbol error rate:

| Method | SNR (dB) |
|---|---|
| Purple (magnitude sum) | -24.2 |
| Orange (free line fit) | -23.4 |
| Blue (slope from CFO, intercept measured) | -23.9 |
| DeRa stage 1 | -23.8 |
| DeRa stage 2 | not reached |
| Limit for one symbol at a time | -24.4 |

Stage 2 fails because of the drift, as in the simulation. The drift also shifts the phase between
the tones away from its prediction, which costs blue and stage 1 a little and leaves the
magnitude sum untouched. The DeRa paper reports good field results; the failure here concerns
this recording, this SF and this reimplementation. Drift matters far less for shorter symbols.

<details>
<summary>How the jump was measured, and why purple won</summary>

1. The symbols are read from the clean recording and taken as correct.
2. Each symbol is dechirped with its known value and split at the wrap.
3. The common frequency offset of both parts is removed, which leaves their phase difference at the wrap.
4. Symbols with more than 300 chips on both sides are fitted with a line:

```math
\Delta\varphi_k=\phi_0+2\pi\tau_0-2\pi\varepsilon\,t_k
```

The slope (1.8 ppm) and the CFO (1.9 ppm) are separate measurements of the clock.
The intercept minus 2πτ₀ gives φ₀, but an error of 0.01 chip in τ₀ already means 3.6°, so −6° is not evidence of a jump.

Over 1.25 s of payload, 5 Hz/s turns the phase by πrt² ≈ 24 rad, which no single common phase can represent. The same drift moves the tones by about 0.2 bin at the end. The centres of the two segments are half a symbol apart,
so blue's correction is off by about 36° there. That costs up to 0.4 dB at the end and less on average, while the whole benefit of using phase is only about 0.4 dB. The direction fits purple's 0.3 dB lead, but does not explain all of it; the rest is unknown.

The same 76 symbols are decoded many times with fresh noise. This averages the noise, but says nothing about differences between devices.

</details>

## Results: NELoRa

![Published NELoRa results on the same SNR scale](figures/nelora_published.png)

NELoRa turns the signal into a time-frequency image, lets a neural network remove the noise, and then decides on the
symbol. The authors' SF7 results use the SNR over the full 1 MHz; 9 dB is added here.

| Method | 10 % SER at (dB) | Signals |
|---|---|---|
| Baseline of the NELoRa paper | -7.0 | Real (published) |
| Magnitude sum without filter | -7.2 | Simulated |
| **NELoRa** | **-8.5** | Real (published) |
| Magnitude sum with filter | -10.3 | Simulated |
| **Blue** (slope from CFO, intercept measured) | **-10.9** | Simulated |
| Limit for one symbol at a time | -11.0 | Theory |

- **The scales match.** The two unfiltered baselines agree to 0.2 dB.
- **A channel filter gains more** (3.1 dB) than NELoRa's network (1.5 dB).
- **Little is left to gain in white noise.** NELoRa also decides one symbol at a time, so it cannot pass the limit, and
  blue is already 0.1 dB from it.
- **Not covered:** structured noise, interference and multipath, where a network might help. The signals also differ, so
  this is not a contest on equal terms.

`nelora.py train` trains a network from the papers' description and tests it on the same packets
as the others. The script runs and the network can memorise a small set, but **no fully trained result exists
yet**: that needs a machine with a GPU.

<details>
<summary>Why no network can pass the limit in white noise</summary>

For equally likely symbols, white noise and a uniform carrier phase,

```math
p(r\mid h)\;\propto\;I_0\!\left(\frac{2\lvert z_h\rvert}{N_0}\right),\qquad z_h=\langle s_h,r\rangle
```

I₀ is increasing, so choosing the largest \|z_h\| has the lowest possible error rate among all functions of one received
symbol, networks included. The argument does not cover coloured noise, interference or pulses, joint decisions over
several symbols or a code, or an unknown jump or multipath that prevents forming z_h.

</details>

## Do the results agree with the paper?

**Verdict: the decoder reproduces the paper, and the weakest readable signal agrees within 1.4 dB.
Two differences remain unexplained.**

### Absolute thresholds

![SNR needed, paper and ours](figures/paper_level.png)

**How to read it:** the closer a marker lies to the dotted line of the paper, the better the agreement.

SNR over the full 1 MHz (9 dB below the in-band SNR used elsewhere here), in dB:

| Target | Receiver | SF7 paper | SF7 ours | SF10 paper | SF10 ours | SF12 paper | SF12 ours |
|---|---|---|---|---|---|---|---|
| 10 % SER | CloudLoRa | -15.1 | -14.9 | -24.3 | -23.2 | -29.2 | -29.1 |
| 10 % SER | LoRaTrimmer | -16.3 | -16.3 | -25.3 | -25.2 | -30.5 | -30.3 |
| 10 % SER | **DeRa** | **-19.5** | **-19.6** | **-29.2** | **-27.8** | **-34.3** | **-33.4** |
| 90 % packets | CloudLoRa | -14.2 | -13.5 | -22.6 | -22.5 | -28.5 | -28.9 |
| 90 % packets | LoRaTrimmer | -16.1 | -16.3 | -24.8 | -25.2 | -30.5 | -30.1 |
| 90 % packets | **DeRa** | **-19.8** | **-19.1** | **-28.4** | **-27.4** | **-33.3** | **-32.9** |

- Paper values are measured from the vector graphics of its Figs. 5 and 6, to about 0.1 dB. The gains
  they imply match those in its text.
- **Our values borrow the paper's detection rate.** The paper counts undetected packets as errors, and
  we have no detector, so our decoder results are multiplied by the detection rate in its Fig. 5(a).
- The paper's bars at SF8, SF9 and SF11 lie exactly on straight lines between SF7, SF10 and SF12 and
  may be interpolated, so only the three SFs that also have curves are compared.

### Gains over the baselines

The paper reports gains over two earlier receivers, so `validate_dera.py` builds both: CloudLoRa
(\|X₁\| + \|X₂\|, no filter) and LoRaTrimmer (\|V₁\|² + \|V₂\|², each tone measured only while
present; computed here with the channel filter, which is equivalent to about 0.15 dB).

"Offsets known" gives every receiver the true offsets, so only the decision rule is compared. With "own synchronisation" each
receiver estimates them itself, as in practice.

![Gain of DeRa over two earlier receivers, paper and ours](figures/paper_gain.png)

*Bands: range given in the paper's text. Lines: ours, at 10 % symbol error rate.*

| Quantity (gains in dB, range over SF7 to SF12) | Paper | Ours | Verdict |
|---|---|---|---|
| Offsets known, 10 % SER, over LoRaTrimmer | 1.9 to 2.0 | 1.7 to 2.1 | Agrees |
| Offsets known, 10 % SER, over CloudLoRa | 4.6 to 4.7 | 4.1 to 4.9 | Roughly agrees |
| Offsets known, 90 % packets, over LoRaTrimmer | 1.7 to 1.9 | 1.5 to 2.0 | Agrees |
| Offsets known, 90 % packets, over CloudLoRa | about 3.1 | 3.9 to 5.6 | **Differs, cause unknown** |
| Own synchronisation, 10 % SER, over LoRaTrimmer | 3.3 to 3.9 | 1.4 to 1.6 | 2.6 to 3.3 once missed packets are counted |
| Own synchronisation, 10 % SER, over CloudLoRa | 4.4 to 5.2 | 3.9 to 4.3 | Slightly smaller |
| Own synchronisation, 90 % packets, over LoRaTrimmer | 2.9 to 3.7 | 1.5 to 1.9 | 2.2 to 2.8 once missed packets are counted |
| Own synchronisation, 90 % packets, over CloudLoRa | 4.8 to 5.7 | 3.9 to 5.7 | Agrees at SF7 to SF9, smaller above |
| 90th percentile CFO error, SF7 at -16 dB | 16.99 Hz | 4.0 Hz | **Differs, cause unknown** |
| Same, SF10 at -24 dB | 0.70 Hz | 0.99 Hz | Close with phase noise |
| Same, SF12 at -28 dB | 0.42 Hz | 0.47 Hz | Close with phase noise |
| Packets lost to a random frequency walk of 8 Hz/√s, SF7 / SF10 / SF12 (points) | 0.1 / 0.5 / 14.8 | 0 / 0 / 21 | Agrees |
| CFO up to 40 kHz | stable, about 70 to 85 % of packets | no packet lost | Same robustness, different level |

Our CFO errors include phase noise of 1 rad/√s, which the paper uses in its drift test. We could not
tell whether its CFO figures include any; without it ours are 2.8, 0.36 and 0.07 Hz.

**Why we trust the decoder.** With the offsets given to every receiver, only the decision rule
differs, and there the gain over LoRaTrimmer matches within about 0.2 dB. The weakness matches
too: only SF12 suffers from a wandering carrier. We found no evidence of an implementation error,
so the DeRa code is unchanged.

**What does not match.**

- *Gain over LoRaTrimmer with own synchronisation: mostly explained.* In the paper's curves the
  baseline's error rate settles at exactly its share of undetected packets (8.3 % for both at SF12,
  -30 dB). Its gain therefore includes detection. Counting missed packets the same way moves ours from
  1.4 to 1.6 dB up to 2.6 to 3.3 dB. A half-bin grid for the baselines gave only 1.8 to 1.9 dB. The formula is in the
  [fold below](#counting-missed-packets).
- *Packet gain over CloudLoRa with known offsets: unknown.* The paper plots SF10 and SF12 only, where
  ours are 4.8 and 3.9 dB against 3.1. Its CloudLoRa delivers 70 % of packets at 20 % SER (SF10,
  -26 dB), so its errors must be clustered. Sending a fixed payload does not reproduce this: with ten
  different ones we deliver at most 10 % at that SER.
- *CFO error at SF7: unknown.* Even at 6 dB less signal ours is only about 6 Hz. The paper's Fig. 7 also
  shows only 70 to 80 % of packets at SF7 and -17 dB, where its Fig. 6 shows nearly all, so conditions of
  Fig. 7 may differ in a way the text does not state.
  Both of these extra checks were one-off runs and are not stored in the repository.
- *With known offsets, all three of the paper's receivers are 0.9 to 2.0 dB better than ours.* A common
  shift points to the SNR scale rather than to one decoder. On this scale its LoRaTrimmer also slightly
  passes the symbol-by-symbol limit (-28.0 dB at SF10). The paper gives no SNR formula, so this is
  not confirmed.

<a id="counting-missed-packets"></a>
<details>
<summary>How missed packets are counted</summary>

The paper counts the symbols of undetected packets as errors. Assuming that detection and demodulation fail independently,

```math
\mathrm{SER}_{\mathrm{total}}(\gamma)=1-P_{\mathrm{det}}(\gamma)\,\bigl(1-\mathrm{SER}_{\mathrm{dec}}(\gamma)\bigr)
```

P_det is the detection rate of each receiver read from the paper's plot, SER_dec our decoder's error rate. The SNR needed is found by interpolating to
SER_total = 10 %.

**Weak point.** Packets that are hard to detect probably also have poor offset estimates. With such a positive correlation this formula overstates the errors.
Where P_det is below 0.9, the target cannot be met even by a perfect decoder: detection, not demodulation, then sets the threshold.

</details>

**The comparison with blue stands.** Both receive the same packets and estimate their own offsets;
the mismatches mainly concern the older baselines. If the real DeRa's CFO estimate at SF7 is
coarser than ours, that would weaken DeRa. Whether blue would then win is open.

## Implementation cost

125 kHz bandwidth, 1 MHz input, filter then decimation to 250 kHz. Real multiplications.

| Receiver | SF | Per symbol (mult./sample) | Offset search (mult./sample) | Total | Memory (KiB) |
|---|---|---|---|---|---|
| Blue (UniChirp, slope from CFO) | 7 | 43.2 | 0.0 | 43.2 | 3 |
| Blue (UniChirp, slope from CFO) | 12 | 45.8 | 0.0 | 45.8 | 94 |
| DeRa stage 1 | 7 | 43.2 | 15.8 | 59.1 | 3 |
| DeRa stage 1 | 12 | 45.8 | 1.9 | 47.6 | 94 |
| DeRa stages 1 and 2 | 7 | 44.0 | 15.8 | 59.8 | 31 |
| DeRa stages 1 and 2 | 12 | 46.5 | 1.9 | 48.4 | 734 |
| DeRa, all five candidates (worst case) | 7 | 74.0 | 15.8 | 89.8 | 74 |
| DeRa, all five candidates (worst case) | 12 | 86.5 | 1.9 | 88.4 | 1779 |

- **Multiplications:** decoding costs the same for blue and stage 1. DeRa adds the offset search,
  which weighs most on short packets.
- **Memory:** this is the largest difference. Stage 2 must keep every spectrum until the common phase is known, which at
  SF12 takes about 8 times the memory of blue.
- **Latency:** blue answers after each symbol, stage 2 only after the packet.

The coarse synchronisation is common to all and not counted. FFT and fusion latency per symbol
is as in [the UniChirp README](../unichirp-secon2026/README.md#implementation-cost).

<details>
<summary>Where the memory goes</summary>

Stage 2 stores one complex value (2 × 16 bits) per candidate and payload symbol: 56 × 128 × 32 bits = 28 KiB at SF7 and
40 × 4096 × 32 bits = 640 KiB at SF12. The worst case also keeps the whole packet at 2 × BW and 10 bits, to retry
with another offset. Keeping only the best few candidates per symbol would save most of it; this is not tested.

</details>

### Fixed-point loss (dB at 10 % symbol error rate, against floating point)

| Word length | SF7 stage 1 | SF7 stage 2 | SF10 stage 1 | SF10 stage 2 |
|---|---|---|---|---|
| 8 bits | 0.2 | 0.2 | 1.4 | 1.4 |
| 8 bits, 16-bit FFT | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 bits, 16-bit FFT | 0.0 | 0.0 | 0.0 | 0.0 |

8-bit samples with a 16-bit FFT are enough for stage 2 as well.

## Where to use which

"Blue" takes the slope of the phase offset from the CFO and measures the intercept; the magnitude sum ignores phase.

| Setting | Choice | Basis |
|---|---|---|
| Static nodes, SF7 to SF9, stable oscillator | Complete DeRa | Simulated: stage 2 pays off |
| SF11 and SF12 with oscillators that warm up while sending | Magnitude sum or blue | Simulation and the recording |
| Small, cheap gateways; answers needed quickly | Blue or magnitude sum | Cost table |
| Signals too weak to be noticed at all | DeRa's detector | DeRa paper; not tested here |
| Transmitters with a new random jump each time | Magnitude sum | Simulated |
| Strong multipath or interference | Open | Not tested here |

## Choices the paper leaves open

These are the places to check when judging the results.

- **Independent code.** In December 2026 the authors' [repository](https://github.com/daibiaoxuwu/DeRa)
  held a signal generator and the CloudLoRa baseline, but not DeRa itself. Details will differ.
- **Search grid.** Step sizes are not given. Five whole-bin aliases times nine delays are
  scored, then a 5×5 grid is narrowed by three, four times.
- **Baselines.** LoRaTrimmer and CloudLoRa are built from the papers' text. Their synchroniser is
  not described, so they use UniChirp's.
- **Jump model.** Each up-chirp wrap adds the jump, which carries over to later chirps.
  Down-chirps have none.
- **Packet rule.** Coding is not simulated; the one-in-eight rule replaces it, with a perfect CRC.
- **Recording.** The payload starts one chip earlier than nominal. With that, all symbols are
  multiples of four and the symbol phases are smooth. Correct symbols are read from the clean
  recording. The carrier is taken as 470 MHz.
- **Low data rate mode.** On the recording, decisions are rounded to multiples of four, for all
  methods. The SF11 and SF12 simulations do not use this mode.

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | This guide | 説明書 |
| `dera.py` | DeRa's offset estimator and both decoding stages | 主役。DeRaの測り方と読み方 |
| `compare.py` | Simulated comparison on identical packets | 同じ電波で全部の方法を比べる |
| `real_signal.py` | Phase jump and decoding on a real recording | 本物の電波の記録で試す |
| `nelora.py` | Published NELoRa results; training and testing a network | NELoRaと比べる |
| `validate_dera.py` | Checks our DeRa against the numbers in the paper | 論文の数字と合っているかを確かめる |
| `cost.py` | Cost table (`--lang ja` for Japanese) | 手間を計算する |
| `make_figures.py` | Draws all figures | グラフを描く |
| `results/*.json` | Saved results behind tables and figures | 結果の記録 |
| `figures/`, `figures/ja/` | Figures in English and Japanese | グラフ |
| `tests/test_dera.py` | Automatic checks | 答え合わせ |

Purple, orange and blue come unchanged from `unichirp.py` in the [UniChirp folder](../unichirp-secon2026).

```text
src/loratk (makes signals and noise)
  -> unichirp.py (purple, orange, blue) and dera.py (yellow, pink)
  -> compare.py, real_signal.py, nelora.py, validate_dera.py (same signals for all)
  -> results/ -> make_figures.py -> figures/
```

In `results.json`: `curve` is SF7 in detail, `sf` each SF, `jump` the jump sweep, `conditions`
the one-at-a-time changes, `fixed` the word lengths; `ser` is the symbol and `per` the packet
error rate. In `validation.json`: `gains` over the two baselines, `cfo` errors, `drift`,
and `with_missed_packets`, thresholds counted as in the paper. `paper_figures.json` holds the numbers
read from the paper's plots.

## Run it

From the repository root:

```sh
pip install -e ".[dev]"
pytest papers/dera-mobicom2026
cd papers/dera-mobicom2026
python compare.py --quick --out /tmp/quick.json   # about 4 minutes on 4 cores
python compare.py                                 # about 30 minutes on 4 cores
python validate_dera.py  # about 15 minutes on 4 cores
python cost.py
python make_figures.py

git clone https://github.com/hanqingguo/NELoRa-Sensys
python real_signal.py NELoRa-Sensys/symbol_generation/input/pt2   # about 2 minutes on 4 cores
python nelora.py published NELoRa-Sensys
python nelora.py train --sf 7 --jump none         # needs PyTorch, preferably a GPU
```

Expect about ±0.1 dB at SF7 and more at SF11 and SF12, where fewer packets are sent.

## Patents and licence

The code is Apache-2.0. The DeRa and NELoRa repositories state no licence, so neither their code
nor the recording is included; only numbers read from them are. A short web search in December 2026
found no patent specific to DeRa. That is not a legal clearance. LoRa modulation itself is covered
by Semtech patents. Check before commercial use.

This is a personal project, not affiliated with any employer or organisation, or with the
papers' authors.

NELoRa: C. Li et al., "NELoRa: Towards Ultra-low SNR LoRa Communication with Neural-enhanced
Demodulation," ACM SenSys 2021. See also [NELoRa-Bench](https://arxiv.org/abs/2305.01573).
