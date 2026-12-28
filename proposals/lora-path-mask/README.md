# Blind interference masking for LoRa (our proposal)

English | [日本語](README.ja.md)

> **日本語：** じゃまな電波が混ざってもLoRaを読み取る、新しい方法の提案です。やさしい説明は[日本語版](README.ja.md)にあります。

The [UniChirp receiver](../../papers/unichirp-secon2026/README.md) of this repository ("blue" there, explained [below](#background)) is near-optimal in white noise and fails quickly when another transmitter shares the band. This folder adds a stage in front of it that weakens only the time-frequency tiles where interference sits. It is not told what the interferer is, and nothing is trained.

- With interference 20 dB above the noise (SF9), symbol errors fall from 87–97 % to 0.7–21 % for five of six interferer types.
- It does **not** solve collisions with LoRa of the same spreading factor.
- For short noise pulses, plain blanking is sometimes better. Against LoRa of another spreading factor, an idealised subtraction is better when the interferer is weak, and at SF7 also when it is very strong.
- The comparison methods were checked against their papers. See [Are the results credible?](#are-the-results-credible)
- With recordings of seven real 868 MHz devices added to a recorded LoRa packet, it has the fewest errors of the methods compared.
- The recordings were mixed in the computer. No over-the-air test yet.
- The building blocks are textbook tools. See [What is new](#what-is-new) before citing this as novel.

> **Not published:** the proposed receiver, its experiments and the design details (weight formula, thresholds, tile sizes). This page
> gives the idea and the results, which cannot be reproduced from this repository alone. The comparison methods and the checks against
> published papers can be run.

> Lines marked with a triangle open further detail, such as formulas and conditions. The page can be read without them.

## Background

LoRa is a low-power, long-range radio. Each symbol is a chirp whose start frequency carries the
data; it rises and wraps from the top of the band to the bottom. The spreading factor (SF, 7 to 12)
sets its length: higher is slower and reaches further. Typical users are field sensors and water meters.

### The base receiver, "blue"

After dechirping, the parts before and after the wrap appear as two
tones. Added in phase they recover the energy of the whole symbol; out of phase they cancel.

![How one chirp becomes two tones, and what adding them does](../../papers/unichirp-secon2026/figures/two_peaks.png)

(The colours of this drawing are unrelated to those of the results figures.)

1. The receiver predicts the phase offset between the tones as a straight line over the packet. The slope comes from
   the clock error, i.e. carrier frequency offset over carrier frequency; the intercept is measured on
   the known preamble.
2. It rotates one tone back and adds the two.
3. It picks the candidate with the largest peak.

 "Blue" is its colour in the plots of the UniChirp page; it is our variant of that paper's method.

**Why it fails with interference.** It always believes the largest peak. A strong interferer can produce a higher peak than the
wanted signal, and the receiver then reads the interferer. In the results, "None" is this receiver alone and "Proposed" is the same receiver with
the masking stage in front.

### Terms used on this page

| Term | Meaning |
|---|---|
| Noise | Random background without structure |
| Interference | The signal of another device, which has a structure |
| dB | Ratio of powers: 10 dB is 10 times, 20 dB 100 times, 30 dB 1000 times |
| Tile | A small area of time and frequency, one cell of a spectrogram |
| Dechirping | Multiplying by the reversed chirp, which turns the wanted signal into constant tones |
| Preamble | Known chirps at the start of a packet |
| Packet | Preamble plus data |
| STFT | Short-time Fourier transform, which produces the tiles |

## Why existing fixes are not enough

LoRa shares its band with many other devices, and its own signal is weak, so a nearby transmitter easily covers it.

| Existing fix | Works on | Fails on |
|---|---|---|
| Notch: zero strong frequencies | Steady narrowband signals | Anything that hops, sweeps or bursts |
| Blanking: zero strong moments | Short pulses | Anything that is always on |
| Rebuild and subtract | Interferers with a known waveform | Unknown interferers |

Each fix suits one kind of interference, but a receiver does not know in advance which kind will arrive.

## Method

![Received power and the weights chosen by the receiver](figures/tiles.png)

Time runs to the right and frequency upwards. Top: received power, with the wanted LoRa signal as faint diagonals. Bottom: the weights the receiver chose by itself.
Blue tiles are ignored and white tiles are used. A chirp crosses many tiles, so it can still be recognised when some are missing.

```text
samples -> STFT with 8 tile shapes -> interference map per window
        -> keep the best window, weight, inverse STFT
        -> base receiver (two tones added in phase) -> z[h]
        -> correct each candidate for what is left on its path -> argmax
```

1. **Tiles.** STFTs with eight tile shapes, from fine in time to fine in frequency.
2. **Map.** The noise floor is estimated from the quiet tiles. Tiles far above it get a small weight. Thresholds rise with the signal power measured on the known preamble, so a strong packet does not mask itself.
3. **Window choice.** Keep the shape with the best estimate of signal kept over noise plus residual interference. "Do nothing" is a candidate.
4. **Path energy.** Candidate h crosses the map along its own line and keeps a share of its energy. Candidates are compared by the idea of the normalised matched filter.

**Why several tile shapes?** A steady tone is best isolated by tiles that are long in time and narrow in frequency, a short pulse by the opposite. A
poorly matched shape removes clean parts as well.

**Can it remove the wanted signal?** A very strong LoRa signal can look like interference. The receiver therefore measures its strength on the preamble
and tolerates that much. Without interference, very strong signals gave no error at all in 6000 symbols each at SF7 and SF9, at two levels.

<details>
<summary>The method in technical terms</summary>

- **Weights.** The interference in each tile is treated as Gaussian noise, and the weights follow the idea of maximum likelihood: the stronger the interference, the smaller the weight. Nothing is learned.
- **Tile shape.** Resolution in time and in frequency cannot both be fine. Several shapes are tried, and the one with the best estimate of signal over residual noise and interference is kept.
- **Division per candidate.** The idea of the normalised matched filter: it equalises the noise, which differs between candidates after masking.
- **Order.** Masking comes before dechirping, which would spread a narrow interferer over the band.

**Approximations.** Overlapping tiles are not independent, interference is not Gaussian, and its power comes from the same data. This is therefore not a strict
maximum-likelihood receiver. The formulas, thresholds and tile sizes are not published.

</details>

## Results

*"None" is the blue receiver alone: it adds the two tones in phase and does nothing about interference. "Proposed" is the same receiver with the
masking stage in front.*

### Interference level

![Symbol error rate against interference level, SF9](figures/ser_vs_interference.png)

**How to read it:** interference grows to the right. The vertical axis is the share of wrong symbols; 10⁻¹ is one in ten. Lower is better.

Some curves hide behind others: blanking lies on "no countermeasure" for the two narrowband cases, and the notch does for pulses and LoRa interferers.

Symbol error rate at SF9, interference 20 dB above in-band noise, SNR 2 dB above the interference-free 10 % point, 2000 symbols each:

| Interferer | None | Notch | Blanking | Subtract | **Proposed** | No interference |
|---|---|---|---|---|---|---|
| Steady tone | 87.0 % | 1.8 % | 87.0 % | – | **0.7 %** | 0.7 % |
| 488 bit/s narrowband, 50 ms hops | 94.1 % | 6.4 % | 94.1 % | – | **1.8 %** | 0.9 % |
| 50 kbit/s FSK, 4 ms bursts | 96.5 % | 73.6 % | 36.6 % | – | **21.2 %** | 0.7 % |
| 0.2 ms noise pulses, one per ms | 89.1 % | 89.0 % | **5.6 %** | – | 9.3 % | 0.8 % |
| LoRa, other SF | 92.5 % | 92.5 % | 92.5 % | 9.2 % | **3.8 %** | 0.7 % |
| LoRa, same SF | 99.9 % | 99.9 % | 99.9 % | – | 78.1 % | 1.1 % |

Against LoRa of another spreading factor the winner depends on the level (bold is best):

| Interference over noise | SF7 subtract / proposed | SF9 subtract / proposed | SF12 subtract / proposed |
|---|---|---|---|
| 0 dB | **1.1 %** / 3.3 % | **0.6 %** / 1.7 % | **0.0 %** / 0.6 % |
| 10 dB | **4.6 %** / 5.8 % | 2.3 % / **1.8 %** | **1.3 %** / 1.7 % |
| 20 dB | 17.2 % / **12.6 %** | 9.2 % / **3.8 %** | 11.7 % / **3.3 %** |
| 30 dB | **30.6 %** / 43.3 % | 24.6 % / **10.1 %** | 54.2 % / **4.4 %** |

The subtraction shown here is an upper limit, not a receiver: it is told the interferer's SF, and the number of segments with the fewest errors is picked for every packet by looking at the answer. That is why it can even dip just below the no-interference rate. SF12 has only 480 symbols per entry, so differences below about 1.5 points there mean little.

### Recordings of real devices

Here both sides come from real hardware. The wanted signal is the [two-packet SF12 recording published with NELoRa](https://github.com/hanqingguo/NELoRa-Sensys). The interferers are seven 868 MHz devices from the [rtl_433 test recordings](https://github.com/merbanan/rtl_433_tests).

![Symbol errors with real devices as interferers](figures/real_devices.png)

Symbol error rate at SF12, interference 20 dB above in-band noise, SNR 3 dB above the 10 % limit, 912 symbols each. Without interference every case is at or below 0.3 %.

| Interfering device | None | Notch | Blanking | **Proposed** |
|---|---|---|---|---|
| Temperature sensor (TFA 30.3196) | 92.8 % | 33.0 % | 56.2 % | **5.5 %** |
| Weather station (Bresser 5-in-1) | 89.6 % | 50.0 % | 28.8 % | **21.3 %** |
| Weather station (TFA Stratos) | 79.6 % | 7.9 % | 5.4 % | **1.2 %** |
| Garage door remote (Hormann) | 63.9 % | 7.1 % | 66.2 % | **2.7 %** |
| Temperature sensor (LaCrosse TX29) | 98.2 % | 36.5 % | 19.8 % | **6.9 %** |
| Motion detector (Olympia) | 90.5 % | 32.2 % | 37.4 % | **1.4 %** |
| Doorbell (Honeywell) | 86.7 % | 24.3 % | 11.4 % | **6.8 %** |

- **Fewest errors for all seven devices**, although the receiver is not told which device it faces.
- **At 10 dB** the garage remote is a tie with the notch (1.4 % against 1.3 %) and the other six still favour the proposal.
- **Hardest case:** the Bresser station, because its signal is about as wide as the LoRa channel and most tiles are affected.

With a simulated SF9 packet and the same real interferers, errors at 20 dB are 1.3 % to 32.0 %. The proposal has the fewest errors of the practical methods for every device there too, and beats the `ideal_time` reference.

**This is not a field test.** The signals were recorded separately and added in the computer. Bursts are repeated with random gaps so that the interferer is on about half of the time, far more than a real sensor. The LoRa recording is two packets from one device.

### Extra SNR needed

Extra SNR needed for 10 % symbol errors, relative to the interference-free limit (SF9, 20 dB interference, 3 dB grid, interpolated). Closer to zero is better; 10 dB means a ten times stronger signal is needed:

| Interferer | None | Best existing idea | **Proposed** |
|---|---|---|---|
| Steady tone | 15.6 dB | 0.2 dB (notch) | **0.1 dB** |
| Hopping narrowband | 16.2 dB | 1.6 dB (notch) | **0.3 dB** |
| FSK bursts | 17.5 dB | 13.2 dB (notch) | **3.9 dB** |
| Noise pulses | 10.3 dB | **1.1 dB** (blanking) | 1.6 dB |
| LoRa, other SF | 16.9 dB | 1.5 dB (subtract) | **0.7 dB** |

SF7 and SF12 follow the same pattern except where the table above shows otherwise; all numbers are in `results/results.json`.

### Comparison methods

They are our own short versions of published ideas, not the authors' code.

| Method | What it does | Why it is here |
|---|---|---|
| None | The blue receiver alone | Shows how large the problem is |
| Notch | Zeroes strong bins of a whole-packet FFT and their 50 neighbours on each side | Classic remedy for steady signals |
| Blanking | Zeroes moments above 3 times the quieter quarter of the packet | Classic remedy for pulses |
| Subtract | Dechirps with the interferer's slope, removes the strongest tone of each short segment, after [Zhang et al.](https://arxiv.org/abs/2204.06803) | The dedicated method for other-SF LoRa |
| `ideal_time` (results only) | Best time-only weights, given the true interference power; 9.4 dB for the FSK bursts | Stands in for methods that keep the clean moments of a symbol, such as [PSR](https://arxiv.org/abs/2109.03488), at their best |
| **Proposed** | Weakens the tiles with interference, reads with the blue receiver, and divides each candidate by what is left on its path | The subject of this page |

<details>
<summary>Predicting the loss without mitigation</summary>

After dechirping, a steady tone I times the noise spreads over all N bins with nearly equal magnitude. That is kinder than Gaussian noise, whose largest of 512 bins is about ln 512 ≈ 6 times its mean power.
A decision-level simulation at SF9 gives the extra SNR needed for 10 % errors:

| Interference | If it were Gaussian | Constant magnitude | Full receiver, steady tone |
|---|---|---|---|
| 10 dB | 10.4 dB | 7.5 dB | not in the table above |
| 20 dB | 20.0 dB | 15.7 dB | 15.6 dB |

**With the proposal,** a steady tone shares its tiles with the chirp only briefly. Masking removes between a few hundredths and a few thousandths of the band, which costs about 0.1 dB, as measured.

With 2000 symbols per condition, 95 % intervals are about ±0.4 points at 1 % and ±1.3 points at 10 % if errors were independent. Errors cluster per packet, so real intervals are wider. All methods see the same packets, which makes their order more reliable than single values.

</details>

## Are the results credible?

**Judgement: yes for the simulation and for the ranking, with the limits below.** `validate_rivals.py` repeats the conditions of three papers.

### 1. Does our interference hurt as much as published?

[A 2025 study of narrowband interference](https://arxiv.org/abs/2512.01088) gives formulas for the strongest interference that still causes no error in 10,000 symbols. We searched for the same limit with our own signals.

![Published limits as lines, our simulation as dots](figures/validation.png)

| Interference, SNR | SF7 paper / ours | SF9 paper / ours |
|---|---|---|
| Narrowband, 0 dB | 9.4 / 9.5 dB | 17.0 / 18.0 dB |
| Narrowband, 10 dB | 21.3 / 22.0 dB | 27.9 / 28.5 dB |
| White noise, 0 dB | 5.0 / 4.5 dB | 11.3 / 12.5 dB |
| White noise, 10 dB | 16.0 / 15.5 dB | 21.7 / 22.5 dB |

The closer the dots lie to the lines, the better the agreement.

**Credible.** All eight limits agree within 1.2 dB. We step in 0.5 dB, and a limit set by the first error in 10,000 varies from run to run. Our narrowband signal is 488 bit/s FSK, close to but not the same as the paper's 600 Hz GMSK.

### 2. Does the subtraction work as well as published?

We followed the steps of [Zhang et al.](https://arxiv.org/abs/2204.06803) literally, with ideal synchronisation: SF9 wanted, SF7 interfering.

| What the paper states | What we get |
|---|---|
| Interferer 20 dB stronger: a normal receiver stays above 50 % errors at every SNR from −20 to −10 dB | 86 % falling to 55 % |
| Subtraction with 16 segments restores reception | 0 errors in 2048 symbols from −12 dB up; without interference this happens from −12 dB up as well |
| Without noise, 8 segments (SF9 hit by SF7) and 64 segments (SF8 hit by SF10) give no errors, one segment does | 0 and 0 errors; with one segment 0.7 % and 30 % |

**Credible.** The main tables use a stronger version: it searches frequencies finely, tries segments down to four samples and is given the best split.

We could read the text but not exact values off the curves in the paper, so curve-by-curve agreement is unchecked. The paper stops at an interferer 25 dB stronger than the signal. Our SF9 case at 20 dB is about 34 dB stronger, so the remaining errors there do not contradict it. A receiver that fully decodes the interferer before subtracting could do better still; its limit is the "no interference" column.

### 3. Does keeping only the clean moments work as published?

[PSR](https://arxiv.org/abs/2109.03488) reports, at about −10 dB SNR, that recovery rarely fails with more than 40 % clean chips, often fails below 20 %, and is better at SF12 than SF10. Symbol errors in our version, with a wideband burst 20 dB above the noise:

| Clean share of the symbol | 10 % | 20 % | 40 % | 60 % | 80 % |
|---|---|---|---|---|---|
| SF10, clean part found by itself | 100 % | 100 % | 47 % | 13 % | 8 % |
| SF12, clean part found by itself | 99 % | 93 % | 9 % | 2 % | 1 % |
| SF10, told the clean part | 72 % | 29 % | 0 % | 0 % | 0 % |
| SF12, told the clean part | 42 % | 1 % | 0 % | 0 % | 0 % |

**The trend agrees, the finder does not fully.** SF12 behaves as published; at SF10 our version still fails too often at 40 %. The paper does not give its window lengths or stopping threshold, and we left out its division by window length because it made the search fail here. The main tables therefore do not use this version. They use `ideal_time`, which is told the interference, so the comparison does not depend on our weaker finder.

### 4. Notch and blanking

These have no single paper to match. We tuned both in their own favour on separate random packets. For a few real devices that fill most of the packet, another blanking setting is better (garage remote at 20 dB: 60.2 instead of 66.2 %). Switching settings only reorders near-ties of less than one point.

### 5. Is the proposal itself credible?

There is no paper to compare it with. Three things support it: it never beats the "no interference" reference by more than chance, it costs nothing without interference on strong signals, and it fails where theory says it must (same SF). What is missing is a test over the air.

## Limits

- **Same-SF collisions.** The two signals have the same shape. Use dedicated collision decoders (CIC, CoRa and others), which are not compared here.
- **Step 4 adds little.** With other-SF LoRa at 30 dB, SF9 errors drop from 13.0 % to 10.1 %; at SF7 there is no clear gain, elsewhere it is small, and it hurts in same-SF collisions. Nearly all of the improvement comes from steps 1–3.
- **Two interferers of different kinds.** Only one window is used per packet. A tone plus pulses, both at 20 dB, leaves 34.9 % errors.
- **Weak pulses.** Masking costs a little: 3.3 % instead of 2.8 % errors at SF7 and 0 dB.
- **Whole-packet processing.** Decisions come after the packet has ended.

<details>
<summary>What masking costs, and why step 4 adds little</summary>

If a share E of the chirp's path survives and the interference is removed completely, the SNR falls to E times its value:

```math
\mathrm{loss}=-10\log_{10}E\ \ [\mathrm{dB}]
```

That is 3 dB for half and 6 dB for a quarter. E stays near 1 for interference that fills only part of the band or of the time, and becomes small for
interference as wide and as long as the packet. Every candidate sweeps the whole band once, so a steady tone leaves all of them nearly the same share, and
dividing changes nothing. It matters only for interference confined in both time and frequency. In a same-SF collision the interferer lies
exactly on the path of a wrong candidate; masking it makes that share small, and the division then lifts its noise. We
believe this is why step 4 hurts there, but did not test it separately.

</details>

## What is new

Checked in December 2026 by web search and open papers. **At most, the combination may be new. Do not call it a first.**

Time-frequency excision and normalised matched filtering are both long established outside LoRa.

| Related LoRa work | Overlap | Difference | What we could read |
|---|---|---|---|
| [PSR](https://arxiv.org/abs/2109.03488), ICNP 2021 | Six STFT windows find clean chips | Keeps or drops moments, not frequencies; aimed at wideband interferers | Full text |
| [SLoRa](https://doi.org/10.1109/ICNP59255.2023.10355625), ICNP 2023; [SLoRa+](https://doi.org/10.1145/3767338) | Symbol recovery with confidence for soft decoding | Unknown whether tiles are weighted | **Abstract only** |
| [Frequency bin masking (CoWiL)](https://doi.org/10.1109/TMC.2026.3731306), IEEE TMC 2026 | A mask over frequency bins | Per the abstract: Wi-Fi at 2.4 GHz, mask built from the Wi-Fi preamble | **Abstract only** |
| [Noise-to-noise U-Net](https://doi.org/10.1109/jiot.2026.3746163), IEEE IoT-J 2026 | Decoder-agnostic clean-up in front of the receiver | Needs training | **Abstract only** |
| NELoRa, SenSys 2021; [LoRaSeek](https://www.cse.msu.edu/~caozc/papers/mobicom25-khang.pdf), MobiCom 2025 | Learned emphasis on the spectrogram; LoRaSeek also tests Zigbee interference | Need training | LoRaSeek in full; NELoRa from prior knowledge |
| [Inter-SF cancellation](https://arxiv.org/abs/2204.06803), 2022 | Finds the interferer's SF blindly | LoRa interferers only | Full text |
| [CoRa](https://arxiv.org/abs/2412.13930), 2024 | Low-complexity collision resistance | Same-SF LoRa | Full text |
| [US patent 11101843](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11101843) | Notch, kept only if the SINR improves | Frequency only, but the claims are broad and overlap cannot be ruled out | Claims |

We found no LoRa work combining (a) untrained, type-blind tile weights, (b) window choice by retained signal over residual power and (c) per-candidate normalisation by path energy. The abstract-only papers may contain parts of it and must be read before any submission. We currently have no access to them, so novelty remains unconfirmed. Patents were only searched briefly by keyword.

<details>
<summary>Prior work by form of the weight</summary>

| Form | Examples | Weak against |
|---|---|---|
| w(f) | Notch, frequency masks | Interference that moves in frequency |
| w(t) | Blanking, PSR | Continuous interference |
| w(t, f) | **This proposal**, neural masks | Interference in the same tiles as the signal |
| r − ĵ | Cancellation | Unknown waveforms, errors in the estimate |
| Division per candidate | **Step 4**, normalised matched filter | No gain when all candidates keep the same share |

w(f) and w(t) are special cases of w(t, f). Masking also removes the wanted signal in a tile, while accurate subtraction keeps it. This fits subtraction winning at 0 to 10 dB and masking at higher levels, because the residue of a subtraction grows with the interferer.
Pulses are still handled slightly better by blanking, probably because of errors in the thresholds and in the score that picks the shape. Whether learned masks cope better with unknown interference was not compared.
What might be new is only combining rows 3 and 5 for LoRa without training.

</details>

## Implementation cost

What the method would need on a chip. Analytic counts, not measurements. Divisions and additions are not counted.

| Receiver (input at 2 x BW) | SF | Real mult. per sample | Signal and map memory, whole packet (KiB) |
|---|---|---|---|
| Base receiver, no masking | 7 | 31 | 3 |
| All 8 tile shapes | 7 | 1130 | 49 |
| 3 tile shapes | 7 | 483 | 49 |
| Base receiver, no masking | 12 | 41 | 94 |
| All 8 tile shapes | 12 | 1140 | 1573 |
| 3 tile shapes | 12 | 493 | 1573 |

- **Multiplications:** about 280 million per second with all shapes, a job for a mains-powered gateway, not a battery device.
- **Three shapes** cost less than half. Pulses at 10 dB suffer most (4.6 % to 9.2 % errors); LoRa of another SF at 30 dB goes from 10.2 % to 12.1 %, and the steady tone does not change.
- **Latency:** at least the packet length, about 0.03 s at SF7 and 1 s at SF12 for 20 symbols.

### Coarser arithmetic

Symbol error rate at SF9 with samples, tiles and weights rounded (FFT internals stay in floating point):

| Interferer (level) | Float | 12 bits | 10 bits | 8 bits |
|---|---|---|---|---|
| Tone (20 dB) | 0.4 % | 0.6 % | 0.5 % | 1.0 % |
| Tone (30 dB) | 0.9 % | 0.8 % | 0.7 % | **95.7 %** |
| Hopping narrowband (30 dB) | 3.0 % | 2.6 % | 2.8 % | **94.5 %** |
| LoRa, other SF (30 dB) | 10.2 % | 8.3 % | 8.1 % | 8.8 % |

Ten bits suffice. With 8 bits a 30 dB narrowband interferer pushes the wanted signal below the quantisation step.

<details>
<summary>Why 8 bits fail suddenly</summary>

The likely cause is the rounding of tiles, not of the input. The scale follows the largest tile. For a tone 30 dB
above the noise, the standard deviation of noise-only tiles (per rail) is then

| Window | 8 bits | 10 bits | 12 bits |
|---|---|---|---|
| Short | 0.62 LSB | 2.5 LSB | 9.9 LSB |
| Medium | 0.32 LSB | 1.3 LSB | 5.0 LSB |
| Long | 0.17 LSB | 0.67 LSB | 2.7 LSB |

(Computed for a tone plus white noise.) Longer windows isolate the tone better but need more dynamic range. At 8 bits the noise,
and the LoRa signal below it, mostly round to zero. At 20 dB the tone has about a third of that amplitude, so 8 bits just suffice. Interference from another SF is not concentrated in one tile, so it survives 8 bits. Possible remedies are an
exponent per tile (floating point) or a filter that removes the strongest tone first.

</details>

## Where it might help

These are expectations, not tests.

| Situation | Fit | Reason |
|---|---|---|
| Dense LoRa areas with strong nearby devices on other SFs | Good | They cover distant devices, and masking separates them |
| Bands shared with narrowband meters or FSK devices | Good | Their signals occupy few tiles |
| Near motors and switching power supplies | Depends | Simple blanking may already be enough |
| Collisions of LoRa with the same SF | Poor | Same shape as the wanted signal |
| Battery-powered receivers | Poor | Too many multiplications |

## Files

| File | What it does | 日本語 |
|---|---|---|
| `interferers.py` | Interference waveforms | じゃまな電波を作る |
| `baselines.py` | Comparison methods | 比べる相手の方法 |
| `validate_rivals.py` | Checks simulation and comparison methods against three papers | 論文の結果と合うかを確かめる |
| `results/results.json` | Measured error rates | 実験の結果 |
| `results/recordings.json` | Error rates with real recordings | 本物の記録で試した結果 |
| `results/validation.json` | Results of that check | 論文と比べた結果 |
| `figures/`, `figures/ja/` | Figures in English and Japanese | グラフ |

## Run it

The proposal itself cannot be run. After `pip install -e ".[dev]"` in the repository root:

```sh
cd proposals/lora-path-mask
python validate_rivals.py  # checks against published results, about 1 minute on 4 cores
```

The recordings come from [NELoRa-Sensys](https://github.com/hanqingguo/NELoRa-Sensys) and
[rtl_433_tests](https://github.com/merbanan/rtl_433_tests). We found no licence in either repository, so **no recording is included here**, only the error rates measured with them.

## Simulation assumptions

BW 125 kHz, 250 kS/s, 20 payload symbols, clock error up to ±10 ppm, uncoded symbol errors. Noise is white over the sampled band, and interferers are centred inside the LoRa channel. The other-SF interferer is two SFs higher (lower at SF12). The packet position is known to within two chips. Levels are the interferer's power while it is on.

This is a personal project, not affiliated with any employer or with the authors of the papers cited.
