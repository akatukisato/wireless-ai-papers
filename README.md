# Wireless AI paper implementations

English | [日本語](README.ja.md)

> **日本語：** 無線とAIの新しい論文を、プログラムを作って確かめる場所です。やさしい説明は[日本語版](README.ja.md)にあります。

Open, runnable reproductions of recent papers on wireless signal processing,
semiconductor-aware system simulation and machine learning. Each paper has its
own folder with the source, the comparison against the paper, whether the results are plausible and why, and
what the method would cost on real hardware (multiplications, memory, latency,
fixed-point loss). Everything runs with free tools.

**What each guide contains**

- The idea, with the terms and methods explained on the page itself, so that each page can be read alone.
- What existing methods lack, what is compared and why.
- The results, how they compare with the paper, and whether they are plausible. What is not known is marked as unknown.
- The cost on a small chip, where the method could be used and where not.

Lines marked with a triangle open further detail, such as formulas and conditions. The pages can be read without them.

| Paper | Topic | Folder |
|---|---|---|
| UniChirp, IEEE SECON 2026 | LoRa demodulation at very low SNR. A chirp splits into two tones; the receiver predicts their phase offset and adds them in phase | [papers/unichirp-secon2026](papers/unichirp-secon2026) |
| DeRa, ACM MobiCom 2026 | Phase-coherent LoRa decoding that computes the offset between the two tones from the arrival time. Compared with our variant of UniChirp, which measures it on the preamble ("blue"), and with NELoRa, a neural receiver that removes noise | [papers/dera-mobicom2026](papers/dera-mobicom2026) |
| Low Complexity NN DPD through Feature Selection, arXiv 2607.15441 (2026) | Digital predistortion (DPD): distorting a signal in advance so that the power amplifier's own distortion cancels. A small network gets only the most useful inputs. Compared with GMP, PNN and MP-DPD | [papers/fsnn-dpd-2026](papers/fsnn-dpd-2026) |

## Our own proposals

Ideas that go beyond the papers. Each README lists related work and what could not be checked. **Only the ideas and results are given; the core code is [not published](#what-is-not-published).**

| Proposal | Topic | Folder |
|---|---|---|
| Noise-shaped low-bit DPD | Computes DPD with coarse 8-bit numbers and moves the rounding noise out of the adjacent channels; built on OpenDPD | [proposals/dpd-noise-shaping](proposals/dpd-noise-shaping) |
| Blind interference masking | LoRa reception under interference of unknown type. Splits the signal into tiles of time and frequency and weakens those with interference | [proposals/lora-path-mask](proposals/lora-path-mask) |

## Ready for devices

The predistorter that did well for few operations, a polynomial with only the most useful terms ("sparse GMP"), in forms that are easy to build in.

| Port | Topic | Folder |
|---|---|---|
| Integer-only DPD in C99 | Sparse GMP predistorter without floating point, small and easy to port, bit-exact with its Python reference | [ports/gmp-dpd-c](ports/gmp-dpd-c) |
| GNU Radio DPD block | The same predistorter as a block for GNU Radio 3.10, with a demo flowgraph | [ports/gmp-dpd-gnuradio](ports/gmp-dpd-gnuradio) |
| Sionna DPD blocks | Amplifier models from recordings and the same predistorter as Sionna 2 blocks, tested in a coded OFDM link | [ports/gmp-dpd-sionna](ports/gmp-dpd-sionna) |

## What is not published

Part of the code is not published:

- The core of our two proposals (noise-shaped DPD and the interference-robust LoRa receiver) and the scripts
  that evaluate them. Their results are shown for reference and cannot be reproduced from this repository alone.
- The code of the PNN and FSNN networks of the DPD paper, because a component they use is patented. Results
  measured with them are kept.

Everything else here can be run as is.

## Files

| File | What it does | 日本語 |
|---|---|---|
| `README.md`, `README.ja.md` | Guides in English and Japanese | 全体の説明書 |
| `papers/<name>/` | One paper each: README, code, tests, results and figures | 論文ごとのフォルダ |
| `proposals/<name>/` | One proposal each: idea, results and comparison methods | 新しい方法の提案ごとのフォルダ |
| `ports/<name>/` | Versions for real devices | 機械に組み込みやすい形 |
| `src/loratk/__init__.py` | Marks the folder as a package | 共通の部品の箱を示す目印 |
| `src/loratk/phy.py` | LoRa waveform, impairments and noise | 電波を作り、ずれと雑音を混ぜる |
| `src/loratk/theory.py` | Theoretical limit | 理論の限界を計算する |
| `src/loratk/fixedpoint.py` | Fixed-point arithmetic models | 小さなチップの粗い計算をまねする |
| `src/dpdtk/` | Predistortion add-on for OpenDPD, described in the [DPD README](papers/fsnn-dpd-2026#files) | OpenDPDに足すDPDの部品 |
| `pyproject.toml` | Package settings and dependencies | 必要な部品などの設定 |
| `.github/workflows/test.yml` | Runs the tests on GitHub | GitHubで自動の答え合わせをする設定 |
| `.github/workflows/windows.yml` | Tests the GNU Radio block on Windows | Windowsでも確かめる設定 |
| `.gitignore` | Files Git should not store | 保存しないファイルの一覧 |
| `LICENSE` | Licence text, kept in the original | 使うときのルール（原文のまま） |
| `NOTICE` | Sources and their licences | もとにした論文やデータと、そのルール |

Comments in the code are in English and Japanese.

## Setup

```sh
pip install -e ".[dev]"        # LoRa
pip install -e ".[dev,dpd]"    # adds OpenDPD and PyTorch for the DPD work
pytest
```

Python 3.10 or later; 3.11 for DPD. The second install is large. If the last line of `pytest` says `passed`, everything works.

## About

This is a personal project. It is not affiliated with, or endorsed by, any
employer or organisation, or by the authors of the papers. It uses public
information only. Questions are welcome as GitHub issues, so that answers stay
public.

Licensed under [Apache-2.0](LICENSE); sources are listed in [NOTICE](NOTICE). The licence covers this code. It does not
cover third-party patents on the methods or on LoRa modulation itself.
