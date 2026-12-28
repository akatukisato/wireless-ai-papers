"""NELoRa (SenSys 2021), a neural LoRa demodulator, next to the receivers compared here.

    python nelora.py published NELoRa-Sensys   numbers the authors released (no PyTorch)
    python nelora.py train                     train a network and test it on our packets

"published" reads the SF7 results stored in https://github.com/hanqingguo/NELoRa-Sensys.
Their SNR is measured over the full 1 MHz, so 9 dB is added to get the in-band SNR.

"train" needs PyTorch and preferably a GPU. The network is written from the papers'
description (spectrogram, denoising mask from CNN and LSTM, CNN classifier); the authors'
code has no licence and was not used. Training symbols are simulated on the fly.
Test packets, synchroniser and noise are the same for every receiver.

日本語: AIを使う受信機「NELoRa」と比べるファイルです。
published: NELoRaの研究者が公開している結果の数字を読み、同じものさしに直します。
train: PyTorchというAIの道具を使って、AIを自分で育ててから、ほかの方法と同じ電波で
比べます。時間がかかるので、GPU（AIの計算が速い部品）のあるパソコン向けです。
AIの形は論文の説明をもとに、新しく実装したものです。先生役の答え付きの電波は、
コンピュータの中でその場で作ります。
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from compare import METHODS, crossing, decode, draw_jump, setup
from dera import uc
from loratk.phy import Impairments, LoRaParams, awgn, base_chirp_cycles, modulate
from loratk.theory import noncoherent_ser, snr_at_ser

HERE = Path(__file__).parent
FULL_BAND = 10 * np.log10(8)  # in-band minus full-band SNR at 1 MHz / 125 kHz。2つの測り方の差


def published(folder):
    """Error rates released by the NELoRa authors for SF7. / 日本語: 公開された結果を読みます。"""
    from scipy.io import loadmat

    base = Path(folder) / "neural_enhanced_demodulation" / "matlab" / "evaluation"
    out = {"source": "https://github.com/hanqingguo/NELoRa-Sensys (results of the authors, SF7, real signals)"}
    for name, file, first in (("nelora", "sf7_v1_7_125000", -25), ("dechirp", "baseline_error_matrix_7_125000", -30)):
        ser = 1 - loadmat(base / f"{file}.mat")["error_matrix"].ravel()
        keep = np.isfinite(ser)
        snr = (first + np.arange(ser.size))[keep] + FULL_BAND
        out[name] = {"snr_db": snr.round(3).tolist(), "ser": ser[keep].round(5).tolist(),
                     "ser_threshold": crossing(snr, ser[keep], 0.1)}
    out["bound_threshold"] = float(snr_at_ser(7))
    return out


def symbol_batch(torch, p, count, snr_range, device):
    """Random dechirpable symbols: noisy, clean, label. / 日本語: 練習問題と答えを作ります。

    Leftover offsets have the size that the synchroniser leaves behind, and the phase
    jump is random because the network cannot know it.
    直しきれなかった小さなずれと、でたらめな波のタイミングも入れて、本番に近づけます。
    """
    n = p.n
    k = torch.arange(n * p.osr, device=device) / p.osr
    h = torch.randint(0, n, (count,), device=device)
    tau, cfo = 0.05 * torch.randn(2, count, 1, device=device)
    phase, jump = torch.rand(2, count, 1, device=device)
    v = k - tau
    late = v >= n - h[:, None]
    cycles = base_chirp_cycles(v, n) + h[:, None] * v / n - late * (v - n + h[:, None]) + cfo * k / n + phase + late * jump
    clean = torch.exp(2j * np.pi * cycles)
    snr = snr_range[0] + (snr_range[1] - snr_range[0]) * torch.rand(count, 1, device=device)
    noise = torch.randn(count, k.numel(), dtype=torch.cfloat, device=device) * torch.sqrt(p.osr * 10 ** (-snr / 10))
    return clean + noise, clean, h


def build_network(torch, p):
    """Denoising mask followed by a classifier. / 日本語: 雑音を消すAIと、数字を当てるAI。"""
    nn = torch.nn
    window, hop, size = p.n // 2, p.n // 8, p.n * p.osr
    frames = size // hop + 1

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            layers, channels = [], 2
            for kernel, dilation in (((1, 7), (1, 1)), ((7, 1), (1, 1)), *(((5, 5), (1, 2**i)) for i in range(5))):
                pad = tuple(d * (a - 1) // 2 for a, d in zip(kernel, dilation))
                layers += [nn.Conv2d(channels, 64, kernel, padding=pad, dilation=dilation), nn.BatchNorm2d(64), nn.ReLU()]
                channels = 64
            self.cnn = nn.Sequential(*layers, nn.Conv2d(64, 8, 1), nn.BatchNorm2d(8), nn.ReLU())
            self.lstm = nn.LSTM(8 * p.n, 400, batch_first=True, bidirectional=True)
            self.mask = nn.Sequential(nn.ReLU(), nn.Linear(800, 600), nn.ReLU(), nn.Linear(600, 2 * p.n), nn.Sigmoid())
            self.features = nn.Sequential(nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
            flat = self.features(torch.zeros(1, 2, frames, p.n)).shape[1]
            self.classify = nn.Sequential(nn.Linear(flat, 4 * p.n), nn.ReLU(), nn.Dropout(0.5),
                                          nn.Linear(4 * p.n, 2 * p.n), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2 * p.n, p.n))
            self.register_buffer("window", torch.hann_window(window))

        def picture(self, x):
            """Spectrogram inside the LoRa band, scaled to 1: [batch, 2, time, frequency].

            日本語: 信号を「時間と高さの絵」に変えます。使う幅の外側は切り取ります。
            """
            s = torch.stft(x, size, hop, window, self.window, pad_mode="constant", return_complex=True, onesided=False)
            s = torch.cat([s[:, -p.n // 2 :], s[:, : p.n // 2]], 1).transpose(1, 2)
            s = s / s.abs().amax((1, 2), keepdim=True)
            return torch.stack([s.real, s.imag], 1)

        def forward(self, x):
            picture = self.picture(x)
            y = self.cnn(picture).transpose(1, 2).flatten(2)
            mask = self.mask(self.lstm(y)[0]).unflatten(2, (2, p.n)).transpose(1, 2)
            denoised = picture * mask
            return denoised, self.classify(self.features(denoised))

    return Network()


def symbols_of(r, p, sync, guard=4):
    """Payload symbols at the full rate, with CFO and timing corrected as well as measured.

    日本語: 測ったずれを直して、データのチャープを1本ずつ切り出します。
    """
    t = np.arange(r.size) / p.osr - guard
    r = r * np.exp(-2j * np.pi * sync.cfo_bins * t / p.n)
    starts = p.payload_start + np.arange(p.n_payload) * p.n
    w = uc._windows(r, starts + sync.shift, p, p.osr, guard)
    # Fractional delay in the frequency domain. / 1サンプルより細かい時刻のずれを直す
    f = np.fft.fftfreq(w.shape[1], 1 / p.osr)
    return np.fft.ifft(np.fft.fft(w) * np.exp(2j * np.pi * f * sync.tau(starts + p.n / 2)[:, None]))


def train(args):
    """Train, then test on whole packets. / 日本語: AIを育ててから、パケットを読ませます。"""
    import torch

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count())  # compare.py limits NumPy to one thread / AIの計算では全部の頭脳を使う
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    p = LoRaParams(sync_word=(8, 16), **setup(args.sf))
    limit = snr_at_ser(args.sf)
    net = build_network(torch, p).to(device)
    optimiser = torch.optim.Adam(net.parameters(), 2e-4 if args.iterations > 2000 else 1e-3, (0.5, 0.999))
    for step in range(1, args.iterations + 1):
        noisy, clean, label = symbol_batch(torch, p, args.batch, (limit - 2, limit + 14), device)
        denoised, guess = net(noisy)
        with torch.no_grad():
            target = net.picture(clean)
        loss = 128 * torch.nn.functional.mse_loss(denoised, target) + torch.nn.functional.cross_entropy(guess, label)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % max(1, args.iterations // 20) == 0:
            print(f"{step}/{args.iterations} loss {loss.item():.3f}", flush=True)

    net.eval()
    snrs = limit + np.arange(-1, 8.1, 0.5)
    names = ("nelora", *METHODS)
    errors = {m: np.zeros(snrs.size) for m in names}
    for i, snr in enumerate(snrs):
        for c in range(args.packets):
            rng = np.random.default_rng([args.seed, i, c])
            imp = Impairments(rng.uniform(-2, 2), rng.uniform(-10, 10), draw_jump(args.jump, p, rng), carry_jump=True)
            truth = rng.integers(0, p.n, p.n_payload)
            r = awgn(modulate(truth, p, imp), snr, p, rng)
            out = decode(r, p)
            with torch.no_grad():
                w = torch.tensor(symbols_of(r, p, uc.synchronize(r, p)), dtype=torch.cfloat, device=device)
                out["nelora"] = net(w)[1].argmax(1).cpu().numpy()
            for m in names:
                errors[m][i] += np.mean(out[m] != truth) / args.packets
    return {
        "sf": args.sf, "jump": args.jump, "iterations": args.iterations, "batch": args.batch, "packets": args.packets,
        "snr_db": snrs.tolist(), "bound": [float(noncoherent_ser(s, args.sf)) for s in snrs],
        "ser": {m: e.round(6).tolist() for m, e in errors.items()},
        "ser_threshold": {m: crossing(snrs, e, 0.1) for m, e in errors.items()},
    }


def main():
    """Command line. / 日本語: 命令を読んで、どちらかを行います。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("published", help="read released results / 公開された結果を読む")
    a.add_argument("folder", help="clone of NELoRa-Sensys / コピーしたフォルダ")
    b = sub.add_parser("train", help="train and test / AIを育てて比べる")
    b.add_argument("--sf", type=int, default=7, choices=(7, 8, 9, 10))
    b.add_argument("--jump", default="none", choices=("none", "constant", "random"), help="transmitter / 送る機械の種類")
    b.add_argument("--iterations", type=int, default=100000, help="training steps / 練習の回数")
    b.add_argument("--batch", type=int, default=64, help="symbols per step / 1回に解く問題の数")
    b.add_argument("--packets", type=int, default=100, help="test packets per SNR / 本番のパケット数")
    b.add_argument("--seed", type=int, default=0)
    for q in (a, b):
        q.add_argument("--out", type=Path, help="output file / 結果のファイル")
    args = ap.parse_args()
    result = published(args.folder) if args.command == "published" else train(args)
    path = args.out or HERE / "results" / f"nelora_{args.command}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    if args.command == "published":
        print({k: v["ser_threshold"] for k, v in result.items() if isinstance(v, dict)})
    else:
        print("limit", round(float(snr_at_ser(args.sf)), 2), result["ser_threshold"])


if __name__ == "__main__":
    main()
