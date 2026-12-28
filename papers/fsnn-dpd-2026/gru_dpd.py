"""MP-DPD (Wu et al., IMS 2024): a 502-weight GRU predistorter with integer arithmetic.

It writes results/gru_seed<N>.json, which the
rest of the comparison reads. The GRU is trained through OpenDPD's frozen amplifier model
(direct learning), as in MP-DPD, but with a shorter schedule than OpenDPD's Arena; the
32-bit row is therefore compared with the Arena's published GRU numbers.

    python gru_dpd.py --seed 0

日本語
------
比べる相手、TU DelftのMP-DPDを作るファイルです。アンプのまね役とものさしは、OpenDPDの
ものを使います。結果は results/gru_seed<番号>.json に保存され、ほかのファイルはそれを読みます。

GRUは「前のことを少し覚えておくAI」です。MP-DPDは、係数と途中の値を整数に丸めながら
練習させます。先に粗い目盛りに慣れさせるので、整数にしても成績が落ちにくくなります。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dpdtk import bench

HERE = Path(__file__).parent


def round_ste(v, bits, top):
    """Round to bits over [-top, top] with a straight-through gradient.

    日本語: 丸めるが、練習のときの「どちらへ直すか」は丸めていないものとして計算する。
    """
    if bits >= 32:
        return v
    step = top / 2 ** (bits - 1)
    hard = torch.clamp(torch.round(v / step), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * step
    return v + (hard - v).detach()


def power_of_two(v):
    """Smallest power of two that covers v. / vが入るいちばん小さい2の何乗か"""
    return 2.0 ** torch.ceil(torch.log2(v.detach().abs().max().clamp_min(1e-9)))


class GRU(nn.Module):
    """Inputs I, Q, |x|, |x|^3; hidden size 10; 502 weights as in MP-DPD's Table I."""

    def __init__(self, hidden=10, bits=32):
        super().__init__()
        self.hidden, self.bits = hidden, bits
        self.ih = nn.Linear(4, 3 * hidden)
        self.hh = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, 2)
        for layer in (self.ih, self.out):
            nn.init.xavier_uniform_(layer.weight)
        for i in range(3):
            nn.init.orthogonal_(self.hh.weight.data[i * hidden: (i + 1) * hidden])
        for layer in (self.ih, self.hh, self.out):
            nn.init.zeros_(layer.bias)
        # PyTorch's own GRU computes the same thing faster; a list hides it from the weight count.
        # 32ビットのときは、同じ計算をする速い部品を使う
        self.fast = [nn.GRU(4, hidden, batch_first=True)]

    def forward(self, x):
        a = torch.sqrt((x**2).sum(-1, keepdim=True) + 1e-12)
        q = lambda v, top=1.0: round_ste(v, self.bits, top)
        if self.bits >= 32:
            same = {"weight_ih_l0": self.ih.weight, "bias_ih_l0": self.ih.bias,
                    "weight_hh_l0": self.hh.weight, "bias_hh_l0": self.hh.bias}
            states, h = torch.func.functional_call(self.fast[0], same, (torch.cat([x, a, a**3], -1),))
            return self.out(states), h
        w = {n: q(p, power_of_two(p)) for n, p in self.named_parameters()}
        feats = q(torch.cat([x, a, a**3], -1))
        r_in, z_in, n_in = torch.split(nn.functional.linear(feats, w["ih.weight"], w["ih.bias"]), self.hidden, -1)
        h = x.new_zeros(x.shape[0], self.hidden)
        states = []
        for t in range(x.shape[1]):
            r_h, z_h, n_h = torch.split(nn.functional.linear(h, w["hh.weight"], w["hh.bias"]), self.hidden, -1)
            r, z = q(torch.sigmoid(r_in[:, t] + r_h)), q(torch.sigmoid(z_in[:, t] + z_h))
            new = q(torch.tanh(n_in[:, t] + r * n_h))
            h = q((1 - z) * new + z * h)
            states.append(h)
        y = nn.functional.linear(torch.stack(states, 1), w["out.weight"], w["out.bias"])
        return q(y, 2.0), h


def predistort(model, z):
    """Run over a whole record, 200-sample windows, middle 100 kept (as in OpenDPD).

    日本語: 200点ずつの窓で計算し、まん中の100点だけを使う。
    """
    n = len(z)
    x = torch.cat([torch.zeros(50, 2), torch.tensor(bench.pairs(z)), torch.zeros(250, 2)])
    windows = x.unfold(0, 200, 100).transpose(1, 2)
    with torch.no_grad():
        y = model(windows)[0][:, 50:150].reshape(-1, 2)[:n].double().numpy()
    return y[:, 0] + 1j * y[:, 1]


def run(bits, seed, epochs, start=None, rate=5e-3, share=1.0):
    """Train one GRU and score it on the test part. / 1つ育てて、本番用で測る"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    from opendpd.core.arena_engine import limit_tensor

    test_bed = bench.load("apa200")
    plant = test_bed.condition.teacher
    model = GRU(bits=bits)
    if start is not None:
        model.load_state_dict(start)
    x = torch.tensor(bench.pairs(test_bed.x["train"]))
    begin = np.arange(len(x) - 199)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    used = int(share * len(begin))
    total = epochs * int(np.ceil(used / 64))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total, eta_min=1e-4)

    best = (np.inf, None)
    for epoch in range(epochs):
        order = rng.permutation(begin)[:used]
        for i in range(0, len(order), 64):
            w = x[torch.tensor(order[i:i + 64])[:, None] + torch.arange(200)]
            y = plant(limit_tensor(model(w)[0], test_bed.peak))
            loss = ((y - float(test_bed.gain) * w)[:, 50:150] ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 200)
            optimizer.step()
            schedule.step()
        # The Arena's EVM needs a longer record than the validation part, so use NMSE. / 調整用はNMSEで選ぶ
        cut = slice(200, -200)
        now = bench.nmse(test_bed.amplify(predistort(model, test_bed.x["val"]))[cut], test_bed.gain * test_bed.x["val"][cut])
        if now < best[0]:
            best = (now, {k: v.clone() for k, v in model.state_dict().items()})
        print(bits, seed, epoch, round(now, 2), flush=True)
    model.load_state_dict(best[1])
    return {"bits": bits, "seed": seed, "val_nmse": best[0],
            **test_bed.score(predistort(model, test_bed.x["test"]))}, best[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--tune", type=int, default=6, help="epochs per integer version / 整数版の練習回数")
    args = parser.parse_args()
    rows, weights = [], None
    row, weights = run(32, args.seed, args.epochs)
    rows.append(row)
    for bits in (16, 12, 10, 8):
        row, _ = run(bits, args.seed, args.tune, start=weights, rate=1e-3, share=0.25)
        rows.append(row)
    bench.save_json(HERE / "results" / f"gru_seed{args.seed}.json", rows)
    print(json.dumps(rows, indent=1))
