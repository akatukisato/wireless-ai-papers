"""A small tanh network and its training by Levenberg-Marquardt, in plain NumPy.

The paper trains with stochastic gradient descent in MATLAB. Networks here have at most
about 1000 weights, so the second-order method below is faster and needs no GPU. All
networks share it, which keeps the comparison between them fair.

日本語
------
小さなニューラルネット（AI）と、その育て方のファイルです。

練習問題を解かせ、間違いが小さくなる向きに係数を少しずつ直します。論文は「確率的勾配
降下法」、ここでは「レーベンバーグ・マーカート法」という別の育て方を使います。
小さいAIなら、GPUのないパソコンでも速く育てられます。比べるAIは全部、同じ育て方です。
"""

import numpy as np


class Net:
    """inputs -> tanh layers -> linear outputs. / 入力→tanhの層→出力"""

    def __init__(self, sizes, seed):
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.w = [np.vstack([rng.normal(size=(a, b)) / np.sqrt(a), rng.normal(size=(1, b)) * 0.3])
                  for a, b in zip(sizes, sizes[1:])]
        self.w[-1] *= 0.01  # start close to "change nothing" / 「何も直さない」から始める

    @property
    def parameters(self):
        return sum(w.size for w in self.w)

    def layers(self, v):
        """Inputs of every layer, with the constant 1 appended. / 各層に入る値"""
        out = []
        for i, w in enumerate(self.w):
            v = np.hstack([v, np.ones((len(v), 1), v.dtype)])
            out.append(v)
            v = v @ w.astype(v.dtype)
            if i < len(self.w) - 1:
                v = np.tanh(v)
        return out, v

    def __call__(self, v):
        return self.layers(v)[1]

    def quantized(self, v, quant, ranges):
        """Same network on integers. ranges[i] holds the largest value of each input of layer i.

        Scaling every input separately costs nothing: the factors are absorbed by the weights.
        日本語: 同じ計算を整数で行う。目盛りの大きさは、練習のときの最大値から、入力ごとに
        決める。目盛りの倍率は、先に係数へ掛けておけるので、計算は増えない。
        """
        for i, w in enumerate(self.w):
            scaled = np.hstack([quant.signal(v / ranges[i]), np.ones((len(v), 1))])
            v = scaled @ quant(w * np.append(ranges[i], 1.0)[:, None])
            if i < len(self.w) - 1:
                v = np.tanh(v)
        return quant(v, ranges[-1])

    def normal_equations(self, v, target, mix):
        """J'J, J'e and the squared error for output = sum_o mix[:, :, o] * net_o.

        日本語: どの係数をどちらへ直すとよいかを、全部の練習問題から集める。
        """
        inputs, out = self.layers(v)
        out = out if mix is None else np.einsum("nco,no->nc", mix, out)
        error = target - out
        jtj, jte = 0.0, 0.0
        for c in range(target.shape[1]):
            if mix is None:
                sense = np.zeros((len(v), self.sizes[-1]), v.dtype)
                sense[:, c] = 1
            else:
                sense = mix[:, c]
            blocks = []
            for i in reversed(range(len(self.w))):
                blocks.append((inputs[i][:, :, None] * sense[:, None, :]).reshape(len(v), -1))
                if i:
                    sense = (sense @ self.w[i][:-1].T.astype(v.dtype)) * (1 - inputs[i][:, :-1] ** 2)
            jac = np.hstack(blocks[::-1])
            jtj = jtj + (jac.T @ jac).astype(float)
            jte = jte + (jac.T @ error[:, c]).astype(float)
        return jtj, jte, float(np.sum(error.astype(float) ** 2))

    def _batches(self, n, size=8192):
        return [slice(i, i + size) for i in range(0, n, size)]

    def error(self, v, target, mix):
        out = self(v)
        out = out if mix is None else np.einsum("nco,no->nc", mix, out)
        return float(np.sum((target - out).astype(float) ** 2))

    def step(self, delta):
        parts = np.split(delta, np.cumsum([w.size for w in self.w])[:-1])
        return [w + d.reshape(w.shape) for w, d in zip(self.w, parts)]


def train(net, v, target, mix, check, steps=80, patience=12, decay=1e-6):
    """Improve net on (v, target); keep the weights that do best on `check`.

    check = (v, target, mix) of the validation part. `decay` is a small penalty on large
    weights: without it huge weights cancel each other, which integers cannot represent.
    日本語: 練習用で育て、調整用でいちばん成績が良かったときの係数を残す。
    decay は「係数を大きくしすぎない」ための罰。これがないと、とても大きな係数どうしが
    打ち消し合うようになり、整数にしたときに大きく崩れる。
    """
    v, target = v.astype(np.float32), target.astype(np.float32)
    mix = None if mix is None else mix.astype(np.float32)
    check = tuple(None if a is None else a.astype(np.float32) for a in check)
    part = lambda s: (v[s], target[s], None if mix is None else mix[s])
    damping, best, wait = 1e-2, (net.error(*check), net.w), 0
    pull = decay * target.size
    flat = lambda: np.concatenate([w.ravel() for w in net.w])
    for _ in range(steps):
        sums = [net.normal_equations(*part(s)) for s in net._batches(len(v))]
        jtj, jte, before = (sum(p) for p in zip(*sums))
        jtj, jte = jtj + pull * np.eye(len(jte)), jte - pull * flat()
        before += pull * np.sum(flat() ** 2)
        accepted = False
        for _ in range(8):
            ridge = damping * np.diag(jtj) + 1e-9 * np.trace(jtj) / len(jtj)
            old, net.w = net.w, net.step(np.linalg.solve(jtj + np.diag(ridge), jte))
            if net.error(v, target, mix) + pull * np.sum(flat() ** 2) < before:
                damping, accepted = max(damping / 5, 1e-9), True
                break
            net.w, damping = old, damping * 4
        if not accepted:
            break
        now = net.error(*check)
        if now < best[0] * (1 - 1e-4):
            best, wait = (now, net.w), 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.w = best[1]
    return net
