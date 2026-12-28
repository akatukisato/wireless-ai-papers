"""One benchmark for every predistorter, built from OpenDPD's parts.

- apa200: OpenDPD's DPD Arena condition. Scores are comparable with its published table
- dpa160: OpenDPD's second usable recording. The Arena does not cover it, so its amplifier
  model is an OpenDPD GMP fitted here

The clean input is predistorted as one continuous stream, limited to the largest level of the
recording, sent through the frozen amplifier model and scored by OpenDPD's metrics.

日本語
------
どのDPDも同じ条件で測るための「試験場」です。アンプの記録、まね役、ものさしは全部
OpenDPDのものです。

- apa200（アンプA）: OpenDPDの公開の成績表と同じ条件。直接くらべられる
- dpa160（アンプB）: 成績表にはない2台目。まね役は、OpenDPDのGMPをここで合わせて作る
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .fixedpoint import limit

NAMES = ("apa200", "dpa160")
EDGE = 200  # samples left out at both ends of dpa160 / 成績に入れない両端


def pairs(z):
    return np.stack([z.real, z.imag], 1).astype(np.float32)


def nmse(estimate, wanted):
    """Error power over wanted power in dB. / お手本とのずれの大きさ"""
    return float(10 * np.log10(np.sum(np.abs(estimate - wanted) ** 2) / np.sum(np.abs(wanted) ** 2)))


class Bench:
    """x and y hold the measured recording by part: train, val, test. / 記録と試験の道具"""

    peak = 1.0

    def emission(self, y):
        """Strongest band beyond the adjacent channels over the strongest carrier, in dB.

        OpenDPD has no such number; the estimate uses its own PSD function.
        日本語: となりより遠い場所への、いちばん大きいもれ。OpenDPDにはないので足した。
        """
        from opendpd.core.metrics.general_v1 import band_power, psd

        s = self.signal
        fs, half, width = s.sample_rate_hz, s.bandwidth_hz / 2, s.bandwidth_hz / s.n_sub_ch
        f, p = psd(y[EDGE:-EDGE], fs, s.nperseg)
        power = lambda low: band_power(f, p, low, low + width, fs, s.nperseg)[0]
        starts = np.arange(half + width, fs / 2 - width + 1, width)
        far = max(power(low) for a in starts for low in (a, -a - width))
        return float(10 * np.log10(far / max(power(-half + i * width) for i in range(s.n_sub_ch))))

    def amplify(self, u):
        """The amplifier model's output for a limited input. / まね役のアンプに通す"""
        return self._plant(pairs(limit(u, self.peak))).astype(np.float64) @ [1, 1j]

    def score(self, u, part="test"):
        """All yardsticks for a predistorted signal. / 直した信号を、全部のものさしで測る"""
        y = self.amplify(u)
        out = {k: v if v is None else float(v) for k, v in self._metrics(pairs(y), part).items()}
        out["aclr_db"] = max(out["aclr_l_db"], out["aclr_r_db"])
        out["far_db"] = self.emission(y)
        return out

    def training(self, source):
        """(z, x) pairs for indirect learning and for validation.

        source "measured": z is the measured output, as in the paper. source "model": z is the
        amplifier model's output, the Arena rule that every method identifies the same plant.
        日本語: 練習用と調整用の「出た信号」と「入れた信号」。measuredは本物の記録、modelは
        まね役の出力（OpenDPDの成績表と同じ決まり）。
        """
        seen = {p: self.y[p] if source == "measured" else self._teacher_output(p) for p in ("train", "val")}
        return tuple((seen[p] / self.gain, self.x[p]) for p in ("train", "val"))

    @lru_cache
    def _teacher_output(self, part):
        return self._plant(pairs(self.x[part])).astype(np.float64) @ [1, 1j]


class ArenaBench(Bench):
    """OpenDPD's Arena condition, unchanged. / OpenDPDの成績表と同じ条件"""

    name = "apa200"

    def __init__(self, device="cpu"):
        from opendpd.core.arena_engine import Condition, pa_output

        self.condition = c = Condition("apa-200mhz-b", device)
        self.gain, self.peak, self.signal = c.gain, c.peak, c.signal
        self.x, self.y = ({p: c.data[f"{k}_{p}"].astype(float) @ [1, 1j] for p in ("train", "val", "test")} for k in "xy")
        self._plant = lambda iq: pa_output(c.teacher, iq, device)

    def _metrics(self, y, part):
        return self.condition.metrics(y, part)

    def baseline(self):
        """Without DPD, input level trimmed by OpenDPD's rule. / DPDなし"""
        return self.score(self.condition.alpha * self.x["test"])

    def figure_of_merit(self, model, rows):
        """OpenDPD's own scoring of one design over its seeds. / 公開の成績表と同じ点数のつけ方

        rows: one dictionary from score() per seed.
        """
        from opendpd.core import arena

        base = self.condition.baseline_metrics()["pa"]
        cases = [{"seed": i, "judges": [{**r, **{f"baseline_{k}": v for k, v in base.items()}}]}
                 for i, r in enumerate(rows)]
        got = arena._budget_result(0, {}, model.parameter_count, model.operations(), cases, range(len(cases)))
        return {k: got[k] for k in ("score", "quality_db", "quality_std_db", "qualified")}


class GMPBench(Bench):
    """DPA_160MHz with a GMP amplifier model. / 2台目のアンプ"""

    name = "dpa160"
    order = {"Ka": 7, "La": 8, "Kb": 4, "Lb": 4, "Mb": 2, "Kc": 4, "Lc": 4, "Mc": 2}

    def __init__(self):
        from modules.data_collector import BASE_DIR, load_dataset
        from opendpd.core.polynomial import PolynomialModel, basis, fit_least_squares
        from opendpd.schemas import SignalSpec

        spec = json.loads((Path(BASE_DIR) / "datasets/DPA_160MHz/spec.json").read_text())
        self.signal = SignalSpec(sample_rate_hz=spec["input_signal_fs"], bandwidth_hz=spec["bw_main_ch"],
                                 n_sub_ch=spec["n_sub_ch"], nperseg=spec["nperseg"], modulation=spec["modulation"])
        data = [np.asarray(d, dtype=float) @ [1, 1j] for d in load_dataset("DPA_160MHz")]
        self.x, self.y = dict(zip(("train", "val", "test"), data[::2])), dict(zip(("train", "val", "test"), data[1::2]))
        x, y = self.x["train"], self.y["train"]
        self.gain, self.peak = np.vdot(x, y) / np.vdot(x, x), float(np.abs(x).max())
        coef, _ = fit_least_squares(basis("gmp_ls", self.order, x), y, 1e-6)
        teacher = PolynomialModel("gmp_ls", self.order, coef)
        self._plant = lambda iq: teacher(torch.from_numpy(iq)[None])[0].numpy()

    def _metrics(self, y, part):
        from opendpd.core.metrics import evaluate

        want = pairs(self.gain * self.x[part])
        got = {m.name: m.value for m in evaluate("opendpd-spectral-v2", y[EDGE:-EDGE], want[EDGE:-EDGE], self.signal)}
        power = lambda s: np.sum(s[EDGE:-EDGE].astype(float) ** 2)
        return {"nmse_db": got["NMSE"], "ib_error_db": got["IBE"], "evm_db": None, "aclr_l_db": got["ACLR_L"],
                "aclr_r_db": got["ACLR_R"], "power_error_db": 10 * np.log10(power(y) / power(want))}

    def baseline(self):
        """Without DPD, input level trimmed to the target power. / DPDなし"""
        x = self.x["test"]
        turn = np.exp(-1j * np.angle(np.vdot(self.gain * x, self.amplify(x))))
        low, high = 0.5, 1.5
        for _ in range(12):
            level = (low + high) / 2
            out = self.score(level * turn * x)
            low, high = (level, high) if out["power_error_db"] < 0 else (low, level)
        return out


@lru_cache
def load(name):
    """The bench called apa200 or dpa160; built once per process. / 試験場を用意する"""
    torch.set_num_threads(1)
    return {"apa200": ArenaBench, "dpa160": GMPBench}[name]()


def save_json(path, value):
    """Write a result file. / 結果をファイルに保存する"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
