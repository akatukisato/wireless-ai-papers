"""DeRa (MobiCom 2026): offset estimation and payload decoding from one shared clock.

Written from the paper's text; the authors' code was not used. Choices made where
the paper is silent are marked "Choice:" and listed in the README.

DeRa predicts every phase from two numbers, the CFO and the timing offset tau. It
assumes that the transmitter's phase is continuous at the frequency wrap. In the
notation of ../unichirp-secon2026/unichirp.py the phase between the two tones is

    DeRa      2*pi*tau(t)            nothing is measured from the tones
    UniChirp  2*pi*tau(t) + phi0     phi0 is measured from the preamble

日本語
------
比べる相手、DeRaという受信機のファイルです。論文の文章をもとに、新しく実装したものです。

DeRaは「周波数のずれ」と「時刻のずれ」の2つだけを測り、2つの山のタイミングの
ずれを全部そこから計算します。送る機械が、折り返すときに波のタイミングを
とばさないことを前提にしています。青の方法は、とんだ分（phi0）を合図から測ります。

1. synchronize: 合図のチャープを全部まとめてそろえ、2つのずれをとても細かく測る
2. stage1: 計算したずれで2つの山をそろえて足す
3. stage2: さらに、チャープどうしのタイミングもそろえて読む
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "unichirp-secon2026"))

import unichirp as uc
from loratk.phy import base_chirp_cycles

BLOCKS = 32  # averages kept per window; the tones are slow by then / 1区間を何個の平均にまとめるか
CFO_ALIASES = (-2, -1, 0, 1, 2)  # whole-bin CFO errors tried / 周波数のずれの、整数の間違いを何通り試すか


def _expected_cycles(up, code, tau, k, n):
    """Phase left after dechirping a window that is late by `tau` chips, in cycles.

    日本語: 時刻がtauだけずれたとき、チャープを打ち消した後に残る波の位置。
    """
    wrapped = k >= n - code
    late = -tau * (-0.5 + (k + code) / n - wrapped) + tau * tau / (2 * n)
    return late if up else -late


def synchronize(r, p, guard=4, max_ppm=10.0, max_timing=2.0, candidates=1):
    """Phase-coherent CFO and timing estimate from preamble, sync word and down-chirps.

    1. Coarse CFO and timing from up- and down-chirp peak positions (Eqs. 16-17).
    2. Fine CFO, known modulo one bin, from the phase rotation of the peak across
       the preamble chirps (Eqs. 13-14).
    3. Every combination is scored by |sum of V_i exp(-j P_i)|, the tones of all
       windows turned back by their predicted phases (Eq. 12), and refined on a
       5 x 5 grid. Choice: the paper gives no step sizes; four rounds are used,
       each a third as wide as the one before.

    Returns the best Sync, or a list of the best `candidates`.

    日本語: 周波数と時刻のずれを測ります。まず青と同じ方法で大まかに測り、次に、
    合図のチャープ全部のタイミングがいちばんよくそろう答えを探します。
    """
    n, osr = p.n, p.osr
    coarse = uc.synchronize(r, p, guard, max_ppm, max_timing)
    k = np.arange(n * osr) / osr
    n_up, n_down = p.n_preamble, int(p.sfd)
    codes = [0] * n_up + list(p.sync_word) + [None] * n_down
    starts = np.concatenate([np.arange(n_up + len(p.sync_word)) * n, p.sfd_start + np.arange(n_down) * n])
    windows = uc._windows(r, starts + coarse.shift, p, osr, guard)
    base = base_chirp_cycles(k, n)

    # Dechirp, remove the coarse offsets, and average each window down to BLOCKS values.
    # チャープを打ち消し、大まかなずれを直してから、少ない数の平均にまとめる
    edges = np.arange(BLOCKS) * (k.size // BLOCKS)
    centre = np.add.reduceat(k, edges) / (k.size // BLOCKS)
    values, tau0 = [], coarse.tau(starts + n / 2)
    for w, code, start, tau in zip(windows, codes, starts, tau0):
        up = code is not None
        h = code or 0
        template = base + h * k / n - (k >= n - h) * (k - (n - h)) if up else -base
        template = template + _expected_cycles(up, h, tau, k, n) + coarse.cfo_bins * (start + k) / n
        values.append(np.add.reduceat(w * np.exp(-2j * np.pi * template), edges) / k.size)
    values = np.array(values)

    def score(d_cfo, d_tau):
        """Coherent score of offsets from the coarse estimate. / 日本語: そろい具合の点数。"""
        ppm = d_cfo * p.bw / n / p.fc * 1e6
        total = 0
        for v, code, start, tau in zip(values, codes, starts, tau0):
            new = tau + d_tau - ppm * 1e-6 * (start + n / 2 - coarse.t_ref)
            up, h = code is not None, code or 0
            change = _expected_cycles(up, h, new[..., None], centre, n) - _expected_cycles(up, h, tau, centre, n)
            change = change + d_cfo[..., None] * (start + centre) / n
            total = total + (np.exp(-2j * np.pi * change) @ v)
        return np.abs(total)

    # Rotation from chirp to chirp gives the CFO modulo one bin.
    # チャープからチャープへの波の回り方で、周波数のずれを細かく測る（1ビンごとに同じに見える）
    column = np.fft.fft(values[:n_up].sum(axis=1), 1024)
    fine = np.fft.fftfreq(1024)[np.argmax(np.abs(column))]
    # Up-chirps pin down CFO - tau, so the two errors move together.
    # 上りチャープから「周波数のずれ－時刻のずれ」が決まるので、2つはいっしょに動かす
    found = []
    for alias in CFO_ALIASES:
        cfo = fine + alias
        tau_grid = cfo + np.arange(-4, 5) * 0.1
        best_tau = tau_grid[np.argmax(score(np.full(tau_grid.size, cfo), tau_grid))]
        cfo_step, tau_step = 0.02, 0.05
        for _ in range(4):
            g = np.arange(-2, 3)
            c, t = np.meshgrid(cfo + g * cfo_step, best_tau + g * tau_step, indexing="ij")
            s = score(c.ravel(), t.ravel())
            j = np.argmax(s)
            cfo, best_tau = c.ravel()[j], t.ravel()[j]
            cfo_step, tau_step = cfo_step / 3, tau_step / 3
        found.append((s[j], cfo, best_tau))
    found.sort(key=lambda f: -f[0])
    out = []
    for _, d_cfo, d_tau in found[:candidates]:
        cfo = coarse.cfo_bins + d_cfo
        out.append(uc.Sync(cfo, cfo * p.bw / n / p.fc * 1e6, coarse.shift, coarse.tau_ref + d_tau, coarse.t_ref))
    return out if candidates > 1 else out[0]


def stage1_spectrum(s, sync):
    """Both tones added with the phase computed from CFO and timing alone (Eqs. 20-22).

    日本語: 計算だけで求めたずれを直して、2つの山を足します。合図での測定は使いません。
    """
    return s.first + s.second * np.exp(-2j * np.pi * sync.tau(s.wrap_time))


def stage1(s, sync):
    """Largest magnitude after the computed correction. / 日本語: いちばん高い山を答えにします。"""
    return np.argmax(np.abs(stage1_spectrum(s, sync)), axis=1)


def stage2_spectrum(s, sync, p):
    """Stage-1 sum with every predicted phase removed, up to one common phase.

    日本語: 予想できる波の向きを全部直した山。飛びや周波数の動きがなければ、
    正解の山はどのチャープでも同じ向きになります。
    """
    centre = p.payload_start + (np.arange(p.n_payload) + 0.5) * p.n
    tau = sync.tau(centre)[:, None]
    late = tau / 2 - tau * np.arange(p.n) / p.n + tau**2 / (2 * p.n)
    return stage1_spectrum(s, sync) * np.exp(-2j * np.pi * late)


def stage2(s, sync, p):
    """Decode with one common phase for the whole payload.

    The phase of every symbol is predicted from the CFO and timing, the one unknown
    left is taken from the sum of the stage-1 peaks, and the largest real part wins.

    日本語: データ全体のタイミングをそろえて読みます。各チャープの波の向きを
    予想し、その向きに合っている山だけを高く評価するので、雑音にもっと強くなります。
    """
    combined = stage2_spectrum(s, sync, p)
    peak = np.argmax(np.abs(combined), axis=1)
    start = np.angle(combined[np.arange(p.n_payload), peak].sum())
    return np.argmax((combined * np.exp(-1j * start)).real, axis=1)


def packet_ok(wrong):
    """Whether rate 4/8 coding would repair the packet.

    Eight symbols are interleaved together and each codeword corrects one bit, so one
    wrong symbol in a block of eight is always repaired. Choice: more are counted as
    a lost packet, and the CRC is assumed to detect every loss.

    日本語: 間違いを直すしくみ（誤り訂正）を使えば、パケット全体を読めるか。
    8個の組の中で、間違いが1個までなら直せます。
    """
    wrong = np.asarray(wrong)
    pad = -wrong.size % 8
    return bool((np.concatenate([wrong, np.zeros(pad, bool)]).reshape(-1, 8).sum(axis=1) <= 1).all())
