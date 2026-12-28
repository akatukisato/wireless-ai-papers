"""LoRa chirp-spread-spectrum waveform with oscillator and timing impairments.

Units: time in chips (1 chip = 1/BW), frequency in bins (1 bin = BW/2**SF).

日本語: LoRaの電波をコンピュータの中で作るファイルです。
「ピューイッ」と音の高さが上がっていくような信号（チャープ）を作り、そこに
本物の機械で起きるずれ（時計の狂い、届く時刻のずれなど）と雑音を混ぜます。
時間は「チップ」（1/BW 秒）、周波数は「ビン」（BW/2**SF Hz）という単位で数えます。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoRaParams:
    """Settings of one LoRa packet and of the receiver's sampling.

    日本語: LoRaの信号の設定をまとめたもの。チャープの長さや本数などを決めます。
    """

    sf: int = 7  # spreading factor / 拡散率。大きいほど遅いが弱い信号に強い
    bw: float = 125e3  # bandwidth in Hz / 使う周波数の幅
    osr: int = 8  # receiver sampling rate / BW。BWの何倍の細かさで信号を記録するか
    fc: float = 470e6  # carrier frequency in Hz / 電波の周波数
    n_preamble: int = 8  # preamble chirps / 先頭の「合図」のチャープの本数
    n_payload: int = 20  # payload symbols / データを運ぶチャープの本数
    # Sync-word symbols between the preamble and the down-chirps (empty: none).
    # 合図と下りチャープの間に入る、決まった数字のチャープ（同期語）。空なら入れない
    sync_word: tuple = ()
    sfd: float = 2.25  # length of the down-chirp delimiter, in symbols / 合図の終わりを示す下りチャープの本数

    @property
    def n(self):
        """Chips per symbol, which is also the alphabet size.

        日本語: チャープ1本の長さ（チップ数）。1本で送れる数字の種類の数でもあります。
        """
        return 2**self.sf

    @property
    def fs(self):
        """Sampling rate in Hz. / 日本語: 1秒間に信号を何回記録するか。"""
        return self.bw * self.osr

    @property
    def sfd_start(self):
        """Start of the down-chirps in chips. / 日本語: 下りチャープが始まる時刻（チップ）。"""
        return (self.n_preamble + len(self.sync_word)) * self.n

    @property
    def payload_start(self):
        """Start of the payload in chips. / 日本語: データが始まる時刻（チップ）。"""
        return self.sfd_start + int(self.sfd * self.n)

    @property
    def n_chips(self):
        """Packet length in chips. / 日本語: パケット全体の長さ（チップ）。"""
        return self.payload_start + self.n_payload * self.n


@dataclass(frozen=True)
class Impairments:
    """Hardware imperfections added to the ideal signal.

    日本語: 本物の機械で起きる「ずれ」をまとめたもの。
    """

    # Delay of the received packet, in chips. / 信号が届く時刻のずれ（チップ）
    timing: float = 0.0
    # Transmitter clock error; drives both CFO and SFO.
    # 送信機の時計の狂い（100万分のいくつか）。周波数と記録の速さの両方がずれる
    ppm: float = 0.0
    # Transmitter phase jump at each +BW/2 -> -BW/2 wrap, in rad. One value for the
    # whole packet, or one per up-chirp (preamble, sync word, payload).
    # 周波数が上端から下端へ折り返すときに、波の位置が急に飛ぶ量（ラジアン）。
    # 1つの値ならパケットの中で同じ。上りチャープの本数だけ並べると、1本ごとに変わる
    jump: float | np.ndarray = 0.0
    # False: the jumps add up only within the preamble and sync word. True: they add up
    # over the whole packet. Only receivers that compare different symbols notice.
    # Falseなら、飛んだ分が積み重なるのは合図の中だけ。Trueなら、パケットの最後まで
    # 積み重なる。ちがいが出るのは、チャープどうしの位相を比べる受信機だけ
    carry_jump: bool = False

    def cfo_hz(self, p):
        """Carrier frequency offset in Hz. / 日本語: 周波数のずれ（Hz）。"""
        return self.ppm * 1e-6 * p.fc

    def cfo_bins(self, p):
        """Carrier frequency offset in bins. / 日本語: 周波数のずれ（ビン）。"""
        return self.cfo_hz(p) * p.n / p.bw


def base_chirp_cycles(v, n):
    """Phase, in cycles, of the base up-chirp at chip time v.

    日本語: 基本のチャープの波が、時刻vまでに何回転したかを返します。
    """
    return -v / 2 + v * v / (2 * n)


def modulate(symbols, p, imp=Impairments(), guard=4):
    """Unit-power baseband packet sampled at p.fs.

    The array starts `guard` chips before the nominal packet start and ends
    `guard` chips after its nominal end.

    日本語: 送りたい数字の並び（symbols）を、LoRaの電波の形に変えます。
    前後にguardチップ分の余白を付けます。impで機械のずれを加えられます。
    """
    symbols = np.asarray(symbols)
    if symbols.shape != (p.n_payload,):
        raise ValueError(f"expected {p.n_payload} symbols, got shape {symbols.shape}")
    n = p.n
    t = np.arange((p.n_chips + 2 * guard) * p.osr) / p.osr - guard  # receiver chips / 受信機の時計で見た時刻
    u = (t - imp.timing) * (1 + imp.ppm * 1e-6)  # transmitter chips / 送信機の時計で見た時刻
    cycles = np.zeros(t.size)
    # Phase jump of each up-chirp and the sum of all earlier ones, in cycles.
    # チャープごとの飛びの量と、それより前の飛びの合計（回転数）
    head = p.n_preamble + len(p.sync_word)
    jump = np.broadcast_to(np.asarray(imp.jump, float), (head + p.n_payload,)) / (2 * np.pi)
    before = np.cumsum(jump) - jump
    if not imp.carry_jump:
        before[head:] = 0.0
    active = (u >= 0) & (u < p.n_chips)

    # Preamble: base up-chirps. / 先頭の合図。同じ上りチャープを並べる
    pre = active & (u < p.n_preamble * n)
    index = np.floor(u[pre] / n).astype(int)
    cycles[pre] = base_chirp_cycles(u[pre] - index * n, n) + before[index]

    # Down-chirps. / 合図の終わりを示す下りチャープ
    sfd = active & (u >= p.sfd_start) & (u < p.payload_start)
    cycles[sfd] = -base_chirp_cycles((u[sfd] - p.sfd_start) % n, n)
    if imp.carry_jump:
        cycles[sfd] += before[head]

    # Sync word and payload: up-chirps shifted by the symbol value h. The jumps of the
    # preamble continue through the sync word.
    # 同期語とデータ部。送る数字hの分だけ、上りチャープの始まりの高さをずらす
    sync = active & (u >= p.n_preamble * n) & (u < p.sfd_start)
    pay = active & (u >= p.payload_start)
    for part, start, values, skip in (
        (sync, p.n_preamble * n, np.array(p.sync_word, dtype=int), p.n_preamble),
        (pay, p.payload_start, symbols, head),
    ):
        index = ((u[part] - start) // n).astype(int)
        v = u[part] - start - index * n
        h = values[index]
        wrapped = v >= n - h
        cycles[part] = (
            base_chirp_cycles(v, n)
            + h * v / n
            - wrapped * (v - (n - h))
            + wrapped * jump[skip + index]
            + before[skip + index]
        )
    cycles += imp.cfo_hz(p) * t / p.bw
    return active * np.exp(2j * np.pi * cycles)


def awgn(x, snr_db, p, rng):
    """Add white noise. `snr_db` is the in-band SNR, Ps / (N0 * BW).

    日本語: 信号に雑音（テレビの砂あらしのような、でたらめな信号）を混ぜます。
    snr_dbは信号と雑音の強さの比で、小さいほど雑音が多くなります。
    """
    sigma = np.sqrt(p.osr * 10 ** (-snr_db / 10) / 2)
    return x + sigma * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
