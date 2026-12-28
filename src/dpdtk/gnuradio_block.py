"""GNU Radio block: integer-only sparse GMP predistortion of a complex stream.

One sample out for each sample in, no delay, stream tags pass through. Used by
ports/gmp-dpd-gnuradio/grc/dpdtk_predistorter.block.yml. The work is done in C (see stream.py).

日本語
------
GNU Radio（無線機をつなぎ絵で作る無料の道具）で使える、DPDの部品です。信号が1点入ると、
直した信号が1点出ます。計算は、C言語のプログラム（stream.py から呼ぶ）がします。
"""

import numpy as np
from gnuradio import gr

from dpdtk.stream import StreamDPD


class predistorter(gr.sync_block):  # GNU Radio names blocks in lower case / 部品の名前は小文字にする決まり
    """design: folder with gmp_design.h. active: False passes the signal unchanged.

    Keep the block in a variable while the flowgraph lives, as with every GNU Radio block written
    in Python; otherwise Python deletes it and the program crashes.
    日本語: designは設計のフォルダ。activeをFalseにすると、何もせずに通す（効き目をくらべる用）。
    自分でプログラムを書くときは、部品を変数に入れておく。入れないと、消えて止まってしまう。
    """

    def __init__(self, design, active=True):
        gr.sync_block.__init__(self, "DPD (integer sparse GMP)", [np.complex64], [np.complex64])
        self._dpd, self._active = StreamDPD(design), bool(active)

    def set_active(self, active):
        """Can be changed while running. / 動いている途中で切りかえられる"""
        self._active = bool(active)

    def start(self):
        self._dpd.reset()
        return True

    def work(self, input_items, output_items):
        x, y = input_items[0], output_items[0]
        # The state follows the signal even when inactive, so switching on is clean.
        # 切っている間も計算は続ける。入れた瞬間に、おかしな値が出ないようにするため
        self._dpd.run(x, y)
        if not self._active:
            y[:] = x
        return len(y)
