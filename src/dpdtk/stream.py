"""The C predistorter for complex64 streams, called from Python. Needs NumPy and a C compiler only.

`StreamDPD` compiles one exported design (`gmp_design.h`) into a shared library and keeps the
state between calls, so a signal may arrive in pieces of any length. A design is C source:
compile only designs you trust.

日本語
------
C言語のDPDを、Pythonから呼ぶための道具です。設計のファイル（gmp_design.h）を選ぶと、その場で
Cのプログラムを組み立てます。信号が細切れで届いても、続きから計算します。
設計のファイルはプログラムの一部になるので、信用できるものだけを使ってください。
"""

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).parent / "c"
WINDOWS = sys.platform == "win32"


def _close(library, folder):
    """Windows deletes a library file only after it is unloaded. / 使い終わったら片づける"""
    if WINDOWS:
        import _ctypes
        _ctypes.FreeLibrary(library._handle)
    folder.cleanup()


def find_compiler():
    """$CC, or the first compiler found; clang makes the fastest program. / Cコンパイラを探す

    On Windows only gcc (MinGW-w64) is used: clang and cl there need Visual Studio and other options.
    日本語: Windowsではgccだけを使う。ほかのコンパイラは、大きな別のソフトと、別の設定が要るため。
    """
    names, path = [os.environ.get("CC"), "clang", "gcc", "cc"], None
    if WINDOWS:
        names = ["gcc", "x86_64-w64-mingw32-gcc"]
        # Also look beside this Python, in case the conda environment is not activated.
        # Radiocondaの「Prompt」から始めなかったときのため、Pythonのとなりも探す
        path = os.pathsep.join([os.environ.get("PATH", ""), *(str(Path(sys.prefix, "Library", d)) for d in ("bin", "mingw-w64/bin"))])
    found = next((f for f in (shutil.which(n, path=path) for n in names if n) if f), None)
    if not found:
        raise RuntimeError("no C compiler found (Windows: conda install -c conda-forge gcc; others: clang, gcc or cc) "
                           "/ Cコンパイラが見つかりません")
    return found


class StreamDPD:
    """design: a folder with gmp_design.h, or that file. / 設計のファイルか、それが入ったフォルダ"""

    def __init__(self, design, compiler=None):
        header = Path(design).expanduser()
        header = header / "gmp_design.h" if header.is_dir() else header
        if header.name != "gmp_design.h" or not header.is_file():
            raise FileNotFoundError(f"no gmp_design.h at {design} / 設計のファイルが見つかりません")
        # Compile inside the folder with plain names: gcc for Windows can fail on paths with, say, Japanese.
        # 日本語などが入った場所でも組み立てられるように、材料を1か所に集めて、短い名前だけで呼ぶ
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        for file in (header, SOURCE / "gmp_dpd.h", SOURCE / "gmp_dpd.c", SOURCE / "shared.c"):
            shutil.copy(file, folder.name)
        # Windows: gcc may keep AVX data at addresses that are not multiples of 32, which can crash unless
        # the moves allow it (GCC bug 54412; a precaution, not seen here); -static leaves no other DLL to be found;
        # -save-temps=cwd keeps its half-finished files here too, instead of under the user's name.
        # Windowsのgccには、速い命令で止まることがあるという報告があるので、念のため安全な命令に置きかえる。途中のファイルも、この場所に作らせる
        system = ["-Wa,-muse-unaligned-vector-move", "-static", "-save-temps=cwd"] if WINDOWS else ["-fPIC"]
        command = [compiler or find_compiler(), "-std=c99", "-O3", "-march=native", "-fno-math-errno", "-w", "-shared",
                   *system, "-o", "dpd.so", "gmp_dpd.c", "shared.c", "-lm"]
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", cwd=folder.name)
        if done.returncode:
            raise RuntimeError(f"the design does not compile / 設計を組み立てられません:\n{done.stderr[-2000:]}")
        self._c = ctypes.CDLL(str(Path(folder.name) / "dpd.so"))
        weakref.finalize(self, _close, self._c, folder)
        self._c.dpdtk_state_bytes.restype = ctypes.c_uint32
        self._c.dpdtk_reset.argtypes = [ctypes.c_void_p]
        self._c.dpdtk_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        self._state = ctypes.create_string_buffer(self._c.dpdtk_state_bytes())
        self.reset()

    def reset(self):
        """Forget the past samples. / 前の信号を忘れて、はじめから"""
        self._c.dpdtk_reset(self._state)

    def run(self, x, out=None):
        """Predistort complex64 samples, 1.0 = full scale; `out` may be given. / 信号を直す"""
        x = np.ascontiguousarray(x, np.complex64)
        if out is None:
            out = np.empty_like(x)
        elif out.dtype != np.complex64 or not out.flags.c_contiguous or len(out) < len(x):
            raise ValueError("out must be a contiguous complex64 array as long as x / 出力の入れ物が合いません")
        self._c.dpdtk_run(self._state, x.ctypes.data, out.ctypes.data, len(x))
        return out[:len(x)]
