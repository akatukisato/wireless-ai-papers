"""Checks for the stream interface and the GNU Radio block. / GNU Radioの部品の答え合わせ"""

import gc
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE.parents[1] / "src"))

from dpdtk import integer, stream

DESIGNS = [*sorted((HERE.parent / "gmp-dpd-c" / "designs").iterdir()), HERE / "examples" / "demo_12bit"]
pytestmark = pytest.mark.skipif(not any(map(shutil.which, ("cc", "gcc", "clang"))), reason="no C compiler / Cコンパイラがない")


def signal(n=20000):
    """Normal samples, then some far too strong ones. / ふつうの信号と、強すぎる信号"""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.25, (n, 2))
    x[-n // 4:] *= 6
    return (x @ [1, 1j]).astype(np.complex64)


@pytest.mark.parametrize("design", DESIGNS, ids=lambda d: d.name)
def test_same_answer_as_the_integer_program(design, tmp_path):
    """Pieces of any length give what the plain C program gives. / 細切れでも、C言語版と同じ答え"""
    x = signal()
    for name in ("gmp_dpd.c", "gmp_dpd.h", "main.c"):
        shutil.copy(integer.SOURCE / name, tmp_path)
    shutil.copy(design / "gmp_design.h", tmp_path)
    program = integer.compile_c(tmp_path, tmp_path / "dpd", compiler=stream.find_compiler())
    want, _ = integer.run_c(program, integer.to_input(x))
    bits = int(re.search(r"DPD_BITS (\d+)", (design / "gmp_design.h").read_text(encoding="utf-8"))[1])
    dpd = stream.StreamDPD(design)
    got = np.concatenate([dpd.run(part) for part in np.split(x, [1, 8, 1000, 1000, 7777])])
    assert np.array_equal(got * 2 ** (bits - 1), want @ [1, 1j])
    dpd.reset()
    assert np.array_equal(dpd.run(x), got)


def test_folder_names_with_japanese_and_spaces(tmp_path, monkeypatch):
    """Such user names are common on Windows. / 名前に日本語や空白があるパソコンでも動く"""
    folder = tmp_path / "無線 の 実験"
    folder.mkdir()
    shutil.copy(DESIGNS[0] / "gmp_design.h", folder)
    monkeypatch.setattr(tempfile, "tempdir", str(folder))  # where the program is compiled / 組み立てる場所
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(folder))
    dpd, x = stream.StreamDPD(folder), signal(1000)
    assert np.array_equal(dpd.run(x), stream.StreamDPD(DESIGNS[0]).run(x))
    del dpd
    gc.collect()
    assert [f.name for f in folder.iterdir()] == ["gmp_design.h"]  # nothing left behind / 後片づけ


def test_not_a_number_is_silence():
    dpd = stream.StreamDPD(DESIGNS[0])
    assert np.all(dpd.run(np.full(100, np.nan + 1j * np.nan, np.complex64)) == 0)


def test_wrong_design_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        stream.StreamDPD(tmp_path)
    (tmp_path / "gmp_design.h").write_text("nonsense")
    with pytest.raises(RuntimeError):
        stream.StreamDPD(tmp_path)


def flow(x, active=True):
    blocks = pytest.importorskip("gnuradio.blocks")
    import pmt
    from gnuradio import gr
    from dpdtk.gnuradio_block import predistorter

    top, sink, dpd = gr.top_block(), blocks.vector_sink_c(), predistorter(DESIGNS[0], active)
    tag = gr.tag_t()
    tag.offset, tag.key, tag.value = 1234, pmt.intern("mark"), pmt.PMT_T
    top.connect(blocks.vector_source_c(x.tolist(), False, 1, [tag]), dpd, sink)
    top.run()
    return np.array(sink.data(), np.complex64), [t.offset for t in sink.tags()]


def test_block_in_gnu_radio():
    """In a running flowgraph: same samples, tags stay in place. / 本物のGNU Radioの中でも同じ"""
    x = signal()
    y, tags = flow(x)
    assert np.array_equal(y, stream.StreamDPD(DESIGNS[0]).run(x)) and tags == [1234]
    assert np.array_equal(flow(x, active=False)[0], x)


RUN_DEMO = """
import sys
from PyQt5 import Qt
sys.path.insert(0, sys.argv[1])
from dpd_demo import dpd_demo
app = Qt.QApplication(sys.argv)
top = dpd_demo()
top.start()
top.show()
def finish():
    seen = top.dpd.nitems_written(0)
    top.grab().save(sys.argv[1] + "/window.png")
    top.stop()
    top.wait()
    print("samples", seen)
    app.quit()
Qt.QTimer.singleShot(1500, lambda: top.set_dpd_on(False))
Qt.QTimer.singleShot(2500, lambda: top.set_dpd_on(True))
Qt.QTimer.singleShot(5000, finish)
app.exec_()
"""


def test_demo_flowgraph_runs(tmp_path):
    """GNU Radio Companion accepts the demo, and its program runs. / 配線図が読めて、画面つきで動く"""
    pytest.importorskip("gnuradio")
    platform_module = pytest.importorskip("gnuradio.grc.core.platform")
    from gnuradio import gr

    settings = {"version": gr.version(), "version_parts": ("3", "10", "0"), "prefs": gr.prefs()}
    if "install_prefix" in inspect.signature(platform_module.Platform.Config).parameters:  # GNU Radio 3.10.12
        settings["install_prefix"] = gr.prefix()
    platform = platform_module.Platform(**settings)
    platform.build_library([*platform.config.block_paths, str(HERE / "grc")])
    graph = platform.make_flow_graph(str(HERE / "examples" / "dpd_demo.grc"))
    graph.rewrite()
    graph.validate()
    assert graph.is_valid(), list(graph.iter_error_messages())
    assert "predistorter" in str([b.key for b in graph.blocks])
    platform.Generator(graph, str(tmp_path)).write()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": str(HERE.parents[1] / "src"), "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, "-c", RUN_DEMO, str(tmp_path)], cwd=HERE / "examples", env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout.split("samples")[1]) > 1_000_000, done.stdout + done.stderr
