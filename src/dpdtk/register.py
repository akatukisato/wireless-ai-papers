"""Add our backbones to a running OpenDPD, without changing OpenDPD's files.

    python -m dpdtk.register --step train_dpd --dataset_name APA_200MHz_b --DPD_backbone sparse_gmp

runs OpenDPD's own command line with the added names available. Inside a program, call add().

日本語
------
OpenDPDに、こちらの部品の名前を教えるファイルです。OpenDPDのファイルは書き換えません。
上のように動かすと、OpenDPDの元からの命令で、足した部品も選べるようになります。
"""

import json
import sys

from .backbones import DESIGNS

VERSION = "2.5.0"  # tested version / 確かめた版
NAMES = {"sparse_gmp": ("Sparse GMP (dpdtk)", "polynomial"),
         "gainnet": ("Envelope gain NN (dpdtk)", "feedforward")}


def add():
    """Register every backbone once. / 部品を登録する（2回呼んでもよい）"""
    import opendpd
    from opendpd.core import registry
    from opendpd.core.backbone_builders import BACKBONE_BUILDERS

    if opendpd.__version__ != VERSION:
        raise RuntimeError(f"dpdtk was checked with opendpd {VERSION}, found {opendpd.__version__} "
                           f"/ 確かめた版は {VERSION} です")
    for key, (name, family) in NAMES.items():
        if key in registry._BY_KEY:
            continue
        design = registry.ParamSpec("definition", "str", json.dumps(DESIGNS[key]), "Design of the backbone (JSON).",
                                    legacy_arg={"pa": "PA_user_definition", "dpd": "DPD_user_definition"})
        entry = registry.ModelDescriptor(
            key=key, display_name=name, family=family, legacy_backbone=key, training_method="gradient",
            roles=("pa", "dpd"), params=(design,), status="experimental", devices_tested=("cpu",),
            lookahead_samples=0, lookahead_note="causal with the default design",
            evidence="papers/fsnn-dpd-2026/tests")
        BACKBONE_BUILDERS[key] = ("dpdtk.backbones", "build", {"kind": "backbone_type", "definition": "user_definition"})
        registry._BY_KEY[key] = entry
        registry.MODELS += (entry,)


if __name__ == "__main__":
    add()
    from opendpd.cli import main

    sys.exit(main())
