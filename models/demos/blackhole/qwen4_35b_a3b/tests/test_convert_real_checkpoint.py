# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Gate 1 and 2 of the weight converter on the REAL checkpoint (no device): layer 0 (GDN + MoE + PLE), layer 3 (QSA, the first
layer after a GDN triple), the MTP layer and the global tensors, converted end to end, loaded back and re-assembled against
the checkpoint, with mutation checks. ~2 minutes and ~9 GB RSS, so it only runs with ``QWEN4_WCONV_REAL=1``:

    QWEN4_WCONV_REAL=1 nice -n 19 taskset -c 10-15 python_env/bin/python -m pytest <this file>
"""

import os
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.convert import run, store
from models.demos.blackhole.qwen4_35b_a3b.convert.check import CHECKS, verify_units
from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import Ctx, Flags, units

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN4_WCONV_REAL") != "1", reason="set QWEN4_WCONV_REAL=1 (2 min, 9 GB RSS)"
)

FLAGS = Flags(moe_split="both")


@pytest.fixture(scope="module")
def root(checkpoint, tmp_path_factory):
    run.limit_resources(6, os.environ.get("QWEN4_WCONV_CPUS", "10-15"))
    path = (
        Path(os.environ["QWEN4_WCONV_ROOT"])
        if "QWEN4_WCONV_ROOT" in os.environ
        else tmp_path_factory.mktemp("qwen4_weights")
    )
    run.convert(checkpoint, path, "0,3,mtp0,global", FLAGS)
    return path


def test_layer_types_of_the_gate_layers(real_config):
    assert real_config.layer_types[0] == "linear_attention" and real_config.layer_types[3] == "full_attention"
    assert real_config.layer_types[2] == "linear_attention" and real_config.mtp_layer_types == ("full_attention",)


def test_real_round_trip_and_reassembly(checkpoint, root):
    results = verify_units(checkpoint, root, "0,3,mtp0,global", FLAGS)
    bad = [(u, r, x.label) for u, r, x in results if not x.ok]
    assert not bad and len(results) > 150, bad
    for unit in ("layer00", "layer03", "mtp0", "global"):  # every recorded hash still matches its file
        for tensor in sorted(os.listdir(root / unit)):
            if (root / unit / tensor).is_dir():
                store.load_chips(root / unit, tensor, verify=True)


@pytest.mark.parametrize(
    "unit,recipe,name",
    [
        ("layer03", "qsa", "qsa_qkvgi"),
        ("layer03", "qsa", "qsa_out"),
        ("layer00", "gdn", "gdn_in"),
        ("layer00", "gdn", "gdn_out"),
        ("layer00", "shared", "shared_gate_up"),
        ("layer00", "experts_ep4", "experts_w0_w1"),
        ("layer00", "experts_ep4", "experts_w2"),
        ("layer00", "experts_ep2tp2", "experts_ep2tp2_w0_w1"),
        ("global", "lm_head", "lm_head"),
    ],
)
def test_real_swapped_shards_are_detected(checkpoint, root, unit, recipe, name):
    prefix = dict(units(checkpoint.config, FLAGS)[unit].steps)[recipe]
    ctx = Ctx(checkpoint.config, checkpoint, prefix, FLAGS)

    def load(n, swap=None):
        data = dict(store.load_torch(root / unit, n))
        if swap and n == name:
            data[swap[0]], data[swap[1]] = data[swap[1]], data[swap[0]]
        return data

    assert all(r.ok for r in CHECKS[recipe](ctx, load))
    assert any(
        not r.ok for r in CHECKS[recipe](ctx, lambda n: load(n, swap=(0, 1)))
    )  # chips 0/1 hold different heads/experts/halves


def test_real_rerun_skips_everything(checkpoint, root):
    rows = run.convert(checkpoint, root, "0,3,mtp0,global", FLAGS, log=lambda *_: None)
    assert rows and all(r.get("skipped") for r in rows)
