# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Env-gated device gates of the C3 prefill glue (one chip, real layer weights + real text): each runs a ``tests/perf/prefill/c3_*.py`` script in a
subprocess and checks its JSON records.  Run ONLY on an acquired chip:

    chips.sh run b6-prefill -- env QWEN4_C3_DEVICE=1 PYTHONPATH=<worktree> python -m pytest --noconftest -q -s <this file>
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN4_C3_DEVICE") != "1", reason="device gate: set QWEN4_C3_DEVICE=1 and run under chips.sh"
)
PERF = Path(__file__).parent / "perf" / "prefill"


def run(script, *args):
    p = subprocess.run([sys.executable, str(PERF / script), *args], capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return {r["ev"]: r for r in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{"))}


@pytest.mark.parametrize("mode", ["stock", "unified"])
def test_moe_block_vs_oracle_and_decode(mode):
    r = run("c3_moe.py", "--T", "256", "--mode", mode, "--pcc", "--decode")
    assert r["router"]["real_mismatch"] <= 1 and r["router"]["score_pcc"] > 0.999
    assert r["routed"]["pcc_dev_weights"] >= 0.999 and r["block"]["pcc_dev_weights"] >= 0.999 and r["routed"]["finite"]
    assert r["repeat"]["routed_equal"]
    v = r["vs_decode"]
    assert v["routing_frac"] >= 0.97  # the rest are bf16 logit near-ties between two evaluation orders
    assert v["routed_pcc_vs_decode"] >= 0.999 and v["block_pcc_vs_decode"] >= 0.999


def test_hc_read_write():
    r = run("c3_hc.py", "--M", "512", "--pcc", "--decode")
    assert (
        r["oracle"]["read_pcc"] >= 0.9999
        and r["oracle"]["write_pcc"] >= 0.9999
        and r["vs_decode_acc"]["read_pcc"] >= 0.9999
    )
    assert r["vs_HCStock"]["read_pcc"] >= 0.9999 and r["repeat"]["equal"]


def test_ple_chunked_forward_and_handoff():
    r = run("c3_ple.py", "--n", "512", "--chunks", "2")
    assert r["forward"]["h_pcc"] >= 0.9999 and r["conv_state"]["pcc"] >= 0.9999 and r["conv_state"]["tail_ctx_equal"]
    assert r["handoff_placement"]["min_pcc"] >= 0.9999 and r["handoff_placement"]["other_lanes_absmax"] == 0.0
    assert r["decode_continuation"]["delta_pcc"] >= 0.999


def test_head_handin_is_bit_equal_to_the_decode_head():
    r = run("c3_head.py")
    assert (
        r["head"]["lane_logits_equal"]
        and r["head"]["top1_equal"]
        and r["r_tap"]["lane_equal"]
        and r["r_tap"]["others_zero"]
    )
