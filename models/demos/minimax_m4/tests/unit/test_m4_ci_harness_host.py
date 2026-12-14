# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the silicon-only CI scripts (scripts/ci/run_prefill_kv_pcc.sh, run_device_tests.sh): they parse,
every in-tree file they name exists, and the harness's PP split / gates / golden dir agree with the modules."""

import re
import subprocess
from pathlib import Path

import pytest

from models.demos.minimax_m4.reference.thresholds import kv_gate_layers, threshold
from models.demos.minimax_m4.tt.runners.kv_validation import golden_dir

REPO = Path(__file__).resolve().parents[5]
CI = REPO / "models/demos/minimax_m4/scripts/ci"
SCRIPTS = [CI / "run_prefill_kv_pcc.sh", CI / "run_device_tests.sh"]
TEXT = (CI / "run_prefill_kv_pcc.sh").read_text()
ALL = "\n".join(p.read_text() for p in SCRIPTS)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_parses(script):
    subprocess.run(["bash", "-n", str(script)], check=True)


FILES = set(re.findall(r"((?:models|tt_metal)/[\w./-]+\.(?:py|sh|yaml|json|textproto))", ALL))
MODULES = {m.replace(".", "/") + ".py" for m in re.findall(r"-m (models(?:\.\w+)+)", ALL)}


@pytest.mark.parametrize("rel", sorted(FILES | MODULES))
def test_referenced_paths_exist(rel):
    assert (REPO / rel).exists(), rel


def test_dollar_paths_exist():
    here = "models/demos/minimax_m4/scripts/ci"
    topo = "models/demos/common/prefill/runners/topology_configuration"
    for rel in re.findall(r"\$\{HERE\}/([\w.-]+)", ALL):
        assert (REPO / here / rel).exists(), rel
    for rel in re.findall(r"\$\{TOPO\}/([\w.-]+)", TEXT):
        assert (REPO / topo / rel).exists(), rel


def test_gates_and_split():
    assert min(threshold("model.kv_latent"), threshold("model.kv_index_k")) > 0.9
    assert golden_dir("/t", 51, "bf4").name.startswith("m4_golden_s51_bf4")
    for mode, layers in (("4rank", 20), ("12rank", 68)):
        block = TEXT.split(f"  {mode})", 1)[1].split(";;", 1)[0]
        counts = [int(c) for c in re.search(r"COUNTS=([\d,]+)", block).group(1).split(",")]
        assert sum(counts) == int(re.search(r"NUM_LAYERS=(\d+)", block).group(1)) == layers
        assert len(counts) == int(re.search(r"RANKS=(\d+)", block).group(1)) == 4 * (layers > 20 and 3 or 1)


def test_kv_gate_depth():
    # synthetic: dense layers + the first MoE input gated (deeper synthetic layers decorrelate); real: every layer
    assert kv_gate_layers(20, "synthetic") == kv_gate_layers(68, "synthetic") == 5
    assert kv_gate_layers(3, "synthetic") == 3
    assert kv_gate_layers(68, "real") == 68
