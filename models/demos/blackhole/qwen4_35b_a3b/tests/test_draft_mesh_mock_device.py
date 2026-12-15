# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host gates of the MESH drafter's host API (reads, uploads, SPMD op construction, all-reduce, carry) on a MOCK 1 x 4 cluster: no chip.

G-E4 v1 died at its first cell on ``ttnn.to_torch`` of a [1, 4] mesh tensor (TT_FATAL pytensor.cpp:328, "supply a mesh composer"): a host-API error that a mock cluster of 4 Blackhole chips
(``TT_METAL_MOCK_CLUSTER_DESC_PATH`` = ``blackhole_4xP150.yaml``) raises on the host exactly like the silicon does (nothing EXECUTES on the mock: every read is zeros, so numerics are not compared).

* ``test_no_bare_to_torch_in_the_draft_package``: a tripwire: every ``ttnn.to_torch`` of the draft package must go through ``place`` (``Single.read`` / ``Mesh.read`` = device 0 / ``read_ranks``), except the five that are
  single-device by construction (counted per file: a new one fails this test and says why).
* ``test_mesh_drafter_host_api_on_the_mock_mesh``: ``tests/mesh_drafter_sim.py --mode mesh4 --mock`` (reference ranks replicated on the mesh + the SPMD ``MeshDrafter``, 3 rounds, carry) and
  ``tests/perf/draft/draft_ge4.py --tiny --spmd`` (the G-E4 script's own host code: tap slots, ``load_rings``, ``Drafter.step`` + ``DraftOutput.read``, bench loop) in a subprocess on the merged build (the stock ops JIT-compile
  against it: ``p0_tree_env_v1.sh``); skipped when the merged build / the descriptor is missing.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "ttnn" / "draft"
WT = HERE.parents[4]
PROGRAM = Path(os.environ.get("PROGRAM", "/home/ttuser/ssinghal/qwen4_program"))
BUILT = Path(os.environ.get("KE_BUILT_TREE", "/home/ttuser/ssinghal/wt/qwen4_merged_build"))
DESC = Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal")) / (
    "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_4xP150.yaml"
)
ENV_SH = PROGRAM / "b5/b5-model/p0/p0_tree_env_v1.sh"
PY = os.environ.get("PY", "/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python")

# the bare ``ttnn.to_torch(`` calls that are fine: place.py (Single.read, Mesh.read of ONE device tensor, read_ranks per device), mesh.py (the ViewRank stand-in branch of ``_read_topk``: one device).
# (``DraftOutput``'s default reader ``ttnn.to_torch`` is a reference, not a call: ``LockstepDrafter.step`` always passes ``place.read``)
ALLOWED = {
    "place.py": 4,
    "mesh.py": 2,
}  # place.py: Single.read, Mesh.read, Mesh.read_ranks (the composer read + the QWEN4_DRAFT_READ=each loop)


def test_no_bare_to_torch_in_the_draft_package():
    found = {}
    for f in sorted(PKG.glob("*.py")):
        n = sum(
            len(re.findall(r"ttnn\.to_torch\(", line))
            for line in f.read_text().splitlines()
            if not line.lstrip().startswith("#") and '"""' not in line and "``" not in line
        )
        if n:
            found[f.name] = n
    assert found == ALLOWED, (
        f"bare ttnn.to_torch of a possibly-mesh tensor in the draft package: {found} (allowed {ALLOWED}). A [1, 4] mesh tensor needs "
        "``place.read`` (device 0 of a replicated tensor) / ``place.read_ranks`` (per-chip outputs) / a mesh composer: G-E4 v1 died on exactly this (TT_FATAL pytensor.cpp:328)"
    )


@pytest.mark.skipif(
    not (BUILT / "build").is_dir() or not DESC.is_file() or not ENV_SH.is_file(),
    reason="needs the merged build + the 4xP150 mock descriptor",
)
@pytest.mark.parametrize(
    "script, want",
    [
        ("tests/mesh_drafter_sim.py --mode mesh4 --mock --rounds 3", "mesh_drafter mode=mesh4"),
        (
            "tests/perf/draft/draft_ge4.py --label mock --tiny --spmd --rounds 2 --bench 3 --groups '0,1;2,3'",
            "ke_ge4 mock spmd=1",
        ),
    ],
)
def test_mesh_drafter_host_api_on_the_mock_mesh(script, want):
    cmd = (
        f". {ENV_SH} {WT} {BUILT} >/dev/null 2>&1 && export TT_METAL_MOCK_CLUSTER_DESC_PATH={DESC} OMP_NUM_THREADS=1 && cd {WT} && "
        f"nice -n 19 {PY} models/demos/blackhole/qwen4_35b_a3b/{script}"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("TT_VISIBLE_DEVICES", "TT_METAL_MOCK_CLUSTER_DESC_PATH")}
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=900, env=env)
    out = r.stdout + r.stderr
    summary = [l for l in out.splitlines() if l.startswith("SUMMARY")]
    assert r.returncode == 0 and summary and want in summary[-1], f"rc={r.returncode} {summary} ... {out[-1500:]}"
