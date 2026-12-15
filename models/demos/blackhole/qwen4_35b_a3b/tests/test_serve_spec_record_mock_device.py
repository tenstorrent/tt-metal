# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S F-8 host gate on a MOCK 1 x 4 cluster (no chip): the ring record layout under the SPMD ``MeshDrafter`` (``serve_spec_record_mock.py``).  Same build / env as test_draft_mesh_mock_device.py; skipped without them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_draft_mesh_mock_device as m  # noqa: E402


@pytest.mark.skipif(
    not (m.BUILT / "build").is_dir() or not m.DESC.is_file() or not m.ENV_SH.is_file(),
    reason="needs the merged build + the 4xP150 mock descriptor",
)
def test_spmd_ring_record_layout_on_the_mock_mesh():
    cmd = (
        f". {m.ENV_SH} {m.WT} {m.BUILT} >/dev/null 2>&1 && export TT_METAL_MOCK_CLUSTER_DESC_PATH={m.DESC} OMP_NUM_THREADS=1 && cd {m.WT} && "
        f"nice -n 19 {m.PY} models/demos/blackhole/qwen4_35b_a3b/tests/serve_spec_record_mock.py"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("TT_VISIBLE_DEVICES", "TT_METAL_MOCK_CLUSTER_DESC_PATH")}
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=900, env=env)
    out = r.stdout + r.stderr
    summary = [l for l in out.splitlines() if l.startswith("SUMMARY")]
    assert r.returncode == 0 and summary and "PASS" in summary[-1], f"rc={r.returncode} {summary} ... {out[-1800:]}"
