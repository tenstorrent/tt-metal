# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E5 reference point: today's flat routed expert (NO FLAT_LAB_* switches) at the 4x4 per-chip load (16 experts),
with signposts e5_parse.py reads ("E5 flat-<model>-16-<R>-nd it=n"), so it sits in the same table as the
deepseek_prefill ops (test_e5_deepseek_re.py).

Env: E5F_CASES "model:stage:chunk,..." (default glm53:4x4:5120,glm53:4x4:10240,ergo_proxy:4x4:5120,ergo_proxy:4x4:10240),
E5_CALLS (6). Run with --profile (fast dispatch).
"""

import os
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger
from tracy import signpost

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert"))
import test_flat_routed_expert_checks as chk  # noqa: E402

chk.cases.MODELS.setdefault("ergo_proxy", dict(name="Ergo-proxy", H=8192, I=2048, E=256, K=8, act="silu"))
assert not any(k.startswith("FLAT_LAB_") for k in os.environ), "E5: run the flat expert without lab switches"

SHORT = {"glm53": "glm", "ergo_proxy": "ergo2k"}
CASES = [
    chk.FlatCase(m, s, int(c), "uniform")
    for m, s, c in (
        x.split(":")
        for x in os.environ.get(
            "E5F_CASES", "glm53:4x4:5120,glm53:4x4:10240,ergo_proxy:4x4:5120,ergo_proxy:4x4:10240"
        ).split(",")
    )
]
CALLS = int(os.environ.get("E5_CALLS", "6"))


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e5_flat_perf(device, case):
    chk._skip_unless_supported(device)
    op, args, (x, spans), _ = chk._setup(case, device)
    rows = [c for _, c in spans]
    E = len(rows)
    R = round(sum(rows) / max(E, 1))
    lay = op.lay
    logger.info(
        f"E5 FLAT {case.id}: experts {E} rows {rows} mt {lay.get('mt')} n_gu {len(lay['gu'])} n_down {len(lay['down'])}"
    )
    tag = f"flat-{SHORT.get(case.model, case.model)}-{E}-{R}-nd"
    for it in range(CALLS + 1):
        signpost(f"E5 {tag} it={it}")
        ttnn.deallocate(op(*args))
    ttnn.synchronize_device(device)
    signpost(f"E5 end {tag}")
    op.close()
