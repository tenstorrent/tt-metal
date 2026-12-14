# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The serving engine's build on the simulated mesh, in the two forms the launch scripts serve (agentx/serve_hy4.sh,
serve_vllm.sh's default class): the vLLM class (generator_vllm_board.HYV4BoardEngine.initialize_vllm_model, the
plugin's factory) over BoardEngine.on_mesh. A BUILD check only: BoardEngine.open itself is not called (nor its
prepare_on_start check), and on the mock PrefillDecodeModel builds no prefill stack (the stores are handed in) and
nothing executes: it shows that the arguments reach the model and what the engine reports (drafts_on_device, the
walk, max_block, the stamp's checkpoint), not the drafter beside a real prefill stack (DRAM, the trace region) nor one
verified token. Those are the board's: test_pass_board.py's E2 behind the stack (S5 / S8) and the 6-layer serving
smoke run's /stats (block rows, accepted drafts, walk mismatches 0).

    HY4_MOCK=1 [HY4_FAMILY=hy4] pytest <this file>

  test_engine_builds[plain]   no drafts: blocks of one row, no drafter, the engine's walk as the switches say
  test_engine_builds[dfly2]   dfly2=bf16 (the DFly2 drafter on the device, attached in the serving form, the walk and
                              the packs on), block_max 7: the engine makes its drafts itself (drafts_on_device), blocks
                              of up to 7 rows, R3's validity on. On the preview's checkpoint the drafter's stamp is the
                              mechanical configuration, which serving refuses: there it is built with
                              dfly2_mechanical=True (the lead's board tests' form), on tencent/Hy4 as served.
Nothing runs on the mock (the build compiles and checks the resources); the decode model's stamp names the
checkpoint of $HY4_HF_MODEL. Needs the drafter's conversion for the checkpoint (HY4_DFLY2_WEIGHTS, HY4_DFLY_SHARD)
for the dfly2 case.
"""

import json
import os

import pytest
from loguru import logger

from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as _TS
from models.experimental.hy4_preview.fused.model.program import is_mock

SEQ = 16384  # the workbench and the longest conversation (two frames)
mock_only = pytest.mark.skipif(not is_mock(), reason="the simulated mesh only (HY4_MOCK=1)")


def _have_drafter() -> bool:
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT

    out = os.environ.get("HY4_DFLY2_WEIGHTS")
    return bool(out and os.path.isfile(os.path.join(out, WT.STAMP_FILE)) and os.environ.get("HY4_DFLY_SHARD"))


@_TS.serving
@mock_only
@pytest.mark.timeout(0)
@pytest.mark.parametrize("form", ["plain", "dfly2"])
def test_engine_builds(mesh_device, monkeypatch, form):
    from models.experimental.hy4_preview import checkpoint as CK
    from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV
    from models.experimental.hy4_preview.fused.serve.generator_vllm_board import HYV4BoardEngine

    ck = CK.checkpoint()
    args = {"layers": 6, "max_positions": SEQ, "pool_frames": 16, "check_every": 4096, "shard_tables": True}
    args.update(pass_clock=True, sync_before_read=False, prefill_grid=512)
    if form == "dfly2":
        if not _have_drafter():
            pytest.skip("HY4_DFLY2_WEIGHTS (the drafter's conversion), HY4_DFLY_SHARD")
        monkeypatch.setenv("HY4_DM_WALK", "1")
        monkeypatch.setenv("HY4_DM_PACK", "1")
        args.update(dfly2="bf16", block_max=7)
        if ck.mtp_layers:  # (the preview's backbone with Hy4's drafter: the mechanical configuration)
            args["dfly2_mechanical"] = True
    monkeypatch.setenv(MODEL_ARGS_ENV, json.dumps(args))
    monkeypatch.delenv(MODEL_ENV, raising=False)
    monkeypatch.delenv("HY4_RING_EXTRA", raising=False)
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():
        pytest.skip(stack_eps_differs())
    engine = HYV4BoardEngine.initialize_vllm_model(None, mesh_device, 8, SEQ)
    try:
        stamp = engine.model.dm.stamp
        logger.info(f"HY4_BEO {form} on {ck.name}: max_block {engine.max_block} walk {engine.walk} stamp {stamp}")
        assert (stamp.get("model") or {}).get("name") == ck.name, stamp
        assert engine.pool_frames == 16 and engine.max_context == SEQ and engine.rows == 8
        if form == "plain":
            assert engine.max_block == 1 and not engine.drafts_on_device and engine.validity is None
        else:
            assert engine.drafts_on_device and engine.walk and engine.validity is not None
            assert engine.block_max == 7 and engine.max_block == 7 and engine.model.dfly
            assert engine.model.draft_steps is None and stamp.get("form") == "dfly2", stamp
    finally:
        engine.close()
