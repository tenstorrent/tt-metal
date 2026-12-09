# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The IN-PLACE PrefillDecodeModel (the stack's caches read by the slot: 8 rows, no frame table, no pool) as the
reference of the workbench + pool form: prompts of several lengths, each prefilled into a row of its own and decoded
one step ALONE; the first token and the step's logits saved for fused/serve/tests/test_board_engine.py's golden stage
(HY4_BE_INPLACE_FILE), which sends the same prompts through the workbench and the pool.

    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x        (board only: the mock builds no stack)

Env: HY4_DM_LAYERS, HY4_DM_SPLIT, HY4_PDM_SHARED, HY4_IP_MAX_SEQ (16384), HY4_IP_LENGTHS, HY4_IP_FILE. The prompts are
prefixes of the 3,000-token golden's prompt repeated (tests/test_prefill_decode_model.py's "first"). Lines: HY4_IP.
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MAX_SEQ = int(os.environ.get("HY4_IP_MAX_SEQ", "16384"))
LENGTHS = [int(v) for v in os.environ.get("HY4_IP_LENGTHS", "1000,3000,4000,5000,8000,8100,9000,12000").split(",")]
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
FILE = Path(os.environ.get("HY4_IP_FILE", f"generated/hy4_preview/logs/g50e_inplace_L{TD.LAYERS}.pt"))

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def prompts():
    long = TD.golden_of(3000)
    ids, n = [int(t) for t in long["input_ids"]], long["meta"]["prompt_len"]
    base = ids[:n] * (max(LENGTHS) // n + 1)
    return {length: base[:length] for length in LENGTHS}


@galaxy
@pytest.mark.timeout(0)
def test_inplace_reference(mesh_device):
    if is_mock():
        pytest.skip("the mock builds no prefill stack")
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    assert len(LENGTHS) <= ROWS and max(LENGTHS) < MAX_SEQ
    model = PrefillDecodeModel(
        mesh_device, layers=TD.LAYERS, max_positions=MAX_SEQ, keep_logits=True, mlp_split=os.environ.get("HY4_DM_SPLIT", "tp8g4"),
        shared_layers=SHARED,
    )  # fmt: skip
    try:
        out = {}
        for row, (length, prompt) in enumerate(prompts().items()):
            model.reset_row(row)
            for start in range(0, length, model.prefill_chunk):
                model.prefill(row, prompt, start, min(start + model.prefill_chunk, length))
            model.reset_row(row, keep=length - 1)
        for row, (length, prompt) in enumerate(prompts().items()):  # (after every prefill: each row alone in its pass)
            tokens = [prompt[-1] if r == row else None for r in range(ROWS)]
            positions = [length - 1 if r == row else 0 for r in range(ROWS)]
            ids = model.step(tokens, positions)
            out[length] = {"token": ids[row], "logits": model.read_logits()[row].clone()}
        assert not model.status(), model.status()
        FILE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"layers": TD.LAYERS, "shared": SHARED, "max_seq": MAX_SEQ, "rows": out}, FILE)
        logger.info(
            f"HY4_IP in-place PrefillDecodeModel [{TD.LAYERS} layers, {MAX_SEQ} positions a row, shared {SHARED}]: first tokens "
            f"{ {length: v['token'] for length, v in out.items()} } -> {FILE}"
        )
    finally:
        model.close()
