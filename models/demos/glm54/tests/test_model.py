# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 on the 8x4 mesh against the full CPU reference, with the published weights.

    python -m models.demos.glm54.reference.stack $GLM54_HF_MODEL $GLM54_GOLDEN            # once, on the CPU
    GLM54_HF_MODEL=... GLM54_GOLDEN=... GLM54_CACHE=<folder> pytest models/demos/glm54/tests/test_model.py

``test_part`` runs six layers and computes its own reference. ``test_full`` needs all weights and the reference file.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.glm53_flash.tt.mesh import mesh_device_params
from models.demos.glm54.reference.stack import book_ids, run
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.model import DecodeTrace, FunctionalModel

MODEL, GOLDEN, CACHE = (os.environ.get(f"GLM54_{name}") for name in ("HF_MODEL", "GOLDEN", "CACHE"))
TOKENS, STEPS = 160, 16
TRACE_BYTES = 400_000_000

pytestmark = [
    pytest.mark.skipif(MODEL is None, reason="GLM54_HF_MODEL is not set"),
    pytest.mark.parametrize(
        "mesh_device, device_params",
        [pytest.param((8, 4), mesh_device_params(8, 4, trace_region_size=TRACE_BYTES), id="8x4")],
        indirect=True,
    ),
]


def compare(model: FunctionalModel, golden: dict[str, torch.Tensor], limit: float) -> None:
    """The prefill after every pass and the logits; then a prefill of a part and decode of the rest."""
    ids, passes = golden["ids"], []

    def on_pass(p, x):
        _, pcc = comp_pcc(
            golden["passes"][len(passes)].float(),
            ttnn.to_torch(ttnn.get_device_tensors(x)[0])[0, 0, : len(ids)].float(),
        )
        passes.append(pcc)
        logger.info(f"GLM54_MODEL pass {len(passes) - 1} layer {p.layer} cycle {p.cycle}: PCC {pcc}")

    logits = model.forward(ids, 0, on_pass)
    _, pcc = comp_pcc(golden["logits"], logits)
    best = golden["logits"].argmax(-1)
    same = (logits.argmax(-1) == best).float().mean().item()
    logger.info(f"GLM54_MODEL logits: PCC {pcc}, same best token {same:.4f}")
    split = len(ids) - STEPS
    model.forward(ids[:split], 0)
    decoded = torch.cat([model.forward(ids[i : i + 1], i) for i in range(split, len(ids))])
    _, pcc_decode = comp_pcc(golden["logits"][split:], decoded)
    same_decode = (decoded.argmax(-1) == best[split:]).float().mean().item()
    logger.info(f"GLM54_MODEL decode logits: PCC {pcc_decode}, same best token {same_decode:.4f}")
    trace = DecodeTrace(model, int(ids[split]), split)
    start = time.perf_counter()
    replayed = torch.stack([trace(int(ids[i]), i) for i in range(split, len(ids))])
    seconds = (time.perf_counter() - start) / STEPS
    trace.release()
    _, pcc_trace = comp_pcc(golden["logits"][split:], replayed)
    logger.info(
        f"GLM54_MODEL traced decode logits: PCC {pcc_trace}, {len(model.passes)} passes, {1 / seconds:.2f} tok/s"
    )
    assert min(pcc, pcc_decode, pcc_trace) >= limit


def test_part(mesh_device):
    """The dense layers, one sparse layer, two loop layers in both cycles, the gates and the head"""
    checkpoint, layers = Checkpoint(MODEL), [0, 1, 2, 3, 26, 27]
    golden = run(checkpoint, book_ids(MODEL, TOKENS), layers)
    cache = None if CACHE is None else Path(CACHE)
    model = FunctionalModel(mesh_device, checkpoint, max_seq=TOKENS + 32, layers=layers, cache=cache)
    compare(model, golden, limit=0.999)


@pytest.mark.skipif(GOLDEN is None or not Path(GOLDEN).exists(), reason="GLM54_GOLDEN is not there")
def test_full(mesh_device):
    checkpoint, golden = Checkpoint(MODEL), torch.load(GOLDEN)
    model = FunctionalModel(mesh_device, checkpoint, max_seq=len(golden["ids"]) + 96, cache=CACHE and Path(CACHE))
    compare(model, golden, limit=0.98)
    _, new = model.generate(golden["ids"], 64)
    from tokenizers import Tokenizer

    logger.info(f"GLM54_TEXT {Tokenizer.from_file(str(Path(MODEL) / 'tokenizer.json')).decode(new.tolist())!r}")
