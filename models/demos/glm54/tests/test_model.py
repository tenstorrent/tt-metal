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
from models.demos.glm54.tt.generator_vllm import GLM54ForCausalLM
from models.demos.glm54.tt.model import FunctionalModel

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
    """The prefill after every pass and its logits; then, through the vLLM adapter, a prompt and decode of the rest."""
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
    adapter, users, results = GLM54ForCausalLM(model), model.users, {"prefill": pcc}
    # the users have different parts of the text as their prompts
    ends = torch.tensor([len(ids) - STEPS - 5 * user for user in range(users)])
    want = torch.stack([golden["logits"][end - 1 : end + STEPS] for end in ends])
    adapter.warmup_model_prefill()
    for traced in (False, True):  # as vLLM calls it: the prompts, then token after token
        adapter.warmup_model_decode(enable_trace=traced)
        rows, order = [adapter.prefill_forward(ids.expand(users, -1), [0] * users, ends)], torch.arange(users)
        start = time.perf_counter()
        for i in range(STEPS):
            remap = None
            if i == STEPS // 2 and users > 1:  # vLLM can move the users to other rows
                order, remap = order.flip(0), list(reversed(range(users)))
            at = (ends + i)[order]
            out = adapter.decode_forward(ids[at][:, None], at, enable_trace=traced, slot_remap=remap)
            rows.append(out[order.argsort()])
        speed = STEPS / (time.perf_counter() - start)
        got, name = torch.cat(rows, dim=1), "traced decode" if traced else "decode"
        results[name] = min(comp_pcc(a, b)[1] for a, b in zip(want, got, strict=True))
        same = (got.argmax(-1) == want.argmax(-1)).float().mean().item()
        logger.info(
            f"GLM54_MODEL {name} logits, {users} users: lowest PCC {results[name]}, same best token {same:.4f}, "
            f"{speed:.2f} tok/s for each user"
        )
    adapter.release_persistent_capture()
    assert min(results.values()) >= limit, results


@pytest.mark.parametrize("users", [1, 4, 20])
def test_part(mesh_device, users):
    """The dense layers, one sparse layer, two loop layers in both cycles, the gates and the head"""
    checkpoint, layers = Checkpoint(MODEL), [0, 1, 2, 3, 26, 27]
    golden = run(checkpoint, book_ids(MODEL, TOKENS), layers)
    cache = None if CACHE is None else Path(CACHE)
    model = FunctionalModel(mesh_device, checkpoint, max_seq=TOKENS + 32, users=users, layers=layers, cache=cache)
    compare(model, golden, limit=0.999)


@pytest.mark.skipif(GOLDEN is None or not Path(GOLDEN).exists(), reason="GLM54_GOLDEN is not there")
def test_full(mesh_device):
    checkpoint, golden = Checkpoint(MODEL), torch.load(GOLDEN)
    model = FunctionalModel(mesh_device, checkpoint, max_seq=len(golden["ids"]) + 96, cache=CACHE and Path(CACHE))
    compare(model, golden, limit=0.98)
    _, new = model.generate(golden["ids"], 64)
    from tokenizers import Tokenizer

    logger.info(f"GLM54_TEXT {Tokenizer.from_file(str(Path(MODEL) / 'tokenizer.json')).decode(new.tolist())!r}")
