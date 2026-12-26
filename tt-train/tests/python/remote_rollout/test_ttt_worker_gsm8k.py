# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Determinism check for the data-parallel TTTRolloutSampler.

One GSM8K question, replicated 16x, generated greedily (temperature 0) on a [1, 2]
mesh (8 completions per submesh). All 16 completions must be identical -- otherwise the
two submeshes decoded differently for the same input. Single process, no MPI/bridge.

Targets Blackhole (runs on any >=2-chip BH host, e.g. a subset of a BH loudbox).

Run (needs >= 2 chips + HF_TOKEN):
    cd tt-train/tests/python/remote_rollout
    python3 -m pytest -s test_ttt_worker_gsm8k.py
"""

from __future__ import annotations

import gc

import pytest
from transformers import AutoTokenizer

MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"  # not gated
MESH_SHAPE = (1, 2)  # data_parallel = 2 submeshes
PER_SUBMESH_BATCH = 16  # global batch = 2 * 16 = 32
NUM_COMPLETIONS = 32
MAX_NEW_TOKENS = 256

# GSM8K train split, first example.
GSM8K_QUESTION = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?"
)


@pytest.mark.requires_device
@pytest.mark.multi_device
@pytest.mark.timeout(0)
def test_16_greedy_completions_are_identical(skip_if_host_too_small):
    import ttnn

    from _ttt_sampler_utils import _TRACE_REGION_SIZE, build_sampler
    from ttml.trainers.grpo_trainer.grpo_ttml_model import PINNED_REVISIONS

    skip_if_host_too_small(MESH_SHAPE, "the data-parallel sampler")

    # BH rejects DispatchCoreType.ETH, so let ttnn pick the arch default here
    # (WORKER + COL on Blackhole).
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*MESH_SHAPE),
        trace_region_size=_TRACE_REGION_SIZE,
    )
    sampler = None
    try:
        sampler = build_sampler(mesh_device, dummy_weights=False, max_batch_size=PER_SUBMESH_BATCH)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REVISIONS[MODEL_ID])
        # return_dict=False keeps the transformers 5.x return type as a flat
        # list of ints (the 4.x default). The worker expects list-of-ints prompts.
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": GSM8K_QUESTION}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )

        completions = sampler.generate_tokens(
            [prompt_ids] * NUM_COMPLETIONS,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        assert len(completions) == NUM_COMPLETIONS, f"expected {NUM_COMPLETIONS} completions, got {len(completions)}"
        print(f"\n[gsm8k] Q: {GSM8K_QUESTION}")
        print(
            f"[gsm8k] completion[0] ({len(completions[0])} tok): {tokenizer.decode(completions[0], skip_special_tokens=True)!r}\n"
        )

        for i in range(1, NUM_COMPLETIONS):
            assert completions[i] == completions[0], (
                f"completion {i} differs from completion 0 at temperature 0 "
                f"(lens {len(completions[i])} vs {len(completions[0])}) -> submeshes diverged"
            )
    finally:
        if sampler is not None:
            sampler.close()
        sampler = None
        gc.collect()
        ttnn.close_mesh_device(mesh_device)
