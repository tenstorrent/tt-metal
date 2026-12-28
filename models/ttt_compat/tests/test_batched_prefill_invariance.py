# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where batched prefill chooses kernels per user, each prompt's logits and KV cache must be bit-identical to the same
prompt prefilled alone, whatever it is batched with. Runs where ModelArgs.batched_prefill_per_user_kernels is set."""
import bz2
import os

import pytest
import torch

import ttnn
from models.ttt_compat.tt.common import PagedAttentionConfig, create_tt_model, get_base_model_name
from models.ttt_compat.tt.generator import Generator
from models.ttt_compat.tt.model_config import (
    DecodersPrecision,
    batched_prefill_uses_per_user_kernels,
    determine_device_name,
)

MAX_BATCH = 32
NUM_BLOCKS = 1024


@torch.no_grad()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("users, bucket", [(4, 128), (16, 128), (2, 1024)], ids=["4x128", "16x128", "2x1024"])
def test_batched_prefill_matches_single_user_prefill(mesh_device, users, bucket, reset_seeds):
    model_name = get_base_model_name(os.getenv("HF_MODEL", "").strip("/").split("/")[-1])
    device_name = determine_device_name(mesh_device)
    if not batched_prefill_uses_per_user_kernels(model_name, device_name):
        pytest.skip(f"{model_name} on {device_name} keeps the flattened kernel choice")
    paged_attention_config = PagedAttentionConfig(block_size=32, max_num_blocks=NUM_BLOCKS)
    model_args, tt_model, kv_cache, _ = create_tt_model(
        mesh_device,
        instruct=True,
        max_batch_size=MAX_BATCH,
        optimizations=lambda args: DecodersPrecision.performance(args.n_layers, args.model_name),
        max_seq_len=1024,
        paged_attention_config=paged_attention_config,
        dtype=ttnn.bfloat8_b,
        num_layers=2,
    )
    assert model_args.batched_prefill_per_user_kernels
    generator = Generator([tt_model], [model_args], mesh_device, tokenizer=model_args.tokenizer)
    page_table = torch.arange(NUM_BLOCKS, dtype=torch.int32).reshape(MAX_BATCH, NUM_BLOCKS // MAX_BATCH)

    with bz2.open(os.path.join(os.path.dirname(__file__), "tale-of-two-cities.txt.bz2"), "rt", encoding="utf-8") as f:
        text_tokens = model_args.encode_prompt(f.read(), instruct=False)
    # Distinct prompts of distinct lengths, all in the same padded bucket.
    lens = [bucket - (bucket // 32) * i % (bucket // 2) for i in range(users)]
    tokens = torch.zeros(users, bucket, dtype=torch.long)
    for i, n in enumerate(lens):
        tokens[i, :n] = torch.tensor(text_tokens[1000 * i : 1000 * i + n])

    def prefill(batched):
        model_args.disable_batched_prefill = not batched
        out = generator.prefill_forward_text(
            tokens,
            page_table=page_table[:users],
            kv_cache=[kv_cache],
            prompt_lens=lens,
            empty_slots=list(range(users)),
            enable_trace=False,
            warmup_prefill=False,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        rows = page_table[:users].flatten().long()
        cache = [ttnn.to_torch(kv_cache[layer][kv])[rows] for layer in (0, len(kv_cache) - 1) for kv in (0, 1)]
        return out.reshape(users, -1).clone(), cache

    single_logits, single_cache = prefill(batched=False)
    batched_logits, batched_cache = prefill(batched=True)

    for user in range(users):
        assert torch.equal(
            batched_logits[user], single_logits[user]
        ), f"user {user} (length {lens[user]}) logits differ"
    names = ["first layer K", "first layer V", "last layer K", "last layer V"]
    for name, single, batched in zip(names, single_cache, batched_cache):
        assert torch.equal(batched, single), f"{name} cache differs"
