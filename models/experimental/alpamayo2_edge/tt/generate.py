# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Chain-of-Causation generation: TT prefill and per-token TT decode, with sampling and stop logic on the host.

The loop follows the official `Alpamayo2Edge.sample_trajectories_from_data`: rows keep decoding past their own
anchor (`<|traj_future_start|>`) until every row has one, and one more step caches the last anchor, so the cache
ends at the longest prefix for the action expert.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TokenIds
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS, find_anchor_offsets, sample
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache, TtLanguageModel
from models.experimental.alpamayo2_edge.tt.utils import round_up
from models.tt_dit.encoders.transformer import MAX_CHUNK_SIZE
from models.tt_dit.utils import tensor


# Fills each row's ids after its first anchor, as upstream's `generated_ids`; no token has this id.
PAST_ANCHOR = -1


@dataclass
class CotResult:
    # [B, T] generated ids, `PAST_ANCHOR` after each row's first anchor; the last column is the latest row's anchor.
    tokens: torch.Tensor
    offsets: torch.Tensor  # [B] prompt length + index of each row's first anchor + 1
    # [B, T, V] fp32 raw logits each step drew from; past a row's anchor, those of the id it decoded and cached.
    logits: torch.Tensor | None
    # The B-sample cache, positioned at the largest offset; owned by the caller, who deallocates it. The expert writes
    # its action rows past that prefix, so the LM cannot decode from it after the flow. None once released.
    cache: AlpamayoCache | None


# The decode's `nlp_create_qkv_heads_decode` takes at most 32 rows.
MAX_SAMPLES = 32


def _supported_batch(batch: int) -> bool:
    # tt_dit's decode attention also lays the batch out on a core range of fewer than 8 or a multiple of 8 cores.
    return 0 < batch <= MAX_SAMPLES and (batch < 8 or batch % 8 == 0)


def _out_of_vocab(ids: torch.Tensor, vocab: int) -> bool:
    return ids.numel() > 0 and bool((ids.min() < 0) | (ids.max() >= vocab))


def check_generation_args(
    inp: ModelInputs,
    *,
    tokens: TokenIds,
    vocab: int,
    image_rows: int,
    num_samples: int,
    max_new_tokens: int,
    forced: torch.Tensor | None,
) -> None:
    """Raises `ValueError` on arguments `generate_cot` cannot run, before any device work.

    Args:
        vocab: The LM's vocabulary size.
        image_rows: Rows of vision embeddings the prompt's image tokens take, in order.
    """
    ids = inp.input_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or not bool(inp.attention_mask.all()):
        msg = "generation takes a single unpadded prompt of at least one token"
        raise ValueError(msg)
    prompt_len = ids.shape[1]
    if tuple(inp.position_ids.shape) != (3, 1, prompt_len):
        msg = f"position_ids must be [3, 1, {prompt_len}] for the prompt, got {list(inp.position_ids.shape)}"
        raise ValueError(msg)
    if tuple(inp.rope_deltas.shape) != (1, 1):
        msg = f"rope_deltas must be [1, 1] for the prompt, got {list(inp.rope_deltas.shape)}"
        raise ValueError(msg)
    # The device embedding has no bounds check, and a negative id wraps when cast to uint32.
    if _out_of_vocab(ids, vocab):
        msg = f"input_ids must be in [0, {vocab}), got ids from {int(ids.min())} to {int(ids.max())}"
        raise ValueError(msg)
    patch_rows = int(inp.image_grid_thw.prod(-1).sum())
    if inp.patches.shape[0] != patch_rows:
        msg = f"{inp.patches.shape[0]} patch rows for image grids of {patch_rows} patches"
        raise ValueError(msg)
    if not _supported_batch(num_samples):
        msg = f"num_samples must be in [1, 8) or a multiple of 8 up to {MAX_SAMPLES}, got {num_samples}"
        raise ValueError(msg)
    if max_new_tokens < 1:
        msg = f"max_new_tokens must be positive, got {max_new_tokens}"
        raise ValueError(msg)
    if forced is not None:
        if forced.ndim != 2 or forced.shape[0] != num_samples:
            msg = f"forced CoT must be [num_samples={num_samples}, T], got {list(forced.shape)}"
            raise ValueError(msg)
        if _out_of_vocab(forced, vocab):
            msg = f"forced CoT ids must be in [0, {vocab}), got ids from {int(forced.min())} to {int(forced.max())}"
            raise ValueError(msg)
    # The device embedding scatters the vision rows into the image tokens without a bounds check.
    image_tokens = int((inp.input_ids == tokens.image).sum())
    if image_tokens != image_rows:
        msg = f"{image_tokens} image tokens for {image_rows} vision embeddings"
        raise ValueError(msg)
    # The decode rotates each new token at cache position + rope_deltas with a 1D table, which continues the
    # prompt's M-RoPE only when the prompt's last token sits at S - 1 + rope_deltas on all three axes.
    last = inp.position_ids[:, 0, -1]
    if not bool((last == prompt_len - 1 + inp.rope_deltas[0, 0]).all()):
        msg = f"the prompt's last M-RoPE positions {last.tolist()} do not continue as S - 1 + rope_deltas"
        raise ValueError(msg)
    # The decode looks up that rotation without a bounds check. The processor's positions start at 0 and image tokens
    # make rope_deltas <= 0; with the continuation above, that puts every lookup in [1, S + max_new_tokens), inside
    # the cache.
    first, delta = int(inp.position_ids.min()), int(inp.rope_deltas[0, 0])
    if first < 0 or delta > 0:
        msg = f"M-RoPE positions must start at 0 or later and rope_deltas must be <= 0, got {first} and {delta}"
        raise ValueError(msg)


def generate_cot(
    lm: TtLanguageModel,
    inp: ModelInputs,
    vision_embeds: ttnn.Tensor,
    *,
    tokens: TokenIds,
    cache: AlpamayoCache,
    num_samples: int = 1,
    forced: torch.Tensor | None = None,
    seed: int = 0,
    max_new_tokens: int = MAX_NEW_TOKENS,
    return_logits: bool = False,
) -> CotResult:
    """Prefills the prompt into `cache`, then samples (or teacher-forces) `num_samples` CoTs to their anchors.

    Args:
        lm: The language model, with its weights loaded.
        inp: A single unpadded prompt.
        vision_embeds: `[V, hidden]` embeddings of the prompt's image tokens, in order.
        tokens: The checkpoint's special token ids.
        cache: An empty single-sequence cache. With `num_samples` > 1 the samples continue in a repeated copy and
            `cache` is deallocated after the prefill; `CotResult.cache` is the one to use and free. Any error
            deallocates the cache in use before it propagates.
        forced: `[num_samples, T]` ids taken in place of sampling.
        seed: Seeds the sampling generator.
        max_new_tokens: Most tokens generated per row; an anchor drawn on the last one is still cached.
        return_logits: Keeps the raw logits of every step.

    Returns:
        The ids up to each row's first anchor, `PAST_ANCHOR` after it. The cache holds the ids each row decoded past
        its anchor while it waited for the latest one; `CotResult.offsets` keeps the expert from attending to them.

    Raises:
        ValueError: Anything `check_generation_args` rejects, a `cache` too small for the padded prompt and
            `max_new_tokens`, or a row with no anchor after `max_new_tokens` tokens or at the end of `forced`.
    """
    try:
        check_generation_args(
            inp,
            tokens=tokens,
            vocab=lm.config.vocab_size,
            image_rows=vision_embeds.shape[0],
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            forced=forced,
        )
        prompt_len = inp.input_ids.shape[1]
        rope_deltas = inp.rope_deltas[:, 0].repeat_interleave(num_samples)
        # The LM's part of `AlpamayoCache.size_for`: the prefill writes the prompt padded to a chunk, and the decode
        # appends up to `max_new_tokens` rows. The decode's rope index, position + rope_deltas, stays below its row:
        # `check_generation_args` keeps rope_deltas <= 0.
        needed = max(round_up(prompt_len, MAX_CHUNK_SIZE), prompt_len + max_new_tokens)
        if needed > cache.size:
            msg = f"a {cache.size}-row cache cannot hold {prompt_len} prompt and {max_new_tokens} new tokens"
            raise ValueError(msg)

        device = lm.device
        anchor = tokens.future_start
        logits = lm.prefill(
            tensor.from_torch(inp.input_ids, device=device, dtype=ttnn.uint32),
            positions=tensor.from_torch(inp.position_ids.float(), device=device, dtype=ttnn.float32),
            vision_embeds=vision_embeds,
            vision_mask=tensor.from_torch(inp.input_ids == tokens.image, device=device),
            cache=cache,
        )
        step_logits = tensor.to_torch(logits).float().expand(num_samples, -1)
        if num_samples > 1:
            prefill_cache, cache = cache, cache.repeat_to(num_samples)
            prefill_cache.deallocate()

        tt_rope_offset = tensor.from_torch(
            rope_deltas.to(torch.int32), device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT
        )

        def decode(ids: torch.Tensor) -> torch.Tensor:
            out = lm.decode_step(
                tensor.from_torch(ids, device=device, dtype=ttnn.uint32), cache=cache, rope_offset=tt_rope_offset
            )
            return tensor.to_torch(out).float()[:num_samples]

        generator = torch.Generator().manual_seed(seed)
        generated, kept_logits = [], []
        found = torch.zeros(num_samples, dtype=torch.bool)
        # A drawn token is cached by the decode step that consumes it.
        uncached = None
        while True:
            if forced is None:
                next_ids = sample(step_logits, tokens=tokens, generator=generator)
            elif len(generated) < forced.shape[1]:
                next_ids = forced[:, len(generated)].long()
            else:
                rows = (~found).nonzero(as_tuple=True)[0].tolist()
                msg = (
                    f"No <traj_future_start> token found in generated rows {rows}: "
                    f"the forced CoT ran out after {len(generated)} tokens."
                )
                raise ValueError(msg)
            generated.append(next_ids)
            if return_logits:
                kept_logits.append(step_logits)
            found |= next_ids == anchor
            if len(generated) >= max_new_tokens:
                # Out of budget: the token just drawn is not cached yet.
                uncached = next_ids
                break
            step_logits = decode(next_ids)
            if found.all():
                # The latest anchor is cached; the logits of this step are not used.
                break

        generated = torch.stack(generated, dim=1)
        offsets = find_anchor_offsets(generated, anchor) + prompt_len
        if uncached is not None:
            # Every row has its anchor, and the last one was drawn on the final step: it is the latest anchor.
            decode(uncached)

        # The cache keeps the ids a row decoded past its anchor while it waited for the others; the expert masks them.
        past_anchor = torch.arange(generated.shape[1]) >= (offsets - prompt_len)[:, None]
        return CotResult(
            tokens=generated.masked_fill(past_anchor, PAST_ANCHOR),
            offsets=offsets,
            logits=torch.stack(kept_logits, dim=1) if return_logits else None,
            cache=cache,
        )
    except BaseException:
        cache.deallocate()
        raise
