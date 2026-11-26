# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Inputs, reference activations and layouts for the language model tests.

The prompt is the shared driving prompt, its image rows holding the reference vision
tower's tokens. Decode tests decode ``<|traj_future_start|>`` after it, the token every
chain of thought ends with. Each module test feeds the TTNN module the reference's own
input to that module.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import decode_position, mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.text import LanguageModel
from models.experimental.alpamayo2_edge.tests.common import (
    driving_prompt,
    prompt_config,
    reference_model,
    text_config,
)
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_ROWS,
    KV_PAGE_ROWS,
    PREFILL_INPUT_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    PREFILL_ROW_ALIGN,
    prefill_chunk_spans,
    prefill_rows,
    decode_norm_kwargs,
    decode_residual_memory_config,
)
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, host_prefill_tables
from models.experimental.alpamayo2_edge.weights import text_state_dicts

MODES = ["prefill", "decode"]
# Logits at full depth measure 0.9996 after a prompt and 0.9984 or more through the chain of thought.
LOGITS_PCC = 0.99


def text_state_dict() -> dict:
    return text_state_dicts(text_config())[0]


def lm_head_state_dict() -> dict:
    return text_state_dicts(text_config())[1]


def reference_lm() -> LanguageModel:
    return reference_model().language_model


@dataclass(frozen=True)
class PromptAndToken:
    ids: torch.Tensor  # [S + 1]: the prompt, then the decoded token
    positions: torch.Tensor  # [3, S + 1]
    prompt_len: int  # S


@lru_cache
def prompt_and_next_token() -> PromptAndToken:
    prompt = driving_prompt()
    prompt_len = len(prompt)
    return PromptAndToken(
        ids=torch.cat([prompt.input_ids, torch.tensor([prompt_config().future_start_id])]),
        positions=torch.cat(
            [prompt.position_ids, torch.full((3, 1), decode_position(prompt_len, prompt.rope_delta))], dim=1
        ),
        prompt_len=prompt_len,
    )


@lru_cache
@torch.no_grad()
def reference_input_embeddings() -> torch.Tensor:
    """Language model inputs ``[S + 1, hidden]`` of the prompt and the decoded token."""
    decoded = reference_lm().model.embed_tokens(prompt_and_next_token().ids[-1:])
    return torch.cat([reference_model().prompt_embeddings(driving_prompt()), decoded])


def mode_rows(x: torch.Tensor, mode: str) -> torch.Tensor:
    """The prompt rows of ``x`` in prefill, the decoded token's row in decode."""
    prompt_len = prompt_and_next_token().prompt_len
    return x[:prompt_len] if mode == "prefill" else x[prompt_len:]


def norm_kwargs(mode: str, device) -> dict:
    """``TtTextRMSNorm``'s layout arguments for a mode's activations, as the decoder layer passes them."""
    if mode == "prefill":
        return {"memory_config": PREFILL_MEMORY_CONFIG}
    return decode_norm_kwargs(device, text_config().hidden_size)


def rows_to_device(x: torch.Tensor, device, mode: str) -> ttnn.Tensor:
    """``[n, d]`` -> ``[1, 1, rows, d]`` bf16 tiles: prefill pads the prompt to the rows it runs and
    keeps it where the language model reads its input, decode pads one token to its rows and shards
    them as the decode residual."""
    rows = prefill_rows(x.shape[0]) if mode == "prefill" else DECODE_ROWS
    x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
    return ttnn.from_torch(
        x[None, None],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=(
            PREFILL_INPUT_MEMORY_CONFIG if mode == "prefill" else decode_residual_memory_config(device, x.shape[-1])
        ),
    )


def rows_to_host(x: ttnn.Tensor, rows: int) -> torch.Tensor:
    return ttnn.to_torch(x).reshape(-1, x.shape[-1])[:rows].float()


def prompt_chunks(device, prompt_len: int) -> list[PrefillChunk]:
    """The prefill chunks of the shared test prompt's first ``prompt_len`` rows, with their rotary
    tables in DRAM."""
    rows = prefill_rows(prompt_len)
    cos, sin = host_prefill_tables(text_config(), prompt_and_next_token().positions[:, :prompt_len], rows)

    def upload(t):
        return ttnn.to_device(t, device, memory_config=PREFILL_INPUT_MEMORY_CONFIG)

    return [
        PrefillChunk(start, chunk_rows, upload(c), upload(s))
        for (start, chunk_rows), c, s in zip(prefill_chunk_spans(rows), cos, sin, strict=True)
    ]


def run_prefill(x: torch.Tensor, device, forward: Callable[[ttnn.Tensor, PrefillChunk], ttnn.Tensor]) -> torch.Tensor:
    """``forward`` on each prefill chunk of the prompt rows ``x`` ``[S, d]`` in order, each chunk in the
    prefill's L1 layout as the language model runs it; the outputs' prompt rows on host."""
    prompt_len = x.shape[0]
    x = torch.nn.functional.pad(x, (0, 0, 0, prefill_rows(prompt_len) - prompt_len))
    outputs = []
    for chunk in prompt_chunks(device, prompt_len):
        rows = x[chunk.start : chunk.start + chunk.rows]
        out = forward(
            ttnn.from_torch(
                rows[None, None],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=PREFILL_MEMORY_CONFIG,
            ),
            chunk,
        )
        outputs.append(rows_to_host(out, chunk.rows))
    return torch.cat(outputs)[:prompt_len]


def run_rows(x: torch.Tensor, device, mode: str, forward: Callable[[ttnn.Tensor], ttnn.Tensor]) -> torch.Tensor:
    """A row-wise module's ``forward`` on ``x`` ``[n, d]`` in ``mode``: chunk by chunk in prefill."""
    if mode == "prefill":
        return run_prefill(x, device, lambda rows, _chunk: forward(rows))
    return rows_to_host(forward(rows_to_device(x, device, mode)), x.shape[0])


@lru_cache
@torch.no_grad()
def reference_layer_inputs(layer: int = 0) -> dict[str, torch.Tensor]:
    """Inputs of ``layer``'s modules over the prompt and the decoded token, keyed by module name.

    One causal pass over all of them gives the decoded token the activations it gets after
    prefilling the prompt; it stops at ``layer``.
    """
    decoders = reference_lm().model.layers
    cos, sin = mrope_cos_sin(text_config(), prompt_and_next_token().positions)
    x = reference_input_embeddings()
    for decoder in decoders[:layer]:
        x = decoder(x, cos, sin)
    captured = {}

    def capture(name):
        def hook(_module, args):
            captured[name] = args[0]

        return hook

    hooks = [
        getattr(decoders[layer], name).register_forward_pre_hook(capture(name))
        for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
    ]
    try:
        decoders[layer](x, cos, sin)
    finally:
        for hook in hooks:
            hook.remove()
    return captured


def cache_len(prompt_len: int) -> int:
    """KV cache rows for a prompt and its decoded token: the prefill rows plus ``PREFILL_ROW_ALIGN``
    rows, so a token decoded after a prompt that fills its padded rows still has a row, in whole cache pages."""
    return math.ceil((prefill_rows(prompt_len) + PREFILL_ROW_ALIGN) / KV_PAGE_ROWS) * KV_PAGE_ROWS


def cache_index(index: int, device) -> ttnn.Tensor:
    return ttnn.to_device(TtLayerKVCache.host_index(index), device)


def decode_cos_sin(device) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The decoded token's rotary ``cos``, ``sin``, as the decode modules take them."""
    inputs = prompt_and_next_token()
    position = int(inputs.positions[0, inputs.prompt_len])
    rope = TtDecodeRope(device, text_config(), position + 1)
    return rope.cos_sin(ttnn.to_device(TtDecodeRope.host_position(position), device))


def decode_token(token: int, device) -> ttnn.Tensor:
    return ttnn.to_device(TtLanguageModel.host_token(token), device)


def fill_cache(cache: TtLayerKVCache, keys: torch.Tensor, values: torch.Tensor):
    """Writes ``[kv_heads, rows, head_dim]`` keys and values into ``cache``'s first rows, zeros after."""
    for host, device_tensor in ((keys, cache.keys), (values, cache.values)):
        padded = torch.nn.functional.pad(host, (0, 0, 0, device_tensor.shape[2] - host.shape[1]))[None]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), device_tensor
        )
