# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text stack: token embedding, 12 decoder layers (GDN / gated full attention alternating), final norm.

Equivalent to HF `Qwen3_5TextModel.forward` for text-only inputs (`last_hidden_state`).

Host boundary (`prepare_inputs`, `to_torch`) vs device forward (`forward`):
  prepare_inputs(input_ids [B, L], attention_mask [B, L] | None, position_ids [3, B, L] | None)
      Pads every row to S_pad = round_up(L, 32) and uploads, once per call:
        input_ids        uint32 [B, S_pad] ROW_MAJOR
        position_ids     uint32 [3, B*S_pad] ROW_MAJOR (T/H/W axes; text: arange on all three)
        cu_window_seqlens uint32 [W] ROW_MAJOR, block-diagonal windows for full attention
        gdn_token_mask   bfloat16 [1, 1, B*S_pad, 1] TILE, only when B > 1 and a row is padded
        key_bias         float32 [B, 1, 1, S_pad] TILE, -1e9 on key padding, only when a row is padded
      token_chunk (default PrecisionConfig.token_chunk = 16384): GDN recurrence step / MLP row block
      for long sequences; exact (state and conv history carried), bounds DRAM to the chunk.
      attention_mask must be right-padded (1...1 0...0 per row), as the tokenizer produces.
  forward(inputs) -> [1, 1, B*S_pad, hidden] TILE, residual dtype (float32). Every op runs on device;
      RoPE cos/sin are gathered on device from position_ids.
  to_torch(out, inputs) -> torch [B, L, hidden] float32 (rows past each sequence's length are padding).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig, round_up
from models.demos.pplx_embed_v2_context.tt.decoder_layer import DecoderLayer
from models.demos.pplx_embed_v2_context.tt.embedding import Embedding
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.rope import RotaryEmbedding
from models.demos.pplx_embed_v2_context.tt.weights import require, substate

KEY_PAD_BIAS = -1.0e9  # added to the attention scores of padded keys (exp underflows to exactly 0)


@dataclass
class TextInputs:
    batch_size: int
    seq_lens: tuple[int, ...]  # valid tokens per row
    seq_len: int  # logical L (max row length)
    s_pad: int  # physical per-row length
    input_ids: ttnn.Tensor | None
    position_ids: ttnn.Tensor
    cu_window_seqlens: ttnn.Tensor
    gdn_token_mask: ttnn.Tensor | None
    cos: ttnn.Tensor | None = None
    sin: ttnn.Tensor | None = None
    # Tokens per step for the GDN recurrence (per sequence) and rows per step for the token-wise MLP
    # block; a multiple of 32, None = whole sequence in one step. Results do not depend on it.
    token_chunk: int | None = None
    # [B, 1, 1, S_pad] fp32 TILE: 0 on valid keys, -1e9 on each row's key padding (matmul attention);
    # None when no row is padded.
    key_bias: ttnn.Tensor | None = None

    def deallocate(self) -> None:
        for t in (
            self.input_ids,
            self.position_ids,
            self.cu_window_seqlens,
            self.gdn_token_mask,
            self.cos,
            self.sin,
            self.key_bias,
        ):
            if t is not None:
                ttnn.deallocate(t)


def valid_lengths(attention_mask: torch.Tensor | None, batch: int, seq_len: int) -> list[int]:
    if attention_mask is None:
        return [seq_len] * batch
    lens = attention_mask.long().sum(-1).tolist()
    for b, n in enumerate(lens):
        if not bool(attention_mask[b, :n].all()) or bool(attention_mask[b, n:].any()):
            raise ValueError("attention_mask must be right-padded (ones then zeros per row)")
        if n < 1:
            raise ValueError("every row needs at least one valid token")
    return lens


def window_boundaries(seq_lens, s_pad: int) -> list[int]:
    """[0, L0, S_pad, S_pad + L1, 2 S_pad, ...]; no empty windows."""
    cu = [0]
    for b, n in enumerate(seq_lens):
        start = b * s_pad
        if n < s_pad:
            cu.append(start + n)
        cu.append(start + s_pad)
    return cu


def build_text_inputs(
    device,
    batch: int,
    seq_len: int,
    attention_mask: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    pad_multiple: int = TILE,
) -> TextInputs:
    """Host-side preparation + upload of the per-call device inputs (see module docstring)."""
    lens = valid_lengths(attention_mask, batch, seq_len)
    s_pad = round_up(seq_len, pad_multiple)
    n = batch * s_pad

    ids_dev = None
    if input_ids is not None:
        ids = torch.zeros(batch, s_pad, dtype=torch.int32)
        ids[:, :seq_len] = input_ids.to(torch.int32)
        for b, ln in enumerate(lens):
            ids[b, ln:] = 0
        ids_dev = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    if position_ids is None:
        position_ids = torch.arange(seq_len).view(1, 1, -1).expand(3, batch, -1)
    if position_ids.shape != (3, batch, seq_len):
        raise ValueError(f"position_ids must be [3, {batch}, {seq_len}], got {tuple(position_ids.shape)}")
    pos = torch.zeros(3, batch, s_pad, dtype=torch.int32)
    pos[:, :, :seq_len] = position_ids.to(torch.int32)
    for b, ln in enumerate(lens):
        pos[:, b, ln:] = 0
    pos_dev = ttnn.from_torch(pos.reshape(3, n), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    cu = window_boundaries(lens, s_pad)
    cu_dev = ttnn.from_torch(
        torch.tensor(cu, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    mask_dev = None
    if batch > 1 and any(ln < seq_len for ln in lens):  # HF apply_mask_to_padding_states condition
        m = torch.zeros(batch, s_pad)
        for b, ln in enumerate(lens):
            m[b, :ln] = 1.0
        mask_dev = ttnn.from_torch(m.reshape(1, 1, n, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    bias_dev = None
    if any(ln < s_pad for ln in lens):
        bias = torch.zeros(batch, 1, 1, s_pad)
        for b, ln in enumerate(lens):
            bias[b, :, :, ln:] = KEY_PAD_BIAS
        bias_dev = ttnn.from_torch(bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    return TextInputs(
        batch_size=batch,
        seq_lens=tuple(lens),
        seq_len=seq_len,
        s_pad=s_pad,
        input_ids=ids_dev,
        position_ids=pos_dev,
        cu_window_seqlens=cu_dev,
        gdn_token_mask=mask_dev,
        key_bias=bias_dev,
    )


def pack_hidden(x: torch.Tensor, s_pad: int) -> torch.Tensor:
    """Host [B, L, H] -> [1, 1, B*S_pad, H] (zero rows past L)."""
    b, ln, h = x.shape
    out = torch.zeros(b, s_pad, h, dtype=x.dtype)
    out[:, :ln] = x
    return out.reshape(1, 1, b * s_pad, h)


def unpack_hidden(x: torch.Tensor, batch: int, s_pad: int, seq_len: int) -> torch.Tensor:
    """Host [1, 1, B*S_pad, H] -> [B, L, H]."""
    return x.reshape(batch, s_pad, -1)[:, :seq_len]


class TextModel(LightweightModule):
    def __init__(self, cfg: TextConfig, embedding, rope, layers, norm, precision: PrecisionConfig, device):
        super().__init__()
        self.cfg = cfg
        self.embedding = embedding
        self.rope = rope
        self.layers = layers
        self.norm = norm
        self.precision = precision
        self.device = device

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: TextConfig,
        device,
        precision: PrecisionConfig | None = None,
        max_positions: int | None = None,
        num_layers: int | None = None,
        cache_dir=None,
    ) -> "TextModel":
        """state: text state dict with HF `Qwen3_5TextModel` names (weights.load_text_state_dict)."""
        precision = precision or PrecisionConfig()
        n_layers = cfg.num_hidden_layers if num_layers is None else num_layers
        layers = [
            DecoderLayer.from_state_dict(substate(state, f"layers.{i}"), cfg, i, device, precision, cache_dir)
            for i in range(n_layers)
        ]
        return cls(
            cfg,
            Embedding.from_weight(require(state, "embed_tokens.weight"), device, cache_dir),
            RotaryEmbedding.from_config(cfg, device, max_positions),
            layers,
            RMSNorm.from_weight(
                require(state, "norm.weight"),
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name="norm",
            ),
            precision,
            device,
        )

    def load_device_weights(self) -> None:
        self.embedding.load_device_weights()
        self.rope.load_device_weights()
        for layer in self.layers:
            layer.load_device_weights()
        self.norm.load_device_weights()

    # ---- host boundary -------------------------------------------------------------------------
    def prepare_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        token_chunk: int | None | str = "default",
    ) -> TextInputs:
        """token_chunk: "default" = precision.token_chunk; None = no chunking; else a multiple of 32."""
        batch, seq_len = input_ids.shape
        if seq_len > self.rope.config.max_positions:
            raise ValueError(f"seq_len {seq_len} exceeds the RoPE table ({self.rope.config.max_positions})")
        inputs = build_text_inputs(self.device, batch, seq_len, attention_mask, input_ids, position_ids)
        chunk = self.precision.token_chunk if token_chunk == "default" else token_chunk
        if chunk is not None and (chunk <= 0 or chunk % TILE):
            raise ValueError(f"token_chunk {chunk} must be a positive multiple of {TILE}")
        return replace(inputs, token_chunk=chunk)

    @staticmethod
    def to_torch(out: ttnn.Tensor, inputs: TextInputs) -> torch.Tensor:
        return unpack_hidden(ttnn.to_torch(out).float(), inputs.batch_size, inputs.s_pad, inputs.seq_len)

    # ---- device forward ------------------------------------------------------------------------
    def with_rope(self, inputs: TextInputs) -> TextInputs:
        """Return inputs with cos/sin gathered on device from position_ids (needed by attention layers)."""
        if inputs.cos is not None:
            return inputs
        cos, sin = self.rope(inputs.position_ids)
        return replace(inputs, cos=cos, sin=sin)

    def forward(self, inputs: TextInputs, hidden_states: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """inputs from prepare_inputs. hidden_states: optional [1, 1, N, hidden] input embeddings
        (residual dtype) replacing the token embedding (for the later multimodal merge)."""
        self.load_device_weights()
        p = self.precision
        call = self.with_rope(inputs)
        h = hidden_states if hidden_states is not None else self.embedding(call.input_ids, out_dtype=p.residual_dtype)
        for i, layer in enumerate(self.layers):
            h = layer(h, call, free_input=(i > 0 or hidden_states is None))
        out = self.norm(h)
        ttnn.deallocate(h)
        if call.cos is not inputs.cos:
            ttnn.deallocate(call.cos)
            ttnn.deallocate(call.sin)
        return out
