# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text stack: token embedding, 12 decoder layers (GDN / gated full attention alternating), final norm.

Equivalent to HF `Qwen3_5TextModel.forward` for text-only inputs (`last_hidden_state`).

Host boundary (`prepare_inputs`, `to_torch`) vs device forward (`forward`):
  prepare_inputs(input_ids [B, L], attention_mask [B, L] | None, position_ids [3, B, L] | None)
      Pads every row to S_pad = round_up(L, 32) and uploads, once per call:
        input_ids        uint32 [B, S_pad] ROW_MAJOR
        position_ids     uint32 [3, B*S_pad] ROW_MAJOR (T/H/W axes), or [1, B*S_pad] when the three are identical (text)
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

import os
from dataclasses import dataclass, replace

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig, round_up
from models.demos.pplx_embed_v2_context.tt import decoder_layer as _dl
from models.demos.pplx_embed_v2_context.tt import placement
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
    # [B, 1, S, S] key-padding mask for the batched attention core, built once per forward by
    # TextModel.forward (from key_bias, on device) and shared by the attention layers; None = layers build it.
    attn_key_mask: ttnn.Tensor | None = None
    # k > 0 when every row's valid table rows are k * arange(len) (one mRoPE axis): cos/sin are then
    # a slice of a per-model wide table repeated per row (TextModel.with_rope) instead of gather + widen per forward.
    pos_step: int = 0
    # few rows of up to 2048 tokens (image calls): batched attention core with one Q chunk per core
    # (tt/attention.py _few_rows_chunk) instead of the windowed one.
    few_rows: bool = False

    def deallocate(self) -> None:
        for t in (
            self.input_ids,
            self.position_ids,
            self.cu_window_seqlens,
            self.gdn_token_mask,
            self.cos,
            self.sin,
            self.key_bias,
            self.attn_key_mask,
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


# S_pad alignment for the batched (key-mask) SDPA core, which needs S_pad % 128 (<= 512) or
# % 256 (<= 2048) and B * S_pad <= 16384 (attention.py _auto_chunks); other S_pad take the windowed core
# (+~1.2 ms/layer at 8x2048). PPLX_SPAD_ALIGN: "0" = round_up(L, 32) only; "force" = align whenever the batched
# core then fits; "auto" = align when the extra rows cost less than the windowed core does (see spad_for).
SPAD_ALIGN = os.environ.get("PPLX_SPAD_ALIGN", "auto")
# auto: max extra-row fraction per S_pad range. Measured aligned/unaligned forward time:
# 2016->2048 0.910, 1984->2048 (+3.2 % rows) 0.895, 1888->2048 (+8.5 %) 0.993,
# 1824->2048 (+12.3 %) 1.011 | 992->1024 0.950, 960->1024 (+6.7 %) 0.831, 928->1024 (+10 %) 1.064 | 480->512 (+6.7 %) 1.019
SPAD_ALIGN_MAX_GROW = tuple(
    float(x) for x in os.environ.get("PPLX_SPAD_ALIGN_MAX_GROW", "0.04,0.07,0.09").split(",")
)  # (S_pad <= 512, <= 1024, <= 2048)


ATTN_X_BF8 = os.environ.get("PPLX_ATTN_X_DTYPE", "bf8") == "bf8"
GDN_X_BF8 = os.environ.get(
    "PPLX_GDN_X_DTYPE", "bf8"
)  # bf8 (default) | bf8l4 (layers >= 4) | bf16; bf8 at 32x512: 55.004 -> 54.690 ms
# rows up to this many positions take the precomputed-table rope (PPLX_ROPE_ARANGE=0 disables; 0 positions = off)
ROPE_ARANGE_MAX = int(os.environ.get("PPLX_ROPE_ARANGE", "8192"))
EMBED_L1 = os.environ.get("PPLX_EMBED_L1", "1") == "1"


def spad_for(batch: int, seq_len: int, pad_multiple: int = TILE) -> int:
    s = round_up(seq_len, pad_multiple)
    if SPAD_ALIGN == "0" or batch <= 1 or s > 2048:
        return s
    s2 = round_up(s, 128 if s <= 512 else 256)
    if s2 == s or batch * s2 > 16384:
        return s
    grow = SPAD_ALIGN_MAX_GROW[0 if s <= 512 else (1 if s <= 1024 else 2)]
    if SPAD_ALIGN == "force" or (s2 - s) / s <= grow:
        return s2
    return s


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
    s_pad = spad_for(batch, seq_len, pad_multiple)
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
    #: when the three mRoPE axes are identical (all text) only one axis row is uploaded ([1, N]); the
    # RotaryEmbedding then gathers once instead of three gathers + per-channel axis select + sum (same values:
    # every channel reads the same position). Images (differing axes) keep [3, N].
    axes = 1 if bool((pos[0] == pos[1]).all() and (pos[0] == pos[2]).all()) else 3
    pos_step = 0
    if axes == 1 and max(lens) <= ROPE_ARANGE_MAX:
        ref = next((pos[0, b, :2] for b, ln in enumerate(lens) if ln >= 2), None)
        k = int(ref[1] - ref[0]) if ref is not None and int(ref[0]) == 0 else (1 if ref is None else 0)
        if k > 0 and all(
            torch.equal(pos[0, b, :ln], k * torch.arange(ln, dtype=pos.dtype)) for b, ln in enumerate(lens)
        ):
            pos_step = k
    pos_dev = ttnn.from_torch(
        pos[:axes].reshape(axes, n), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    cu = window_boundaries(lens, s_pad)
    cu_dev = ttnn.from_torch(
        torch.tensor(cu, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    mask_dev = None
    # HF apply_mask_to_padding_states masks when some row is shorter than seq_len; our packed layout also pads every
    # row from seq_len up to s_pad, so the mask is needed whenever any row is shorter than s_pad (without it
    # equal-length rows, e.g. 4x128 at 121 tokens, left rows [121, 128) unmasked and the packed GDN conv carried them
    # into the next row's history: projected-vector min cosine 0.917).
    if batch > 1 and any(ln < s_pad for ln in lens):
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
        pos_step=pos_step,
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
        self._arange_tabs = {}  #: (id(rope), k) -> (cos, sin) tables, see build_arange_rope
        self._arange_none = set()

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
    def with_rope(self, inputs: TextInputs, rope=None) -> TextInputs:
        """Return inputs with cos/sin gathered on device from position_ids (needed by attention layers); rope = the
        RotaryEmbedding to use (default self.rope; the full model passes its half-step rope).
        When inputs.pos_step = k > 0 (every row's valid positions index table rows k * arange),
        cos/sin are the first S_pad rows of a per-rope table (rope applied once to k * arange(M)) repeated per row:
        same values on every valid row (padded rows differ; they are masked everywhere)."""
        if inputs.cos is not None:
            return inputs
        rope = rope or self.rope
        k = inputs.pos_step
        tab = self._arange_tabs.get((id(rope), k)) if k > 0 else None
        if tab is not None and inputs.s_pad <= tab[0].shape[-2]:
            d = tab[0].shape[-1]
            out = []
            for t in tab:
                # the table is persistent: never hand it out or free it (a full-length slice can return t itself:
                # 1x8192 crashed with 'Input Tensor is not allocated' on the next call)
                full = inputs.s_pad == t.shape[-2]
                head = t if full else ttnn.slice(t, (0, 0, 0, 0), (1, 1, inputs.s_pad, d))
                if inputs.batch_size > 1:
                    out.append(ttnn.repeat(head, ttnn.Shape((1, 1, inputs.batch_size, 1))))
                    if not full:
                        ttnn.deallocate(head)
                else:
                    out.append(ttnn.clone(t) if full else head)
            return replace(inputs, cos=out[0], sin=out[1])
        cos, sin = rope(inputs.position_ids)
        return replace(inputs, cos=cos, sin=sin)

    def build_arange_rope(self, rope=None) -> None:
        """Per-rope constants rope(k * arange(M)) = [1, 1, M, D] cos / sin for k = 1, 2 (M <= ROPE_ARANGE_MAX, within
        the table). Call from the FIRST forward (always eager, before any trace capture), so no persistent buffer is
        allocated after a capture."""
        rope = rope or self.rope
        if any(key[0] == id(rope) for key in self._arange_tabs) or id(rope) in self._arange_none:
            return
        self._arange_none.add(id(rope))
        rows = rope.config.max_positions
        for k in (1, 2):
            m = min(ROPE_ARANGE_MAX, (rows - 1) // k + 1) // TILE * TILE
            if m < TILE:
                continue
            idx = (k * torch.arange(m, dtype=torch.int32)).reshape(1, m)
            idx_dev = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            self._arange_tabs[(id(rope), k)] = rope(idx_dev)
            ttnn.deallocate(idx_dev)

    def _mixer_x_dtype(self, layer_idx: int):
        """dtype of the fused add+norm output that feeds layer layer_idx's token mixer. Attention
        layers take it in bfp8 (PPLX_ATTN_X_DTYPE=bf8, default; their q/k/v + gate projections read it twice); GDN
        layers too by default (PPLX_GDN_X_DTYPE, see below)."""
        if ATTN_X_BF8 and self.layers[layer_idx].layer_type != "linear_attention":
            return ttnn.bfloat8_b
        # GDN layers' mixer input in bfp8 (the gates kernel reads
        # bfp8): PPLX_GDN_X_DTYPE=bf8 (all fused-norm GDN layers) | bf8l4 (layers >= 4) | bf16
        if self.layers[layer_idx].layer_type == "linear_attention" and (
            GDN_X_BF8 == "bf8" or (GDN_X_BF8 == "bf8l4" and layer_idx >= 4)
        ):
            return ttnn.bfloat8_b
        return self.precision.activation_dtype

    def hidden_memory_config(self, inputs: TextInputs):
        """Where the token embeddings (or hidden_states) of these inputs should live: L1 when layer 0 keeps the
        residual stream there."""
        mc = None
        if EMBED_L1:
            mc = self.layers[0].residual_memory_config_for(inputs.batch_size * inputs.s_pad, inputs.s_pad, self.device)
        return mc or ttnn.DRAM_MEMORY_CONFIG

    def forward(
        self, inputs: TextInputs, hidden_states: ttnn.Tensor | None = None, own_hidden: bool = False
    ) -> ttnn.Tensor:
        with placement.few_rows(inputs.batch_size * inputs.s_pad, inputs.few_rows):
            return self._forward(inputs, hidden_states, own_hidden)

    def _forward(
        self, inputs: TextInputs, hidden_states: ttnn.Tensor | None = None, own_hidden: bool = False
    ) -> ttnn.Tensor:
        """inputs from prepare_inputs. hidden_states: optional [1, 1, N, hidden] input embeddings
        (residual dtype) replacing the token embedding (the multimodal merge). own_hidden: they are ours to free, like token embeddings made here.
        """
        self.load_device_weights()
        p = self.precision
        self.build_arange_rope()
        call = self.with_rope(inputs)
        # every core of the q / k norm reads cos and sin: from L1 in calls of a few rows
        rope_mem = placement.mem(self.device, (2, *tuple(call.cos.shape)), call.cos.dtype, "rope")
        if rope_mem.buffer_type == ttnn.BufferType.L1:
            tabs = [ttnn.to_memory_config(t, rope_mem) for t in (call.cos, call.sin)]
            if call.cos is not inputs.cos:
                ttnn.deallocate(call.cos)
                ttnn.deallocate(call.sin)
            call = replace(call, cos=tabs[0], sin=tabs[1])
        # one key-padding mask per forward for all attention layers (built on device
        # from key_bias inside the forward; freed below)
        own_mask = None
        if call.attn_key_mask is None:
            mixer = next((l.mixer for l in self.layers if hasattr(l.mixer, "shared_key_mask")), None)
            own_mask = mixer.shared_key_mask(call) if mixer is not None else None
            if own_mask is not None:
                call = replace(call, attn_key_mask=own_mask)
        if hidden_states is not None:
            h = hidden_states
        else:
            # the token embedding writes straight into the L1 residual stream when layer 0 would
            # keep it there (saves its DRAM write and the reads of layer 0's input norm and first residual add)
            mc = (
                self.layers[0].residual_memory_config_for(call.batch_size * call.s_pad, call.s_pad, self.device)
                if EMBED_L1
                else None
            )
            h = self.embedding(call.input_ids, out_dtype=p.residual_dtype, memory_config=mc)
        # each layer's last residual add is fused with the next layer's input_norm (or the final norm)
        # when the layer runs its fused add+norm path (decoder_layer next_norm / x; tt/fused_norm.py).
        # core-local residual between the fused add+norm programs (decoder_layer RESID_LOCAL) when the whole
        # forward runs that chain: no external embeddings, residual in L1, one row block, rows <= RESID_LOCAL_MAX_M
        # (below every row_matmul prologue threshold: those read the residual in its interleaved layout).
        rows = h.shape[-2] if len(h.shape) >= 2 else 0
        _dl.local_begin(
            _dl.RESID_LOCAL
            and (hidden_states is None or own_hidden)
            and rows <= _dl.RESID_LOCAL_MAX_M
            and h.memory_config().buffer_type == ttnn.BufferType.L1
            and h.dtype == p.residual_dtype == ttnn.bfloat16
            and (call.token_chunk is None or rows <= call.token_chunk)
        )
        x = None
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            last = i + 1 == n_layers
            res = layer(
                h,
                call,
                free_input=(i > 0 or hidden_states is None or own_hidden),
                x=x,
                next_norm=self.norm if last else self.layers[i + 1].input_norm,
                next_dtype=None if last else self._mixer_x_dtype(i + 1),
            )
            h, x = res if isinstance(res, tuple) else (res, None)
        if x is None:
            _dl._no_local(h, "the final norm")
        out = x if x is not None else self.norm(h)
        ttnn.deallocate(h)
        _dl.local_begin(False)
        if own_mask is not None:
            ttnn.deallocate(own_mask)
        if call.cos is not inputs.cos:
            ttnn.deallocate(call.cos)
            ttnn.deallocate(call.sin)
        return out
