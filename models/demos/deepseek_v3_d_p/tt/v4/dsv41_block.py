# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-device V4.1 prefill fragments with caller-supplied history and host expert dispatch."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap, mhc_collapse

from .dsv41_checkpoint import PrefillCheckpoint
from .dsv41_chunks import WINDOW_SIZE
from .dsv41_combine import TtV41Combine
from .dsv41_compressed_kv import TtCompressedKV
from .dsv41_expert import TtV41RoutedExpert, TtV41SharedExpert
from .dsv41_index_key import TtIndexKey
from .dsv41_index_query import TtV41IndexQuery
from .dsv41_index_score import score_index_keys
from .dsv41_index_select import select_index_keys
from .dsv41_output import TtV41Output
from .dsv41_query import TtV41Query
from .dsv41_roles import prefill_roles
from .dsv41_router import TtLocalRouter
from .dsv41_sdpa import TtV41SDPA
from .dsv41_window import AttentionWindow
from .dsv41_window_kv import TtV41WindowKV
from .engram_block import TtEngram, load_engram_weights
from .norm import TtLocalRmsNorm
from .rope import TtV41RoPE


@dataclass
class LocalOutput:
    """Only newly emitted host rows. The terminal head emits compressed KV and index keys alone."""

    hidden: torch.Tensor | None = None
    pre: torch.Tensor | None = None
    window: torch.Tensor | None = None
    compressed: torch.Tensor | None = None
    keys: torch.Tensor | None = None
    selected: torch.Tensor | None = None


class TtV41LocalBlock:
    """Bounded eager replay. Keep projections resident and load only experts selected by the router."""

    def __init__(self, device: ttnn.MeshDevice, root: Path, layer: int):
        self.device = device
        self.checkpoint = PrefillCheckpoint(root)
        cfg = self.cfg = json.loads((root / "config.json").read_text())["text_config"]
        roles = prefill_roles(cfg)
        if not 0 <= layer < len(roles):
            raise ValueError("Expected a prefill layer")
        role = self.role = roles[layer]
        eps = cfg["rms_norm_eps"]
        self.attn_norm = TtLocalRmsNorm(device, weight=self._weight("attn_norm.weight"), norm_eps=eps)
        if role.writes_compressed_kv:
            self.compressor = TtCompressedKV(device, self.checkpoint, role, cfg)
            self.index_key = TtIndexKey(device, self.checkpoint, role, cfg)
        if role.kv_only:
            return
        if role.engram:
            self.engram = TtEngram(device, **load_engram_weights(root, layer), norm_eps=eps)
        mhc = MHCConfig(
            dim=cfg["hidden_size"],
            n=cfg["hc_mult"],
            sinkhorn_iters=cfg["hc_sinkhorn_iters"],
            eps=cfg["hc_eps"],
            norm_eps=eps,
        )
        self.attn_wrap, self.ffn_wrap = (
            TtMHCWrap(device, mhc, *(self._weight(f"hc_{stage}_{key}") for key in ("fn", "base", "scale")))
            for stage in ("attn", "ffn")
        )
        self.query = TtV41Query(device, **self._weights("attn", "wq_a", "q_norm", "wq_b"), norm_eps=eps)
        self.window = TtV41WindowKV(device, **self._weights("attn", "wkv", "kv_norm"), norm_eps=eps)
        if role.runs_indexer:
            self.index_query = TtV41IndexQuery(device, **self._weights("attn.indexer", "wq_b", "weights_proj"))
        self.sdpa = TtV41SDPA(device, self._weight("attn.attn_sink"))
        self.output = TtV41Output(device, **self._weights("attn", "wo_a", "wo_b"), o_groups=cfg["o_groups"])
        self.ffn_norm = TtLocalRmsNorm(device, weight=self._weight("ffn_norm.weight"), norm_eps=eps)
        self.router = TtLocalRouter(device, weight=self._weight("ffn.gate.weight"), bias=self._weight("ffn.gate.bias"))
        self.shared = TtV41SharedExpert(
            device, **self._weights("ffn.shared_experts", "w1", "w2", "w3"), swiglu_limit=cfg["swiglu_limit"]
        )

    def _weight(self, key: str) -> torch.Tensor:
        name = f"layers.{self.role.layer_id}.{key}"
        return self.checkpoint.load(name)[name]

    def _weights(self, prefix: str, *names: str) -> dict[str, torch.Tensor]:
        return {name: self._weight(f"{prefix}.{name}.weight") for name in names}

    def _upload(self, x: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(x.contiguous(), device=self.device, layout=ttnn.TILE_LAYOUT)

    def _ffn(self, h: ttnn.Tensor) -> ttnn.Tensor:
        x = self.ffn_norm(ttnn.typecast(ttnn.reshape(h, tuple(h.shape[-2:])), ttnn.bfloat16))
        weights, ids = (ttnn.to_torch(t) for t in self.router(x))
        ids = ids.long()
        combine = TtV41Combine(self.device, ids)
        rows = ttnn.to_torch(x)
        routed = {}
        for e in ids.unique().tolist():
            tokens, ranks = (ids == e).nonzero(as_tuple=True)
            expert = TtV41RoutedExpert(
                self.device,
                **self._weights(f"ffn.experts.{e}", "w1", "w2", "w3"),
                swiglu_limit=self.cfg["swiglu_limit"],
            )
            routed[e] = expert(self._upload(rows[tokens]), self._upload(weights[tokens, ranks, None].bfloat16()))
        return ttnn.unsqueeze_to_4D(ttnn.typecast(combine(routed, self.shared(x)), ttnn.float32))

    def forward(
        self,
        hidden: torch.Tensor,
        pre: torch.Tensor,
        *,
        start: int,
        window: torch.Tensor | None = None,
        compressed: torch.Tensor | None = None,
        keys: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
        engram_rows: torch.Tensor | None = None,
    ) -> LocalOutput:
        """Replay real rows after a full window, aligned to complete compression groups.

        Supply packed streams [T,n*dim], pre [T,n], 127 preceding window rows and
        gathered Engram rows where applicable. Ratio-two owners take preceding KV
        and keys from position zero. Readers take source KV through this fragment
        plus the source's causal selection. The terminal head needs only streams and pre.
        """
        role = self.role
        rows, n = len(hidden), self.cfg["hc_mult"]
        if not rows or hidden.shape != (rows, n * self.cfg["hidden_size"]) or pre.shape != (rows, n):
            raise ValueError("Expected packed streams and carried pre")
        if type(start) is not int or start < WINDOW_SIZE - 1 or (role.compress_ratio == 2 and (start % 2 or rows % 2)):
            raise ValueError("Expected full window and complete groups")
        if role.engram != (engram_rows is not None):
            raise ValueError("Expected gathered rows only for Engram")
        owner = role.runs_indexer
        reader = role.topk_source is not None and not owner
        for tensor, shape in (
            (window, None if role.kv_only else (WINDOW_SIZE - 1, 512)),
            (compressed, (start // 2, 512) if owner else ((start + rows) // 2, 512) if reader else None),
            (keys, (start // 2, 128) if owner else None),
            (selected, (rows, 512) if reader else None),
        ):
            if (None if tensor is None else tensor.shape) != shape:
                raise ValueError(f"Expected history shape {shape}")
        if reader:
            # Validate supplied positions before the sparse reader uses them as addresses.
            visible = (torch.arange(start, start + rows)[:, None] + 1) // 2
            valid = torch.arange(512) < visible
            if (
                selected.dtype != torch.int32
                or ((selected < 0) & valid).any()
                or (selected >= visible).any()
                or (selected[~valid] != -1).any()
                or (selected.diff(dim=1)[valid[:, 1:]] <= 0).any()
            ):
                raise ValueError("Expected sorted causal source selection with trailing -1 padding")
        x, carry = (self._upload(t.float()[None, None]) for t in (hidden, pre))
        out = LocalOutput()
        if role.engram:
            x, carry = self.engram(self._upload(engram_rows.bfloat16()), x, carry)

        def normalize(h: ttnn.Tensor) -> ttnn.Tensor:
            norm = self.attn_norm(ttnn.typecast(h, ttnn.bfloat16))
            if role.writes_compressed_kv:
                fragment = self.compressor.forward(ttnn.reshape(norm, tuple(norm.shape[-2:])), start=start)
                out.compressed = ttnn.to_torch(fragment.kv)
                out.keys = ttnn.to_torch(self.index_key.forward(fragment))
            return norm

        if role.kv_only:
            normalize(mhc_collapse(x, carry))
            return out

        rope = TtV41RoPE(
            self.device,
            torch.arange(start, start + rows),
            theta=self.cfg["compress_rope_theta" if role.compress_ratio else "rope_theta"],
            scaling=self.cfg["rope_scaling"] if role.compress_ratio else None,
        )

        def attention(h: ttnn.Tensor) -> ttnn.Tensor:
            norm = normalize(h)
            latent, q = self.query(norm, rope)
            out.window = ttnn.to_torch(self.window(norm, rope))[0, 0]
            idx = torch.arange(WINDOW_SIZE - 1 + rows).unfold(0, WINDOW_SIZE, 1)
            history = AttentionWindow(torch.cat((window, out.window)), idx, torch.ones_like(idx, dtype=torch.bool))
            table = selection = None
            if owner:
                table = self._upload(torch.cat((compressed, out.compressed)).bfloat16())
                index = self._upload(torch.cat((keys, out.keys)).bfloat16())
                scores = score_index_keys(*self.index_query(latent, norm, rope), index)
                selection = select_index_keys(scores, start=start)
                out.selected = ttnn.to_torch(selection)
            elif reader:
                table = self._upload(compressed.bfloat16())
                selection = self._upload(selected)
            heads = self.sdpa(q, window=history, compressed=table, selected=selection)
            return ttnn.typecast(self.output(heads, rope), ttnn.float32)

        x, carry = self.attn_wrap.forward_with_pre(x, carry, attention)
        x, carry = self.ffn_wrap.forward_with_pre(x, carry, self._ffn)
        out.hidden, out.pre = (ttnn.to_torch(t)[0, 0] for t in (x, carry))
        return out
