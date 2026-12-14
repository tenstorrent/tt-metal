"""Synthetic MiniMax-M4 weights, bit-exact to tt-blaze `codex/minimax-m4-scaffolding`.

Mirrors (repos/tt-blaze-m4-dev @ 0a1f6bf388):
  blaze/weights/minimax_m4/provider.py   SyntheticWeight / SyntheticM4WeightProvider
  blaze/weights/minimax_m4/attention.py  SyntheticM4Projections.from_provider (gains = 1 + w)
  blaze/weights/minimax_m4/indexer.py    SyntheticM4IndexerWeights (pool_query x100)
  blaze/weights/minimax_m4/ffn.py        SyntheticM4FFN._draw / expert (per-TP-rank draws, devices = 8)

The logical FFN weight is the concatenation of the 8 per-rank slices exactly as decode draws them.
That is the canonical weight, whatever sharding prefill uses. Torch only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import torch

from .config import M4Config

DECODE_TP = 8  # SyntheticM4FFN(devices=8): part of the weight definition, do not change


def _seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little")


def _materialize(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    value = torch.randn(shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))
    scale = shape[-1] ** -0.5 if len(shape) > 1 else 0.01
    return value.mul_(scale)


@dataclass(frozen=True)
class W:
    shape: tuple[int, ...]
    seed: int

    def materialize(self) -> torch.Tensor:
        return _materialize(self.shape, self.seed)


class SyntheticM4Weights:
    def __init__(self, cfg: M4Config, seed: int = 51):
        self.cfg, self.seed = cfg, seed

    def _w(self, name, shape) -> W:
        return W(tuple(shape), _seed(self.seed, name))

    # ---- model edges ----
    def embedding(self) -> torch.Tensor:
        return self._w("embedding", (self.cfg.vocab, self.cfg.hidden)).materialize()

    def lm_head(self) -> torch.Tensor:
        return self._w("lm_head", (self.cfg.vocab, self.cfg.hidden)).materialize()

    def final_norm(self) -> torch.Tensor:
        return self._w("final_norm", (self.cfg.hidden,)).materialize()

    # ---- descriptors, same names/shapes as SyntheticM4WeightProvider.layer_weights ----
    def layer_descs(self, layer: int) -> dict[str, W]:
        c = self.cfg
        shapes = {
            "q": (c.n_heads * c.head_dim, c.hidden),
            "shared_kv": (c.head_dim, c.hidden),
            "o": (c.hidden, c.n_heads * c.v_head_dim),
            "attention_norm": (c.hidden,),
            "ffn_norm": (c.hidden,),
            "q_norm": (c.head_dim,),
            "k_norm": (c.head_dim,),
        }
        if c.is_moe(layer):
            w, e = c.moe_inter, c.n_experts
            shapes.update(
                router=(e, c.hidden),
                router_bias=(e,),
                routed_gate=(e, w, c.hidden),
                routed_up=(e, w, c.hidden),
                routed_down=(e, c.hidden, w),
                shared_gate=(w, c.hidden),
                shared_up=(w, c.hidden),
                shared_down=(c.hidden, w),
            )
        else:
            w = c.dense_inter
            shapes.update(gate=(w, c.hidden), up=(w, c.hidden), down=(c.hidden, w))
        return {n: self._w(f"{layer}.{n}", s) for n, s in shapes.items()}

    def indexer_descs(self, layer: int) -> dict[str, W]:
        c = self.cfg
        shapes = {
            "query": (c.idx_heads * c.idx_dim, c.hidden),
            "key": (c.idx_dim, c.hidden),
            "pool_query": (c.idx_dim,),
            "q_norm": (c.idx_heads, c.idx_dim),
            "k_norm": (c.idx_dim,),
        }
        return {n: self._w(f"{layer}.indexer.{n}", s) for n, s in shapes.items()}

    # ---- logical tensors used by the reference ----
    @lru_cache(maxsize=4)
    def attention(self, layer: int) -> dict[str, torch.Tensor]:
        d = self.layer_descs(layer)
        return {
            "q": d["q"].materialize(),  # [128*256, H] bf16
            "kv": d["shared_kv"].materialize(),  # [256, H]
            "o": d["o"].materialize(),  # [H, 128*192]
            "input_gain": 1 + d["attention_norm"].materialize().float(),
            "q_gain": 1 + d["q_norm"].materialize().float(),
            "kv_gain": 1 + d["k_norm"].materialize().float(),
        }

    @lru_cache(maxsize=4)
    def indexer(self, layer: int) -> dict[str, torch.Tensor]:
        v = {n: w.materialize() for n, w in self.indexer_descs(layer).items()}
        v["pool_query"] = v["pool_query"] * 100  # SyntheticM4IndexerWeights.from_provider (bf16 op)
        return v

    def ffn_gamma(self, layer: int) -> torch.Tensor:
        return 1 + self.layer_descs(layer)["ffn_norm"].materialize().float()

    def router(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.layer_descs(layer)
        return d["router"].materialize().T.contiguous(), d["router_bias"].materialize()  # [H,E], [E]

    def _draw(self, desc: W, shape, fan_in, rank, expert) -> torch.Tensor:
        seed = desc.seed ^ ((rank + 1) << 32) ^ expert
        g = torch.Generator().manual_seed(seed)
        return torch.randn(shape, dtype=torch.bfloat16, generator=g).mul_(fan_in**-0.5)

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Logical (gate [H,W], up [H,W], down [W,H]) for prefix in {'', 'shared_', 'routed_'}.

        Concatenates the DECODE_TP per-rank slices drawn by SyntheticM4FFN.expert.
        """
        c = self.cfg
        width = c.moe_inter if prefix else c.dense_inter
        local = width // DECODE_TP
        d = self.layer_descs(layer)
        gate = torch.cat(
            [self._draw(d[f"{prefix}gate"], (c.hidden, local), c.hidden, r, expert) for r in range(DECODE_TP)], 1
        )
        up = torch.cat(
            [self._draw(d[f"{prefix}up"], (c.hidden, local), c.hidden, r, expert) for r in range(DECODE_TP)], 1
        )
        down = torch.cat(
            [self._draw(d[f"{prefix}down"], (local, c.hidden), width, r, expert) for r in range(DECODE_TP)], 0
        )
        return gate, up, down
