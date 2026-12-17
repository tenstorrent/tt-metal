# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: shapes of the Dflash2 draft (RadixArk/Qwen4-35B-A3B-Dflash2) and of its TP-N shard (DFLASH2_PLAN.md 2.2 D5/D6, 2.3, 2.5).

Torch/numpy only (no ttnn import): the host oracle (``mirror.py``), the weight planner (``weights.py``) and the ring arithmetic (``ring.py``)
import this and run in CPU tests. ``DraftConfig.from_json`` reads the draft's own ``config.json`` (the one ``g0/eval_al.py`` asserts on); the
defaults ARE that file for the shipped draft.

TP rule (K-E design choice, plan 2.3): q heads split evenly over ``tp`` ranks (4 per rank at tp = 4), the KV heads are NOT split below one: with
2 KV heads and tp = 4 the ranks (0, 1) share KV head 0 and (2, 3) share KV head 1, so every rank computes and stores exactly ONE KV head
(per-rank ring K + V = layers x lanes x RS x 128 x 2 B x 2 = 21.3 MB at B = 4); o_proj / down_proj are row-sharded (partial sums + all-reduce),
q/k/v, gate/up column-sharded; the dynamic convs, fc, norms and the selector projection are replicated (their inputs are replicated).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TILE = 32
LANE_ROWS = 8  # block rows per lane: 1 anchor + 7 mask rows (the draft block size); K < 7 simply ignores the last rows (causal: exact truncation)


def default_lane_rows(B: int, max_rows: int = TILE) -> int:
    """Block rows per lane at ``B`` lanes: 8 at B <= 4, else ``max_rows // B`` capped at 8 (D-759: 32 rows -> B 8: 4, B 16: 2; D-796: ``QWEN4_WIDE_ROWS64`` 64 rows -> B 8: 8, ``..ROWS128`` -> B 16: 8)."""
    return LANE_ROWS if int(B) <= 4 else min(LANE_ROWS, int(max_rows) // int(B))


@dataclass(frozen=True)
class DraftConfig:
    hidden: int = 2048
    layers: int = 5
    nh: int = 16
    nkv: int = 2
    hd: int = 128
    inter: int = 6144
    window: int = 2048
    theta: float = 1.0e7
    eps: float = 1e-6
    block: int = 8
    mask_id: int = 248077
    taps: tuple = (19, 23, 27, 31, 35)
    conv_k: int = 2
    conv_gs: int = 16
    rank: int = 256
    topk: int = 16
    vocab: int = 248320
    mult: float = 1.0

    @classmethod
    def from_json(cls, path) -> "DraftConfig":
        p = Path(path)
        p = p / "config.json" if p.is_dir() else p
        c = json.loads(p.read_text())
        d = c["dflash_config"]
        assert c["is_causal"] and set(c["layer_types"]) == {"sliding_attention"} and not c["use_gemma_norm"]
        assert not c["attention_bias"] and not d["attention_sink_bias"] and d["attention_value_scale"] is None
        assert d["attention_mode"] == "gqa" and d["projector_type"] is None and c["partial_rotary_factor"] == 1.0
        assert d["final_logit_softcapping"] is None, "softcap is not implemented on device (the shipped draft has none)"
        return cls(
            hidden=c["hidden_size"],
            layers=c["num_hidden_layers"],
            nh=c["num_attention_heads"],
            nkv=c["num_key_value_heads"],
            hd=c["head_dim"],
            inter=c["intermediate_size"],
            window=c["sliding_window"],
            theta=float(c["rope_parameters"]["rope_theta"]),
            eps=c["rms_norm_eps"],
            block=d["block_size"],
            mask_id=d["mask_token_id"],
            taps=tuple(d["target_layer_ids"]),
            conv_k=d["conv_kernel_size"],
            conv_gs=d["conv_group_size"],
            rank=d["selector_rank"],
            topk=d["selector_top_k"],
            vocab=c["vocab_size"],
            mult=float(d["output_multiplier"]),
        )

    # ---- derived
    @property
    def ngroups(self) -> int:
        return self.hidden // self.conv_gs

    @property
    def ntaps(self) -> int:
        return len(self.taps)

    @property
    def conv_proj(self) -> int:
        """kernel_projection out width: (pre / post conv) x taps x groups = 2 x 2 x 128 = 512."""
        return 2 * self.conv_k * self.ngroups

    @property
    def gqa(self) -> int:
        return self.nh // self.nkv

    @property
    def ring_slots(self) -> int:
        """RS = window + 32 (tile aligned; the minimum is window + block): plan 2.3."""
        return self.window + TILE

    def params(self) -> int:
        h, hd = self.hidden, self.hd
        attn = h * self.nh * hd + 2 * h * self.nkv * hd + self.nh * hd * h
        mlp = 3 * h * self.inter
        conv = 2 * self.conv_proj * h + 2 * self.conv_k * 2 * h
        per_layer = attn + mlp + conv + 2 * h + 2 * hd
        sel = self.rank * h + 2 * self.vocab * self.rank
        return self.layers * per_layer + h * self.ntaps * h + 2 * h + sel


@dataclass(frozen=True)
class Shard:
    """What rank ``rank`` of ``tp`` holds (see the module docstring)."""

    cfg: DraftConfig
    tp: int
    rank: int

    def __post_init__(self):
        c = self.cfg
        if c.nh % self.tp or c.inter % self.tp or c.vocab % self.tp or not 0 <= self.rank < self.tp:
            raise ValueError(
                f"tp {self.tp} rank {self.rank} does not divide nh {c.nh} / inter {c.inter} / vocab {c.vocab}"
            )
        if not (self.tp % c.nkv == 0 or c.nkv % self.tp == 0):
            raise ValueError(f"tp {self.tp} vs {c.nkv} KV heads: neither divides the other")

    @property
    def q_heads(self) -> int:
        return self.cfg.nh // self.tp

    @property
    def q_lo(self) -> int:
        return self.rank * self.q_heads

    @property
    def kv_heads(self) -> int:
        """KV heads this rank stores: 1 when ranks share a head (tp >= nkv), else nkv / tp."""
        return max(1, self.cfg.nkv // self.tp)

    @property
    def kv_lo(self) -> int:
        return (
            self.q_lo // self.cfg.gqa
        )  # the KV head of this rank's first q head (all its q heads share it when tp >= nkv)

    @property
    def inter_per(self) -> int:
        return self.cfg.inter // self.tp

    @property
    def vocab_per(self) -> int:
        return self.cfg.vocab // self.tp

    @property
    def vocab_lo(self) -> int:
        return self.rank * self.vocab_per

    @property
    def qkv_cols(self) -> int:
        return (self.q_heads + 2 * self.kv_heads) * self.cfg.hd

    def check_gqa(self):
        """All q heads of a rank must read the rank's KV heads (true for 4 q heads per rank, 8 per KV head)."""
        c = self.cfg
        for h in range(self.q_lo, self.q_lo + self.q_heads):
            kv = h // c.gqa
            if not self.kv_lo <= kv < self.kv_lo + self.kv_heads:
                raise ValueError(
                    f"q head {h} reads KV head {kv}, outside this rank's {self.kv_lo}..{self.kv_lo + self.kv_heads - 1}"
                )
