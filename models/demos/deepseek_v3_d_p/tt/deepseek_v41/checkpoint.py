# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Selective host reads for the DeepSeek V4.1 Flash prefill graph."""

import json
from collections.abc import Iterator
from pathlib import Path

import torch

from models.demos.deepseek_v3_d_p.utils.checkpoint import load_tensors

from .codecs import dequant_fp4, dequant_fp8
from .roles import PrefillRole, prefill_roles


def _layer_names(role: PrefillRole, experts: int) -> Iterator[str]:
    """Required layer-local keys, independent of which shards are available."""
    yield from ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm.weight")
    if role.writes_compressed_kv:
        yield from (
            "attn.compressor.wkv.weight",
            "attn.compressor.norm.weight",
            "attn.indexer.wk.weight",
            "attn.indexer.k_norm.weight",
        )
        if role.compress_ratio > 1:
            yield "attn.compressor.wgate.weight"
    if role.kv_only:
        return

    yield from (
        "attn.attn_sink",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
        "ffn_norm.weight",
        "ffn.gate.weight",
        "ffn.gate.bias",
    )
    scaled = ["attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b"]
    if role.runs_indexer:
        yield "attn.indexer.weights_proj.weight"
        scaled.append("attn.indexer.wq_b")
    if role.engram:
        yield from ("engram.q_weight", "engram.k_weight")
        scaled.extend(("engram.wkv", "engram.embed"))
    for projection in ("w1", "w2", "w3"):
        scaled.append(f"ffn.shared_experts.{projection}")
        scaled.extend(f"ffn.experts.{i}.{projection}" for i in range(experts))
    for stem in scaled:
        yield f"{stem}.weight"
        yield f"{stem}.scale"


class PrefillCheckpoint:
    """Read config.json only at construction. names lists required native keys,
    including scale partners and the tables read separately by EngramLookup.
    Partial indexed checkpoints need only provide the tensors requested by load.
    """

    def __init__(self, checkpoint_dir: Path):
        self.root = checkpoint_dir
        config = json.loads((checkpoint_dir / "config.json").read_text())["text_config"]
        self.text = config
        self.roles = prefill_roles(config)
        experts = config["n_routed_experts"]
        if type(experts) is not int or experts <= 0:
            raise ValueError("expected a positive n_routed_experts")
        self.names = frozenset(
            f"layers.{role.layer_id}.{name}" for role in self.roles for name in _layer_names(role, experts)
        ) | {"embed.weight"}

    def load(self, *names: str) -> dict[str, torch.Tensor]:
        """Return requested full checkpoint names, e.g. layers.2.ffn.experts.7.w1.weight.

        FP4/FP8 matrices are decoded to FP32 with their required scales. Unscaled
        tensors (including embed.weight) retain their native memory-mapped dtype.
        """
        partners = {}
        for name in names:
            if name not in self.names or name.endswith(".scale"):
                raise ValueError(f"Not a prefill weight: {name}")
            if name.endswith(".engram.embed.weight"):
                raise ValueError("Use EngramLookup to gather Engram embedding rows")
            if name.endswith(".weight"):
                scale = name.removesuffix(".weight") + ".scale"
                if scale in self.names:
                    partners[name] = scale

        tensors = load_tensors(self.root, {key: key for key in (*names, *partners.values())})
        for weight, scale in partners.items():
            decode = dequant_fp4 if ".ffn.experts." in weight else dequant_fp8
            tensors[weight] = decode(tensors[weight], tensors.pop(scale))
        return tensors
