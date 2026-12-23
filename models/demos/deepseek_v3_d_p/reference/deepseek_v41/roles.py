# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Logical DeepSeek V4.1 Flash prefill schedule, independent of cache placement."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillRole:
    """A full block or the terminal KV head.

    Every full block owns its window. kv_source owns both compressed KV and
    index keys. topk_source supplies the selections for sparse attention.
    An owner reads its own output. None means the corresponding path is absent.
    """

    layer_id: int
    compress_ratio: int
    kv_source: int | None
    topk_source: int | None
    engram: bool
    kv_only: bool

    @property
    def writes_compressed_kv(self) -> bool:
        """Includes the ratio-one head, which also writes index keys."""
        return self.layer_id == self.kv_source

    @property
    def runs_indexer(self) -> bool:
        return self.layer_id == self.topk_source


def prefill_roles(text_config: Mapping[str, object]) -> tuple[PrefillRole, ...]:
    """Parse the graph fields of HF config.json's text_config.

    Stop at the candidate source. Decode computes its candidates and top-k,
    so prefill only produces its compressed KV and index keys.
    """
    if not isinstance(text_config, Mapping) or text_config.get("model_type") != "deepseek_v41_text":
        raise ValueError("expected deepseek_v41_text model_type")

    def require_int(key: str, expected: int) -> int:
        value = text_config.get(key)
        if type(value) is not int or value != expected:
            raise ValueError(f"expected {key} = {expected}")
        return value

    depth = require_int("num_hidden_layers", 40)
    mtp = require_int("num_nextn_predict_layers", 3)
    head = require_int("candidate_source_layer_id", 20)

    def integers(key: str) -> list[int]:
        values = text_config.get(key)
        if not isinstance(values, list) or any(type(i) is not int for i in values):
            raise ValueError(f"expected integer list for {key}")
        return values

    def layers(key: str) -> list[int]:
        ids = integers(key)
        if ids != sorted(set(ids)) or any(i < 0 or i >= depth for i in ids):
            raise ValueError(f"expected strictly increasing layer IDs in [0, {depth}) for {key}")
        return ids

    ratios = integers("compress_ratios")
    if ratios != [0, 0] + [2] * (head - 2) + [1] * (depth - head) + [0] * mtp:
        raise ValueError("unsupported Flash compress_ratios")

    kv = layers("kv_source_layer_ids")
    index = layers("index_source_layer_ids")
    engram = layers("engram_layer_ids")
    if not kv or kv[0] != 2 or kv[-1] != head:
        raise ValueError("kv_source_layer_ids must start at the first compressed layer and end at the KV head")
    if [i for i in index if i <= head] != kv:
        raise ValueError("index_source_layer_ids must match KV sources through the KV head")
    if head in engram:
        raise ValueError("engram_layer_ids cannot include the KV-only head")

    roles = []
    owner = None
    for i in range(head + 1):
        if i in kv:
            owner = i
        roles.append(
            PrefillRole(
                layer_id=i,
                compress_ratio=ratios[i],
                kv_source=owner,
                topk_source=None if i == head else owner,
                engram=i in engram,
                kv_only=i == head,
            )
        )
    return tuple(roles)
