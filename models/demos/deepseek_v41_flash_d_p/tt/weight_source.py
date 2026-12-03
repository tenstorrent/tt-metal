# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 (relpf/pone/PLAN.md, track "tail"): where each layer's weights come from. P's own (the default: the
checkpoint / P's laid-out caches, bit-identical to before) or rel7's resident tensors in the same process (one copy of
each weight on the device: rel7's decode reads them, P's prefill reads them in place).

Switches (tt/settings.py, all default ``own``):

    DENSE_SRC=rel7     + DENSE_SRC_LAYERS (default 21-39): the attention projections wq_b / wo_a / wo_b. rel7 keeps them
                       as P's tensor-parallel column shards (audit_share F4: chip column c holds heads [8c, 8c + 8), wo_a
                       group c with 512 zero rows first, wo_b rows of group c), so such a layer runs P's TP projection
                       path (ATTN_SP32_PROJ off for that layer only; tt/attention.py) with one zero head in front of
                       wo_a's input (the "lead" rows).
    EXPERTS_SRC=rel7   + EXPERTS_SRC_LAYERS (default 0-39): the routed experts. D5 (user, 2026-12-03): ONE copy, rel7's
                       ring-40 layout re-quantized with the MSE exponent (d_mse); P loads none of its own. The consumer
                       (router-row permutation + ring reader) is the share track's (state/pone_share_to_tail.md).
    ROPE_SRC=rel7      the RoPE cos / sin tables (values bit-identical, audit_share §7): TODO(share S5 / tail), refused
                       until a consumer exists.

The provider is installed by the process that owns rel7's model (rel7's tt/p_tail.Rel7Weights), before P is built:

    dense(layer)   -> {"wq_b": [1, 1, q_lora, H/TP x 512], "wo_a": [1, 1, lead + hpg x 512, rank],
                       "wo_b": [1, 1, rank, hidden], "lead": int}       per-chip shards, bfloat8_b TILE DRAM interleaved
    experts(layer) -> dict for the share track's consumer (keys agreed in state/pone_share_to_tail.md)
    rope(kind)     -> {"cos", "sin"} (kind "plain" | "yarn")

A provider never hands over a tensor P may free: P binds them, never deallocates them (tt/attention.py keeps them in
``self.wq_b`` etc. and nothing in P frees a module's weights). Nothing here imports ttnn."""

from __future__ import annotations

from .settings import settings

SOURCES = ("own", "rel7")
DENSE_KEYS = ("wq_b", "wo_a", "wo_b", "lead")

_provider = None


def parse_layers(spec: str) -> frozenset:
    """ "21-39" / "0,2,8" / "0-3,20" / "" -> the layer ids."""
    out = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            assert a <= b, f"layer range {part!r}: start after end"
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return frozenset(out)


def _source(switch: str, layers_switch: str | None, layer: int | None) -> str:
    src = settings.get(switch)
    if src == "own" or layers_switch is None or layer is None:
        return src
    return src if int(layer) in parse_layers(settings.get(layers_switch)) else "own"


def dense_source(layer: int) -> str:
    return _source("DENSE_SRC", "DENSE_SRC_LAYERS", layer)


def experts_source(layer: int) -> str:
    return _source("EXPERTS_SRC", "EXPERTS_SRC_LAYERS", layer)


def rope_source() -> str:
    return settings.get("ROPE_SRC")


def install(provider):
    """Install rel7's weight provider (None: uninstall); returns the previous one."""
    global _provider
    prev, _provider = _provider, provider
    return prev


def provider():
    return _provider


def _need(what: str, layer) -> object:
    if _provider is None:
        raise RuntimeError(
            f"{what}=rel7 for layer {layer}, but no rel7 weight provider is installed (rel7's tt/p_tail.Rel7Weights: "
            "weight_source.install(...) before P's model is built)"
        )
    return _provider


def dense(layer: int) -> dict | None:
    """The layer's attention projections from rel7 (DENSE_SRC=rel7 and the layer listed), else None (P's own)."""
    if dense_source(layer) != "rel7":
        return None
    d = _need("DENSE_SRC", layer).dense(int(layer))
    missing = [k for k in DENSE_KEYS if k not in d]
    assert not missing, f"rel7 dense provider: layer {layer} lacks {missing}"
    assert int(d["lead"]) >= 0 and int(d["lead"]) % 32 == 0, d["lead"]
    return dict(d)


def experts(layer: int) -> dict | None:
    """The layer's routed experts from rel7 (EXPERTS_SRC=rel7 and the layer listed: share's consumer reads them in
    place), else None (P's own copy). TODO(D5, share): the consumer (moe_block_v2_adapter / flat_routed_expert ring
    reader) takes the dict through build_moe_block_layer(.., shared=...)."""
    if experts_source(layer) != "rel7":
        return None
    return dict(_need("EXPERTS_SRC", layer).experts(int(layer)))


def rope(kind: str) -> dict | None:
    """The rope tables of ``kind`` ("plain" | "yarn") from rel7 (ROPE_SRC=rel7), else None."""
    if rope_source() != "rel7":
        return None
    raise NotImplementedError(
        "DS41_ROPE_SRC=rel7: TODO(share S5 / tail): a RopeTable whose rows come from rel7's CompactRope (ROW_MAJOR "
        "[P, 64], ROPE_SHARD=0); state/pone_share_to_tail.md"
    )
