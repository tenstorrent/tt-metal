# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Whole-row serving composition. See graph.md and reference.md for coverage."""

from collections.abc import Sequence
from dataclasses import replace

from models.demos.deepseek_v3_d_p.analysis.dsv41 import ops
from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import ROW, H, Work, dense

Layer = dict[str, Work]


def reference(tokens: int, prefix: int = 0, *, replay: bool = False, lanes: int = 1, devices: int = 32) -> list[Layer]:
    """Ordered calls on a late query chip, one map per layer including the L20 protocol tail.

    tokens and prefix are per request. Equal, chip-aligned segments. 16 chips
    is an analytical whole-row projection for stage slicing. Four columns,
    EP across all participating devices and evenly distributed assignments.
    """
    if any(type(v) is not int for v in (tokens, prefix, lanes, devices)) or type(replay) is not bool:
        raise ValueError("expected integer geometry and boolean replay")
    if devices not in (16, 32) or lanes not in (1, 4) or tokens <= 0 or prefix < 0:
        raise ValueError("expected 16 or 32 devices, one or four positive segments and nonnegative prefix")
    peers = devices // lanes
    if tokens % (2 * peers) or prefix % (2 * peers):
        raise ValueError("need whole ratio-2 cache rows per chip")
    rows = tokens // peers
    start = prefix + tokens - rows
    keys = (tokens + prefix) // 2
    assignments = rows * 6
    experts = 384 // devices
    loads = [(assignments + i) // experts for i in range(experts)]
    remote = assignments - assignments // devices
    moe = ops.moe(rows, loads, remote_out=remote, remote_in=remote)
    layers: list[Layer] = []
    for i in range(21):
        layer: Layer = {}
        layers.append(layer)
        if i == 0:
            layer["embedding"] = Work(
                read_bytes=rows * ROW,
                write_bytes=4 * rows * ROW,
                fabric_bytes=rows * ROW * 3 // 4,
                missing=("ID lookup, initial coefficients",),
            )
        if i in (1, 14):
            layer["engram_gather"] = Work(
                fabric_bytes=3 * rows * 24 * 272,
                missing=("host n-gram lookup, upload and stream update",),
                untimed=(("host BFP8 bytes per chip", rows * 24 * 272),),
            )
            layer["engram"] = dense(4 * rows, 6144, 5 * H // 4)
            layer["engram_exchange"] = Work(fabric_bytes=rows * 5 * ROW * 3 // 4)
        if i != 20 or not replay:
            # Attribute the preceding FFN residual to its fused consumer,
            # except at Engram barriers and the end of replay.
            layer["mhc_attn"] = ops.mhc(rows, residual=i not in (0, 1, 14))
        if i < 20:
            layer["q_a"] = dense(rows, H, 1792)
            layer["q_b"] = dense(rows, 1280, 64 * 512)
            layer["window"] = Work(
                fabric_bytes=min(127, start) * 1024,
                missing=("window carry routing, norms, rotary and tile conversions",),
            )
        if i in (2, 8, 14, 20) and not replay:
            ratio = 1 if i == 20 else 2
            local = rows // ratio
            projection = dense(rows, H, 512 * ratio, x="bf16", weight="bf16")
            # Whole-row compressor emits FP32 (DJ tt/compressor.py:1298).
            layer["compress"] = replace(projection, write_bytes=2 * projection.write_bytes)
            layer["compress_gather"] = Work(
                read_bytes=2 * projection.write_bytes,
                write_bytes=8 * projection.write_bytes,
                fabric_bytes=6 * projection.write_bytes,
                missing=("pooling, norm, rotary and packed redistribution",),
            )
            layer["key_projection"] = dense(4 * local, 512, 128, x="bf16", weight="bf16")
            layer["cache"] = ops.cache(local, 4 * local)
        if i in (2, 8, 14):
            layer["index_q"] = dense(rows, 1280, 32 * 128, out="bfp4")
            layer["index_weight"] = dense(rows, H, 32, x="bf16", weight="bf16")
            layer["unpack_keys"] = ops.unpack_keys(keys * lanes * 4 // devices)
            if lanes == 1:
                layer.update(ops.selection(rows, start, ring=devices // 4, keys=keys))
            else:
                # DJ tt/owned_keys.py gathers just the owning segment before scoring.
                # All lanes decode locally. One lane is read by this rank's queries.
                table = ops.unpack_keys(keys).write_bytes
                shard = ops.unpack_keys(keys * 4 // devices).write_bytes
                layer["gather_keys"] = Work(
                    read_bytes=layer["unpack_keys"].write_bytes,
                    write_bytes=table,
                    fabric_bytes=table - shard,
                    missing=("owned send schedule and slot padding",),
                )
                layer.update(ops.selection(rows, start, ring=1, keys=keys, two_level=keys >= 196608))
            # Old rows may move early. New rows require this layer's cache writes.
            layer["history_old"] = ops.history(prefix // (2 * peers), peers)
            layer["history_new"] = ops.history(rows // 2, peers)
        if i < 20:
            layer["sdpa"] = ops.sdpa(rows, start, sparse=i >= 2)
            layer["o_a"] = dense(rows, 4096, 1024, groups=8)
            layer["o_b"] = dense(rows, 8192, H)
            layer["mhc_ffn"] = ops.mhc(rows, residual=True)
            layer["ffn_feed"] = Work(fabric_bytes=rows * ROW * 3 // 4)
            layer.update(moe)
            if i in (0, 13) or (i == 19 and replay):
                layer["residual_ffn"] = Work(
                    read_bytes=5 * rows * ROW,
                    write_bytes=4 * rows * ROW,
                    missing=("residual arithmetic and mix reads",),
                )
            layer["snapshot"] = Work(write_bytes=min(tokens, 128) * 1024, missing=("snapshot ownership and aliases",))
        layer["ack"] = Work(missing=("ack transport and handoff",), untimed=(("acks", 20 if i == 20 else 1),))
    return layers


def stage_ns(layers: Sequence[Layer], *, overlap: bool = False, cores: int = 120) -> float:
    """Partial serial sum or interruptible prefetch sensitivity using spare bandwidth.

    Preload only the next old table. Each eligible call contributes a fraction
    limited by BOTH residual DRAM and fabric budgets. No banking across
    deadlines, MoE overlap, or early reads of the current chunk.
    """
    pending = iter(layer["history_old"].bounds() for layer in layers if "history_old" in layer)
    table = next(pending, None)
    remaining = 1.0
    total = 0.0
    for layer in layers:
        for name, work in layer.items():
            cost = work.bounds(cores=cores)
            if cost is None:
                continue
            if name == "history_old":
                total += remaining * cost.ideal_ns
                table = next(pending, None)
                remaining = 1.0
                continue
            total += cost.ideal_ns
            if (
                overlap
                and "embedding" not in layer
                and table
                and table.ideal_ns
                and name in ("q_a", "q_b", "sdpa", "o_a", "o_b")
            ):
                spare = min(
                    (cost.ideal_ns - used) / demand
                    for used, demand in ((cost.dram_ns, table.dram_ns), (cost.fabric_ns, table.fabric_ns))
                    if demand
                )
                remaining = max(0.0, remaining - spare)
    return total
