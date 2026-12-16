# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""One-Galaxy analytical alternatives. See layouts.md for placement and exclusions."""

from dataclasses import dataclass

from models.demos.deepseek_v3_d_p.analysis.dsv41 import ops
from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import ROW, H, I, Work, _tiles
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import Layer, reference, stage_ns


@dataclass(frozen=True)
class Stage:
    layers: list[Layer]
    ns: float
    weight_bytes: int
    working_bytes: int
    slot_bytes: int
    slots: int

    @property
    def total_bytes(self) -> int:
        return self.weight_bytes + self.working_bytes + self.slots * self.slot_bytes

    def slot_ceiling(self, capacity_bytes: int) -> int:
        """Optimistic count within the supplied per-chip DRAM allowance."""
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("expected positive integer byte budget")
        return max(0, (capacity_bytes - self.weight_bytes - self.working_bytes) // self.slot_bytes)


@dataclass(frozen=True)
class Scenario:
    stages: tuple[Stage, ...]
    handoff_bytes: int
    handoff_ns: float
    unsupported: tuple[str, ...]
    overlap: bool

    @property
    def latency_ns(self) -> float:
        return sum(s.ns for s in self.stages) + self.handoff_ns

    @property
    def interval_ns(self) -> float:
        """Independent chunks at sufficient queue depth, handoff blocks both meshes."""
        return max(s.ns for s in self.stages) + self.handoff_ns

    @property
    def early_latency_ns(self) -> float:
        """Cold pipeline only. Idle stage two can gather its leading source during A."""
        if len(self.stages) == 1 or "history_old" not in self.stages[1].layers[0]:
            return self.latency_ns
        a, b = self.stages
        # Measure exposed old work after any local overlap, preserving the next
        # prefetch deadline by retaining the zero-sized placeholder.
        first = b.layers[0]
        drained = [dict(first, history_old=Work()), *b.layers[1:]]
        exposed = b.ns - stage_ns(drained, overlap=self.overlap)
        return self.latency_ns - min(a.ns, exposed)


def _heads(layer: Layer, i: int, rows: int, end: int, tp: int) -> Layer:
    """Expand to joint query rows after latent projection. Restore owners after o_b."""
    joint = tp * rows
    result = {}
    for name, work in layer.items():
        if name == "q_b":
            # Gather BFP8 Q latent. Each chip already owns one contiguous piece.
            local = _tiles(rows, 1280, "bfp8")
            result["latent_gather"] = Work(read_bytes=local, write_bytes=tp * local, fabric_bytes=(tp - 1) * local)
            work = ops.dense(joint, 1280, 64 * 512 // tp)
        elif name == "sdpa":
            # Window halo arrives separately. Gather current KV every layer
            # and reuse the source's gathered picks for its entire group.
            local = rows * (1024 + (512 * 4 if i in (2, 8, 14) else 0))
            result["reader_gather"] = Work(read_bytes=local, write_bytes=tp * local, fabric_bytes=(tp - 1) * local)
            work = ops.sdpa(joint, end - joint, sparse=i >= 2, heads=64 // tp)
        elif name == "o_a":
            work = ops.dense(joint, 4096, 1024, groups=8 // tp)
        elif name == "o_b":
            result[name] = ops.dense(joint, 8192 // tp, H)
            result["output_scatter"] = Work(
                read_bytes=joint * ROW,
                write_bytes=rows * ROW,
                fabric_bytes=(joint - rows) * ROW,
                missing=("partial sum reduction and conversion",),
            )
            continue
        result[name] = work
    return result


def _weights(ids: range, devices: int, tp: int, shared: int) -> int:
    """Per-chip matrix storage. Load even on replay or with inactive experts."""
    full = len(ids) - int(20 in ids)
    sources = sum(i in ids for i in (2, 8, 14))
    replicated = _tiles(H, 1792, "bfp8")
    split = _tiles(1280, 32768, "bfp8") + 8 * _tiles(4096, 1024, "bfp8") + _tiles(8192, H, "bfp8")
    experts = 3 * (384 // devices) * _tiles(H, I, "bfp4")
    ffn = 3 * _tiles(H, I // shared, "bfp8") + _tiles(H // shared, 384)
    mhc = 2 * (_tiles(4 * H, 24) + _tiles(1, H))
    return (
        full * (replicated + split // tp + ffn + experts + 2 * mhc)
        + sources * (_tiles(H, 1024) + _tiles(1280, 4096, "bfp8") + _tiles(H, 32))
        + (sources + int(20 in ids)) * _tiles(512, 128)
        + (mhc + _tiles(H, 512)) * (20 in ids)
        + sum(i in ids for i in (1, 14)) * _tiles(6144, 5 * H // 4, "bfp8")
        + (0 in ids) * 129280 * ROW // 4
    )


def scenario(
    tokens: int,
    prefix: int = 0,
    *,
    tp: int | None = None,
    cut: int | None = None,
    lanes: int = 1,
    replay: bool = False,
    skew: int = 1,
    overlap: bool = False,
    slots: int | None = None,
    capacity_bytes: int | None = None,
) -> Scenario:
    """Per-lane tokens and prefix. tp=None selects DJ. skew multiplies hot-chip assignments."""
    if cut is not None and (type(cut) is not int or cut not in (8, 10, 14)):
        raise ValueError("cut must precede L8, L10 or L14")
    if tp is None and cut is not None:
        raise ValueError("DJ uses a single mesh")
    if tp is not None and (type(tp) is not int or tp not in (1, 2, 4, 8)):
        raise ValueError("expected TP 1, 2, 4 or 8")
    devices = 16 if cut else 32
    layers = reference(tokens, prefix, lanes=lanes, replay=replay, devices=devices)
    slots = lanes if slots is None else slots
    if type(slots) is not int or slots < lanes or type(overlap) is not bool:
        raise ValueError("need at least one slot per lane and boolean overlap")
    if type(skew) is not int or not 1 <= skew <= devices:
        raise ValueError("invalid hot-chip multiplier")
    heads = tp or 1
    shared = tp or 4
    if heads * lanes > devices:
        raise ValueError("head groups must stay within one lane")
    rows = tokens * lanes // devices
    end = tokens + prefix
    gaps = []
    if rows % 32:
        gaps.append("stripe violates DJ 32-token cache record alignment")
    if tp is not None:
        gaps.append("alternative kernel, routing and L1 fit unverified")
    if cut:
        gaps.append("split cache protocol and pipeline buffers unverified")
    assigned = rows * 6 * skew
    experts = 384 // devices
    local = assigned // devices
    remote = assigned - local
    # Unicast sensitivity. At high skew coalesce to one dispatch per remote token.
    moe = ops.moe(
        rows,
        [(assigned + j) // experts for j in range(experts)],
        tp=shared,
        remote_out=rows * 6 - local,
        remote_in=remote,
        dispatch_in=min(remote, rows * (devices - 1)),
    )
    for i in range(20):
        if heads > 1:
            layers[i] = _heads(layers[i], i, rows, end, heads)
        layers[i]["ffn_feed"] = Work(fabric_bytes=rows * ROW * (shared - 1) // shared)
        layers[i].update(moe)

    handoff = 0
    duration = 0.0
    ranges = [range(21)]
    if cut:
        ranges = [range(cut), range(cut, 21)]
        handoff = rows * (4 * ROW + 24 * 4 + (0 if cut == 14 else ROW))
        if cut == 10:
            # Forward gathered picks per TP rank, but only authoritative KV shards.
            handoff += rows * heads * 512 * 4 + end * lanes // (2 * devices) * 1024
            layers[10] = {
                "forwarded_history": ops.history(end * lanes // (2 * devices), devices // lanes),
                **layers[10],
            }
        # Four boundary pairs, two links each. Each pair relays four rank payloads.
        duration = Work(read_bytes=handoff, write_bytes=handoff, fabric_bytes=4 * handoff).bounds().ideal_ns

    stages = []
    # Capacity assumption: every slot reserves whole chunks at least through end.
    chunk = tokens * lanes
    extent = ((end + chunk - 1) // chunk) * chunk
    for ids in ranges:
        calls = layers[ids.start : ids.stop]
        served = (40 if ids.stop == 21 else ids.stop) - ids.start
        ratio2 = sum(i in ids for i in (2, 8, 14))
        kv = ((extent + 2 * devices - 1) // (2 * devices)) * (ratio2 + 2 * (20 in ids))
        slot = served * 128 * 1024 + ops.cache(kv, 4 * kv).write_bytes
        # Dedicated ping-pong history and handoff buffers plus residual streams
        # and one largest producer output (excluding the history buffers themselves).
        scratch = max(
            w.write_bytes
            for layer in calls
            for name, w in layer.items()
            if name not in ("history_old", "history_new", "forwarded_history")
        )
        working = 2 * handoff + 4 * rows * ROW + scratch + 2 * (end // 2) * 320
        stage = Stage(
            calls, stage_ns(calls, overlap=overlap), _weights(ids, devices, heads, shared), working, slot, slots
        )
        if capacity_bytes is not None and slots > stage.slot_ceiling(capacity_bytes):
            gaps.append(f"stage {len(stages) + 1} exceeds per-chip budget")
        stages.append(stage)
    return Scenario(tuple(stages), devices * handoff, duration, tuple(gaps), overlap)
