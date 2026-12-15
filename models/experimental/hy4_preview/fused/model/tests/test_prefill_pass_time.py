# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a prefill pass of the stack goes: the stack alone in trace mode (tt/prefill_bridge.py PrefillBridge, one user
slot), its pass timed by the number of new tokens, by the context it runs behind, by where it starts on the 32-token
grid, and, with HY4_TTFT_MARKS=1, by stage (the capture split at the stage marks of utils/sub_device_trace.py; a
replay that waits for the device after every segment).

    HY4_TEST_TIMEOUT=2400 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 pytest <this file> -x          (board only)

Env: HY4_DM_LAYERS (6 | 78), HY4_TTFT_CHUNK (4096; another value builds a stack for TIMING only: its stripe is not
decode's), HY4_TTFT_MAX_SEQ (131072), HY4_TTFT_CTX (contexts, "0,8192,32768,94208"), HY4_TTFT_NEW (new tokens,
"32,512,1024,1600,2048,4096" cut to the chunk), HY4_TTFT_REPS (5), HY4_PDM_SHARED (layers with one copy of the experts:
the stack runs them sliced), HY4_TTFT_MARKS (1: the stage split), HY4_TTFT_OVERLAP (0: the stack built without its sub-device window around
dispatch: a one-segment capture), HY4_PD_PREFILL (tp32), HY4_TTFT_IDS_JSON (a golden's metadata.json: its ``token_ids``
are the prompt, repeated to the length needed; default the 3,000-token decode golden's prompt).
The fill of [0, max context) is also reported in total: its passes' seconds summed and the tokens a second.
Lines start with HY4_TTFT.
"""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, trace_region
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

CHUNK = int(os.environ.get("HY4_TTFT_CHUNK", str(pb.CHUNK)))
MAX_SEQ = int(os.environ.get("HY4_TTFT_MAX_SEQ", "131072"))
CTXS = [int(v) for v in os.environ.get("HY4_TTFT_CTX", "0,8192,32768,94208").split(",") if v]
NEW = [int(v) for v in os.environ.get("HY4_TTFT_NEW", "32,512,1024,1600,2048,4096").split(",") if v]
REPS = int(os.environ.get("HY4_TTFT_REPS", "5"))
LAYOUT = os.environ.get("HY4_PD_PREFILL", "tp32")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
MARKS = os.environ.get("HY4_TTFT_MARKS", "0") == "1"
OVERLAP = {"": None, "0": False, "1": True}[
    os.environ.get("HY4_TTFT_OVERLAP", "")
]  # (PrefillBridge(overlap_dispatch=))
# HY4_TTFT_CASES: several builds in ONE job, each a test of its own (its own mesh): names joined by commas, a name a
# set of flags joined by "+": "base" (the env above), "marks", "nomarks", "ov0" (overlap_dispatch False), "nosh" (no
# shared layers), "c<chunk>".
CASES = [c for c in os.environ.get("HY4_TTFT_CASES", "base").split(",") if c]


def case_of(name):
    """(chunk, stage marks, overlap_dispatch, shared layers) of a case name."""
    chunk, marks, overlap, shared = CHUNK, MARKS, OVERLAP, SHARED
    for flag in name.split("+"):
        if flag == "marks":
            marks = True
        elif flag == "nomarks":
            marks = False
        elif flag == "ov0":
            overlap = False
        elif flag == "nosh":
            shared = []
        elif flag.startswith("c") and flag[1:].isdigit():
            chunk = int(flag[1:])
        else:
            assert flag == "base", f"HY4_TTFT_CASES: flag {flag!r}"
    return chunk, marks, overlap, shared


galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


class Pass:
    """One pass of the stack's trace, timed: the input's upload, the staging (the eager copies of the input and of
    the metadata record into the trace's persistent tensors), the replay with its one wait."""

    def __init__(self, bridge, chunk):
        self.rt, self.kv, self.mesh, self.chunk = bridge.runtime, bridge.kv_caches, bridge.mesh_device, chunk
        self.sp = self.rt.config.sp_factor
        self.controller = self.rt._controller

    def __call__(self, ids, start, end, by_segment=False):
        from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor

        assert start % 32 == 0 and 0 < end - start <= self.chunk, (start, end)
        padded = [int(v) for v in ids[start:end]] + [0] * (self.chunk - (end - start))
        t0 = time.perf_counter()
        tt_in = prepare_prefill_input_tensor(padded, self.mesh, self.sp, False, pb.MESH, 0, chunk_start=start)
        ttnn.synchronize_device(self.mesh)
        t1 = time.perf_counter()
        md = self.rt._meta_words_dev((0, start, end))
        seen = {}
        replay = self.controller.replay

        def timed(variant=None):
            ttnn.synchronize_device(self.mesh)
            seen["t"] = time.perf_counter()
            seen["segments"] = self.segments() if by_segment else replay(variant)
            seen["end"] = time.perf_counter()

        self.controller.replay = timed
        try:
            self.rt.prefill_chunk(tt_in, self.kv, slot_id=0, actual_start=start, actual_end=end, metadata_msg=md)
            ttnn.synchronize_device(self.mesh)
        finally:
            self.controller.replay = replay
        t2 = time.perf_counter()
        ttnn.deallocate(md)
        return {
            "upload": t1 - t0,
            "stage": seen["t"] - t1,
            "replay": seen["end"] - seen["t"],
            "pass": t2 - t1,
            "segments": seen["segments"] if by_segment else None,
        }

    def segments(self):
        """The replay with a wait for the device after every step: [(what ended the segment, label, seconds of the
        segment, seconds of the host's step behind it)]."""
        c, out = self.controller, []
        t = time.perf_counter()
        pending = None
        before, k = getattr(self, "before_segment", None), 0
        for kind, payload in c._program:
            if kind == c._TRACE:
                if before is not None:  # (a soak's: the segment about to be waited for, on disk first)
                    before(k)
                k += 1
                ttnn.execute_trace(self.mesh, payload, cq_id=c.cq_id, blocking=False)
                ttnn.synchronize_device(self.mesh)
                now = time.perf_counter()
                pending, t = now - t, now
                continue
            if kind == c._LOAD:
                self.mesh.load_sub_device_manager(payload)
            elif kind == c._CLEAR:
                self.mesh.clear_loaded_sub_device_manager()
            else:
                assert kind == c._MARK, kind
            now = time.perf_counter()
            out.append((kind, payload if kind == c._MARK else None, pending, now - t))
            pending, t = None, now
        if pending is not None:
            out.append(("end", None, pending, 0.0))
        return out


def ms(values):
    return f"{1e3 * min(values):.1f} / {1e3 * statistics.median(values):.1f}"


def stage_table(segments, layers):
    """Segments by stage: a segment is named by the mark (or the sub-device switch) that ends it. Returns the lines."""
    by, per_layer, layer, host = {}, {}, 0, {"load": 0.0, "clear": 0.0}
    for kind, label, seconds, host_s in segments:
        if kind == "mark":
            name = label[0]
        else:
            name = {"load": "moe_to_dispatch", "clear": "dispatch", "end": "last_layer_kv_only"}[kind]
            if kind in host:
                host[kind] += host_s
        by.setdefault(name, []).append(seconds)
        per_layer[layer] = per_layer.get(layer, 0.0) + seconds
        if name == "ffn_out":  # (a layer's last segment)
            layer += 1
    total = sum(sum(v) for v in by.values())
    lines = [f"stages, a wait behind every segment: {len(segments)} segments, {1e3 * total:.1f} ms in all"]
    for name, v in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        lines.append(
            f"  {name:20s} {len(v):3d} x  sum {1e3 * sum(v):8.1f} ms ({100 * sum(v) / total:4.1f} %)  median {1e3 * statistics.median(v):6.2f} "
            f"min {1e3 * min(v):6.2f} max {1e3 * max(v):6.2f}"
        )
    lines.append(f"  host: sub-device load {1e3 * host['load']:.1f} ms, clear {1e3 * host['clear']:.1f} ms in all")
    lines.append("  per layer, ms: " + " ".join(f"{k}:{1e3 * v:.1f}" for k, v in sorted(per_layer.items())))
    # the segments in order, a line a layer: what ended the segment (a mark's stage; ">load" / ">clear": a sub-device
    # switch) and the segment's ms
    row, layer = [], 0
    for kind, label, seconds, _ in segments:
        name = label[0] if kind == "mark" else {"load": ">load", "clear": ">clear", "end": "end"}[kind]
        row.append(f"{name} {1e3 * seconds:.2f}")
        if name in ("ffn_out", "end"):
            lines.append(f"  layer {layer} in order: " + " | ".join(row))
            row, layer = [], layer + 1
    return lines


@galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("case", CASES)
def test_prefill_pass_time(mesh_device, case):
    if is_mock():
        pytest.skip("the prefill stack does not run on the mock")
    from models.demos.deepseek_v3_d_p.utils import sub_device_trace

    # a flag "trims" in the case name builds the stack with HY4_SHARED_TRIMS = $HY4_TTFT_CASE_TRIMS (the sliced MoE's
    # switches, tt/hy4/shared_experts.py); a case without it builds with none
    flags = case.split("+")
    os.environ["HY4_SHARED_TRIMS"] = os.environ.get("HY4_TTFT_CASE_TRIMS", "all") if "trims" in flags else ""
    case = "+".join(f for f in flags if f != "trims") or "base"
    CHUNK, MARKS, OVERLAP, SHARED = case_of(case)  # (shadow the module's: this case's)
    sub_device_trace.MARKS = MARKS  # (read by the controller's mark() when the capture runs)
    mesh, n = mesh_device, TD.LAYERS
    label = (
        f"prefill pass [{n} layers, {LAYOUT}, chunk {CHUNK}, {MAX_SEQ} positions, shared {SHARED or 'none'}"
        f", trims {os.environ['HY4_SHARED_TRIMS'] or 'none'}"
        f"{', stage marks' if MARKS else ''}{'' if OVERLAP is None else f', overlap_dispatch {OVERLAP}'}]"
    )
    ids_json = os.environ.get("HY4_TTFT_IDS_JSON")
    if ids_json:
        import json

        ids3000 = [int(t) for t in json.loads(open(ids_json).read())["token_ids"]]
    else:
        ids3000 = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    top = max(CTXS)
    assert top % CHUNK == 0 and top + CHUNK <= MAX_SEQ, (top, CHUNK, MAX_SEQ)
    ids = (ids3000 * ((top + 2 * CHUNK) // len(ids3000) + 1))[: top + 2 * CHUNK]
    shared = None
    d0 = pb.dram(mesh)
    if SHARED:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        shared = SharedLayers(mesh, SHARED)
        shared.register()
    bridge = pb.PrefillBridge(
        mesh,
        num_layers=n,
        num_users=1,
        max_seq_len=MAX_SEQ,
        use_trace=True,
        layout=LAYOUT,
        chunk=CHUNK,
        overlap_dispatch=OVERLAP,
    )
    try:
        t0 = time.perf_counter()
        bridge.build()
        d1 = pb.dram(mesh)
        # with the stage marks: the trace region in use after every segment the capture closes (per chip), i.e. each
        # segment's commands in bytes: what the device is handed for it at a replay, whatever its tensors hold
        seg_bytes, ctrl = [], bridge.runtime._controller
        if MARKS and ctrl is not None:
            split = ctrl._split

            def split_and_measure(kind, payload):
                split(kind, payload)
                try:  # (host-side allocator statistics only; never let the measurement break the capture)
                    seg_bytes.append(int(ctrl.trace_bytes()))
                except Exception as e:  # noqa: BLE001
                    seg_bytes.append(-1)
                    logger.warning(f"HY4_TTFT trace bytes: {e!r}")

            ctrl._split = split_and_measure
        bridge.runtime.capture_trace(bridge.kv_caches)
        ttnn.synchronize_device(mesh)
        d2 = pb.dram(mesh)
        c = bridge.runtime._controller
        if seg_bytes and min(seg_bytes) >= 0:
            c._split = split
            seg_bytes.append(int(c.trace_bytes()))
            names, at = [], 0
            for kind, payload in c._program:
                if kind != c._TRACE:
                    names.append(
                        payload[0] if kind == c._MARK else {c._LOAD: ">load", c._CLEAR: ">clear"}.get(kind, kind)
                    )
            names.append("end")
            sizes = [b - a for a, b in zip([0] + seg_bytes[:-1], seg_bytes)]
            logger.info(
                f"HY4_TTFT {label}: trace bytes a chip by segment, in order ({len(sizes)} segments, {seg_bytes[-1]} B "
                f"in all; a segment is named by what ended it): "
                + " | ".join(f"{name} {size}" for name, size in zip(names, sizes))
                + ("" if len(names) == len(sizes) else f" (names {len(names)}: not one a segment)")
            )
        kinds = {}
        for kind, _ in c._program:
            kinds[kind] = kinds.get(kind, 0) + 1
        caches = sum(
            int(torch.tensor(list(t.shape)).prod()) for t in (bridge.kv_caches.kvpe.storage, bridge.kv_caches.index)
        )
        logger.info(
            f"HY4_TTFT {label}: built and captured in {time.perf_counter() - t0:.0f} s; DRAM a chip GB: before "
            f"{d0['allocated_gb']:.3f}, built {d1['allocated_gb']:.3f}, captured {d2['allocated_gb']:.3f}; the two caches "
            f"{caches} values a chip; trace region {trace_region(mesh)}; the capture's program {kinds}"
        )
        run = Pass(bridge, CHUNK)
        # the context: [0, top) by full passes; each pass's time by where it starts
        fill = []
        for start in range(0, top, CHUNK):
            fill.append((start, run(ids, start, start + CHUNK)))
        if fill:
            picks = sorted({0, len(fill) // 4, len(fill) // 2, 3 * len(fill) // 4, len(fill) - 1})
            logger.info(
                f"HY4_TTFT {label} FILL of [0, {top}) by {len(fill)} full passes, replay ms by start: "
                + ", ".join(f"{fill[i][0]}: {1e3 * fill[i][1]['replay']:.1f}" for i in picks)
                + f"; first pass {1e3 * fill[0][1]['pass']:.1f} ms"
            )
            total = sum(f[1]["pass"] for f in fill)
            passes = sorted(f[1]["pass"] for f in fill)
            logger.info(
                f"HY4_TTFT {label} FILL TOTAL [0, {top}): {len(fill)} passes in {total:.3f} s (replays "
                f"{sum(f[1]['replay'] for f in fill):.3f} s), {top / total:.0f} tokens/s; pass min / median / max ms "
                f"{1e3 * passes[0]:.1f} / {1e3 * statistics.median(passes):.1f} / {1e3 * passes[-1]:.1f}"
            )
            logger.info(
                f"HY4_TTFT {label} FILL EVERY PASS [0, {top}), pass ms in order of start: "
                + " ".join(f"{1e3 * f[1]['pass']:.1f}" for f in fill)
            )
        # by new tokens and by context
        for ctx in CTXS:
            for new in [v for v in NEW if v <= CHUNK]:
                got = [run(ids, ctx, ctx + new) for _ in range(REPS)]
                logger.info(
                    f"HY4_TTFT {label} CTX {ctx} NEW {new}: pass min / median ms {ms([g['pass'] for g in got])} "
                    f"(replay {ms([g['replay'] for g in got])}, staging {ms([g['stage'] for g in got])}, the input's "
                    f"upload {ms([g['upload'] for g in got])})"
                )
        # off the chunk grid: the same tokens from a start on the 32-token grid inside a chunk
        for off in (1024, 1600, 2048, 3072):
            if off >= CHUNK or top < CHUNK:
                continue
            start = top - CHUNK + off  # (rows [top - CHUNK, top) are there: the pass rewrites [start, start + new))
            for new in (1024, CHUNK):
                if start + new > top + CHUNK or new > CHUNK:
                    continue
                got = [run(ids, start, start + new) for _ in range(REPS)]
                logger.info(
                    f"HY4_TTFT {label} OFF-GRID start {start} (= {top - CHUNK} + {off}) NEW {new}: pass min / median ms "
                    f"{ms([g['pass'] for g in got])} (replay {ms([g['replay'] for g in got])})"
                )
        if MARKS:
            for new in sorted({min(1600, CHUNK), CHUNK}):
                best = None
                for _ in range(3):
                    got = run(ids, top, top + new, by_segment=True)
                    if best is None or got["replay"] < best["replay"]:
                        best = got
                for line in stage_table(best["segments"], n):
                    logger.info(f"HY4_TTFT {label} CTX {top} NEW {new} {line}")
        logger.info(f"HY4_TTFT {label} done; DRAM a chip {pb.dram(mesh)}; trace region {trace_region(mesh)}")
    finally:
        bridge.close()
        if shared is not None:
            shared.close()


@galaxy
@pytest.mark.timeout(0)
def test_two_stacks(mesh_device):
    """HY4_TTFT_PAIR=<chunk> (1024 | 2048): the 4,096 stack and a SECOND stack built for that chunk on one set of
    weights (tt/prefill_bridge.py WeightMemo) and on the same two cache tensors, both captured: does it build, what
    the second one adds in DRAM and trace region, and the pass of each behind the same context, in turn. Timing and
    memory only: the short stack reads and writes the caches in ITS stripe (goal50/ttft/NOTES.md section 2)."""
    short = int(os.environ.get("HY4_TTFT_PAIR", "0"))
    if is_mock() or not short:
        pytest.skip("HY4_TTFT_PAIR=<chunk> on the board")
    # 2026-11-27 19:36 UTC, log g50t_pair1024_L6: both stacks built and captured (the second + 837 MB a chip at 6
    # layers), the 4,096 stack's passes ran, and the 1,024 stack's FIRST pass behind the context the 4,096 stack had
    # written (another stripe than the one it reads) ended in a device timeout: the board had to be reset. Do not run
    # the short stack's pass against caches in another stripe again.
    if os.environ.get("HY4_TTFT_PAIR_PASSES") != "this hung the board on 2026-11-27":
        pytest.skip("the second stack's pass against the first stack's caches hung the board (g50t_pair1024_L6)")
    mesh, n = mesh_device, TD.LAYERS
    label = f"two stacks [{n} layers, {LAYOUT}, chunks {pb.CHUNK} + {short}, {MAX_SEQ} positions, shared {SHARED or 'none'}]"
    ids3000 = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    top = max(CTXS)
    assert top % pb.CHUNK == 0 and top + pb.CHUNK <= MAX_SEQ, (top, MAX_SEQ)
    ids = (ids3000 * ((top + 2 * pb.CHUNK) // len(ids3000) + 1))[: top + 2 * pb.CHUNK]
    shared = None
    if SHARED:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        shared = SharedLayers(mesh, SHARED)
        shared.register()
    memo = pb.WeightMemo()
    gb = lambda: pb.dram(mesh)["allocated_gb"]
    first = pb.PrefillBridge(
        mesh, num_layers=n, num_users=1, max_seq_len=MAX_SEQ, use_trace=True, layout=LAYOUT, memo=memo
    )
    second = None
    try:
        d = [gb()]
        first.build()
        d.append(gb())
        first.runtime.capture_trace(first.kv_caches)
        ttnn.synchronize_device(mesh)
        d.append(gb())
        region1, loaded = trace_region(mesh), memo.misses
        second = pb.PrefillBridge(
            mesh, num_layers=n, num_users=1, max_seq_len=MAX_SEQ, use_trace=True, layout=LAYOUT, chunk=short, memo=memo,
            caches_from=first,
        )  # fmt: skip
        second.build()
        d.append(gb())
        second.runtime.capture_trace(second.kv_caches)
        ttnn.synchronize_device(mesh)
        d.append(gb())
        logger.info(
            f"HY4_TTFT {label}: DRAM a chip GB: start {d[0]:.3f}, the first stack built {d[1]:.3f}, captured {d[2]:.3f}, the "
            f"second built {d[3]:.3f} (+ {1e3 * (d[3] - d[2]):.0f} MB), captured {d[4]:.3f} (+ {1e3 * (d[4] - d[3]):.0f} MB); "
            f"weights: the first build loaded {loaded} cache files, the second took {memo.hits} of them from it and loaded "
            f"{memo.misses - loaded} of its own; trace region after the first {region1}, after both {trace_region(mesh)}"
        )
        long, narrow = Pass(first, pb.CHUNK), Pass(second, short)
        for start in range(0, top, pb.CHUNK):
            long(ids, start, start + pb.CHUNK)
        for turn in range(2):
            for name, run, new in (
                ("4096 stack", long, pb.CHUNK),
                ("4096 stack", long, short),
                (f"{short} stack", narrow, short),
            ):
                got = [run(ids, top, top + new) for _ in range(REPS)]
                logger.info(
                    f"HY4_TTFT {label} turn {turn} CTX {top} {name} NEW {new}: pass min / median ms "
                    f"{ms([g['pass'] for g in got])} (replay {ms([g['replay'] for g in got])})"
                )
        logger.info(f"HY4_TTFT {label} done; DRAM a chip {pb.dram(mesh)}")
    finally:
        if second is not None:
            second.close()
        first.close()
        if shared is not None:
            shared.close()


@galaxy
@pytest.mark.timeout(0)
def test_sliced_stage_times(mesh_device):
    """HY4_SHARED_STAGE_TIMES=1 HY4_PDM_SHARED=1,2: the sliced MoE's own stage times (tt/hy4/shared_experts.py: a
    wait behind every stage, eager) for a chunk full of tokens and for chunks that hold HY4_TTFT_NEW tokens, behind
    8,192: which stages follow the tokens. The stack untraced; lines HY4_TTFT .. SLICED."""
    if is_mock() or not SHARED or not os.environ.get("HY4_SHARED_STAGE_TIMES"):
        pytest.skip("HY4_SHARED_STAGE_TIMES=1 HY4_PDM_SHARED=<layers> on the board")
    from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

    mesh, n = mesh_device, TD.LAYERS
    ids3000 = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    ids = (ids3000 * 8)[: 3 * pb.CHUNK]
    shared = SharedLayers(mesh, SHARED)
    shared.register()
    bridge = pb.PrefillBridge(mesh, num_layers=n, num_users=1, max_seq_len=16384, layout=LAYOUT)
    try:
        bridge.build()
        sliced = [
            blk.ffn.hy4_sliced
            for blk in bridge.runtime.model.layers
            if getattr(getattr(blk, "ffn", None), "hy4_sliced", None)
        ]
        assert sliced, "no sliced layer in the stack"
        # HY4_TTFT_TRIMS: variants of HY4_SHARED_TRIMS joined by ";" ("none" = the path as it was), each run on the
        # same build in turn; every sliced layer's output of the last chunk is compared with the first variant's.
        variants = [v for v in os.environ.get("HY4_TTFT_TRIMS", "none").split(";") if v]
        from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import _trims

        for m in sliced:
            m.keep_output = True
        for new in [pb.CHUNK] + [v for v in NEW if v < pb.CHUNK]:
            reference = None
            for variant in variants:
                for m in sliced:
                    m.trims = _trims("" if variant == "none" else variant)
                best = None
                for _ in range(REPS):
                    bridge.prefill(ids[: 2 * pb.CHUNK + new])  # (two full chunks, then a chunk of ``new`` tokens)
                    stages = [dict(m.last_stage_ms) for m in sliced]  # (the LAST chunk's)
                    total = sum(sum(st.values()) for st in stages)
                    if best is None or total < best[0]:
                        best = (total, stages)
                outputs = [torch.stack(m.last_output) for m in sliced]
                if reference is None:
                    reference = outputs
                for layer, st, out, ref in zip(SHARED, best[1], outputs, reference):
                    same = int((out == ref).all(dim=-1).sum())
                    pcc = float(torch.corrcoef(torch.stack([out.flatten().double(), ref.flatten().double()]))[0, 1])
                    logger.info(
                        f"HY4_TTFT SLICED [{n} layers, shared {SHARED}] trims {variant}: a chunk of {new} tokens behind "
                        f"{2 * pb.CHUNK}, layer {layer}: {sum(st.values()):.2f} ms eager in all: {st}; output against "
                        f"{variants[0]}: rows equal in every value {same} of {out[..., 0].numel()}, pcc {pcc:.6f}, "
                        f"largest difference {float((out - ref).abs().max()):.4f}"
                    )
    finally:
        bridge.close()
        shared.close()


@galaxy
@pytest.mark.timeout(0)
def test_stack_soak(mesh_device):
    """HY4_SOAK_PASSES=<n>: the stack ALONE (no decode model, no pool), traced, replaying passes back to back: cold
    prompts of HY4_SOAK_PROMPT tokens (random token ids, a new prompt from position 0 when one is done), every pass
    full, until n passes ran or the device stops. BEFORE every replay one line (pass, prompt, start, end, UTC) is
    written, flushed and synced to HY4_SOAK_FILE, a path OUTSIDE the data volume (HY4_DATA_MOUNT): the pass a time-out happens in is on
    disk whatever the process can still do. HY4_SOAK_SYNC=1: a wait behind every trace segment (the time-out then
    names the segment: the line "segment k" of the file is the last one that completed). It ends in a device
    time-out when it reproduces the stack's hang: run it only when the lead has said so."""
    passes = int(os.environ.get("HY4_SOAK_PASSES", "0"))
    if is_mock() or not passes:
        pytest.skip("HY4_SOAK_PASSES=<n> on the board (it may end in a device time-out: the lead decides)")
    path = os.environ["HY4_SOAK_FILE"]
    assert not os.path.realpath(path).startswith(
        os.environ.get("HY4_DATA_MOUNT", "/mnt/data")
    ), "the counter file must survive an unmount of the data volume"
    prompt = int(os.environ.get("HY4_SOAK_PROMPT", "200704"))
    by_segment = os.environ.get("HY4_SOAK_SYNC", "0") == "1"
    every = int(os.environ.get("HY4_SOAK_EVERY", "50"))
    mesh, n = mesh_device, TD.LAYERS
    assert prompt % CHUNK == 0 and prompt <= MAX_SEQ, (prompt, CHUNK, MAX_SEQ)
    shared = None
    if SHARED:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        shared = SharedLayers(mesh, SHARED)
        shared.register()
    bridge = pb.PrefillBridge(
        mesh,
        num_layers=n,
        num_users=1,
        max_seq_len=MAX_SEQ,
        use_trace=True,
        layout=LAYOUT,
        chunk=CHUNK,
        overlap_dispatch=OVERLAP,
    )
    out = open(path, "a", buffering=1)

    def line(text):
        out.write(f"{time.strftime('%H:%M:%S', time.gmtime())} {text}\n")
        out.flush()
        os.fsync(out.fileno())

    try:
        bridge.build()
        bridge.runtime.capture_trace(bridge.kv_caches)
        ttnn.synchronize_device(mesh)
        c = bridge.runtime._controller
        label = (
            f"soak [{n} layers, shared {len(SHARED)} layers, trims {os.environ.get('HY4_SHARED_TRIMS') or 'none'}, "
            f"{c.num_segments} segments, prompts of {prompt}, {'a wait a segment' if by_segment else 'as served'}]"
        )
        line(f"START {label}: {passes} passes; pid {os.getpid()}")
        logger.info(f"HY4_TTFT {label}: built and captured; counter file {path}")
        run = Pass(bridge, CHUNK)
        if by_segment:

            def before_segment(k):
                out.write(f" segment {k}\n")
                out.flush()

            run.before_segment = before_segment
        done, conv, times = 0, 0, []
        while done < passes:
            g = torch.Generator().manual_seed(1000 + conv)
            ids = torch.randint(1000, 100000, (prompt,), generator=g).tolist()
            for start in range(0, prompt, CHUNK):
                line(f"pass {done} prompt {conv} [{start}, {start + CHUNK})")
                got = run(ids, start, start + CHUNK, by_segment=by_segment)
                times.append(got["pass"])
                done += 1
                if done % every == 0:
                    logger.info(
                        f"HY4_TTFT {label}: {done} passes, the last {every}: min / median ms {ms(times[-every:])}, "
                        f"max {1e3 * max(times[-every:]):.1f}"
                    )
                    line(f"ok {done} passes, median {1e3 * statistics.median(times[-every:]):.1f} ms")
                if done >= passes:
                    break
            conv += 1
        line(f"END {done} passes without a time-out")
        logger.info(f"HY4_TTFT {label}: {done} passes without a time-out; min / median ms {ms(times)}")
    finally:
        out.close()
        bridge.close()
        if shared is not None:
            shared.close()
