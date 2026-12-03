# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a prefill pass goes, segment by segment (goal50/pf): ONE prefill stack alone in a device session, in the
serving form's switches (as fused/short/tests/test_short_stack.py builds it: tp32, trace mode, the layers of
HY4_PDM_SHARED on one copy of the experts with HY4_SHARED_TRIMS, the stack's MTP level with HY4_PROMPT_ENTRIES=1),
built for passes of HY4_PF_ROWS rows (4096 = the long stack; 1024 / 2048 = the short one on the long stack's stripe),
captured with the stage marks (HY4_TTFT_MARKS=1: the coarse ones; 2: the fine ones too, utils/sub_device_trace.py).

    test_profile   (HY4_PF_OPS=1: the warm pass's operations by stage, from ttnn's graph tracker; the mock is enough)
                   the capture's segments in order with their trace bytes a chip; the pass timed as served (one
                   wait) by new tokens behind HY4_PF_CTX of context; then the pass with a wait behind EVERY segment,
                   HY4_PF_SEG_REPS times: per segment the minimum. A segment is named by what ended it (a mark's
                   stage, or "<the next mark's stage>:load" / ":clear" for a sub-device switch); everything goes to
                   HY4_PF_OUT as JSON (goal50/pf/profile.py turns it into the tables).

The mock builds no pass: there the test compiles the stack's warm pass (HY4_SP_MOCK_BUILD=1, no sub-device windows)
and stops. Lines start with HY4_PF.
"""

import json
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

ROWS = [int(v) for v in os.environ.get("HY4_PF_ROWS", "4096").split(",") if v]
MAX_SEQ = int(os.environ.get("HY4_PF_MAX_SEQ", "131072"))
CTX = int(os.environ.get("HY4_PF_CTX", "94208"))
NEW = [
    int(v) for v in os.environ.get("HY4_PF_NEW", "").split(",") if v
]  # (those the stack's rows hold; default: 32 and the rows)
REPS = int(os.environ.get("HY4_PF_REPS", "5"))
SEG_REPS = int(os.environ.get("HY4_PF_SEG_REPS", "5"))
LAYOUT = os.environ.get("HY4_PD_PREFILL", "tp32")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
MTP = os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1"
OUT = os.environ.get("HY4_PF_OUT", "")
MOCK_BUILD = os.environ.get("HY4_SP_MOCK_BUILD", "0") == "1"
OPS = os.environ.get("HY4_PF_OPS", "0") == "1"  # (the warm pass's operations by stage: OpsByStage; for the mock)

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def ms(values):
    return f"{1e3 * min(values):.1f} / {1e3 * statistics.median(values):.1f}"


class OpsByStage:
    """The operations of the stack's warm pass by stage (HY4_PF_OPS=1; the mock is enough: nothing has to run): a
    graph capture (ttnn.graph, RunMode.NORMAL: the tracker only records) cut at every stage mark the idle controller
    is handed. Per stage: the LEAF functions (a function with no function inside it: a device operation, or a call
    that launches nothing) by name. A failure of the tracker ends the recording, never the build."""

    def __init__(self):
        self.stages, self.ok, self._orig = [], True, None

    def start(self):
        from models.demos.deepseek_v3_d_p.utils import sub_device_trace

        cls, me = sub_device_trace.SubDeviceTraceController, self
        self._orig = cls.mark

        def mark(ctrl, label, fine=False):
            if not ctrl._capturing:
                me.cut(label)
            return me._orig(ctrl, label, fine)

        cls.mark = mark
        self._begin()

    def _begin(self):
        try:
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        except Exception as e:  # noqa: BLE001
            self.ok = False
            logger.warning(f"HY4_PF ops by stage: begin_graph_capture: {e!r}")

    def cut(self, label):
        if not self.ok:
            return
        try:
            nodes = ttnn.graph.end_graph_capture()
            self.stages.append((label, self.leaves(nodes)))
        except Exception as e:  # noqa: BLE001
            self.ok = False
            logger.warning(f"HY4_PF ops by stage: end_graph_capture at {label}: {e!r}")
            return
        self._begin()

    def stop(self):
        from models.demos.deepseek_v3_d_p.utils import sub_device_trace

        if self._orig is not None:
            sub_device_trace.SubDeviceTraceController.mark = self._orig
            self._orig = None
        if self.ok:
            self.ok = False
            try:
                self.stages.append((("tail", None), self.leaves(ttnn.graph.end_graph_capture())))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"HY4_PF ops by stage: the last end_graph_capture: {e!r}")

    @staticmethod
    def leaves(nodes):
        """{leaf function name: calls}, and under "<programs>" the program executions the tracker saw (one a chip)."""
        out, stack = {}, []
        for node in nodes:
            kind = node.get("node_type")
            if kind == "function_start":
                if stack:
                    stack[-1][1] = False
                stack.append([node.get("params", {}).get("name", "?"), True])
            elif kind == "function_end" and stack:
                name, leaf = stack.pop()
                if leaf:
                    out[name] = out.get(name, 0) + 1
            elif kind == "program_execution":
                out["<programs>"] = out.get("<programs>", 0) + 1
        return out

    def lines(self):
        """A line a stage of every layer, and the stages summed over the layers."""
        out, total = [], {}
        for (stage, layer), ops in self.stages:
            n = sum(v for k, v in ops.items() if k != "<programs>")
            body = ", ".join(f"{k} {v}" for k, v in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])))
            out.append(f"layer {layer} {stage}: {n} leaf calls: {body}")
            t = total.setdefault(stage, {})
            for k, v in ops.items():
                t[k] = t.get(k, 0) + v
        return out, total


def segment_names(controller):
    """The capture's trace segments in replay order (variant regions flattened, per variant): [(name, layer)]. A
    segment is named by what ended it: a mark's stage, or '<stage of the next mark>:load' / ':clear' for a
    sub-device switch, 'variants' for the segment in front of a variant region, 'end' for the last one."""
    c = controller

    def walk(program, prefix):
        out, pending = [], False  # (pending: a trace segment waiting for the step that names it)
        for kind, payload in program:
            if kind == c._TRACE:
                if pending:
                    out.append(["?", None])  # (two traces in a row: not expected)
                pending = True
                continue
            if kind == c._VARIANTS:
                if pending:
                    out.append([prefix + "variants", None])
                    pending = False
                for name in sorted(payload):
                    out.extend(walk(payload[name], f"{prefix}variant {name} "))
                continue
            if pending:
                if kind == c._MARK:
                    out.append([prefix + str(payload[0]), payload[1]])
                else:
                    out.append([prefix + ":" + {c._LOAD: "load", c._CLEAR: "clear"}.get(kind, str(kind)), None])
                pending = False
        if pending:
            out.append([prefix + "end", None])
        return out

    names = walk(c._program, "")
    # a host step's segment belongs to the stage (and the layer) of the next mark
    nxt = ("tail", None)
    for entry in reversed(names):
        if entry[1] is not None:
            nxt = (entry[0], entry[1])
        elif entry[0].endswith((":load", ":clear")):
            entry[0], entry[1] = nxt[0] + entry[0][entry[0].rindex(":") :], nxt[1]
    return [tuple(e) for e in names]


class Pass:
    """One pass of the stack's trace, timed: as served (the replay with its one wait), or with a wait behind every
    segment (the walker below does what SubDeviceTraceController._replay_steps does, plus the waits)."""

    def __init__(self, bridge):
        self.bridge, self.rt, self.kv, self.mesh = bridge, bridge.runtime, bridge.kv_caches, bridge.mesh_device
        self.chunk, self.sp = bridge.chunk, bridge.runtime.config.sp_factor
        self.controller = self.rt._controller

    def walk(self, program, variant, out):
        c = self.controller
        for kind, payload in program:
            if kind == c._TRACE:
                t0 = time.perf_counter()
                ttnn.execute_trace(self.mesh, payload, cq_id=c.cq_id, blocking=False)
                ttnn.synchronize_device(self.mesh)
                out.append(time.perf_counter() - t0)
            elif kind == c._LOAD:
                self.mesh.load_sub_device_manager(payload)
            elif kind == c._CLEAR:
                self.mesh.clear_loaded_sub_device_manager()
            elif kind == c._VARIANTS:
                assert variant in payload, (variant, sorted(payload))
                for name in sorted(payload):  # (keep one slot a captured segment: the variants not run stay None)
                    if name == variant:
                        self.walk(payload[name], variant, out)
                    else:
                        out.extend([None] * sum(1 for k, _ in payload[name] if k == c._TRACE))
            elif kind == c._MARK:
                pass
            else:
                raise AssertionError(f"a host step of kind {kind!r} in the capture: not a measurement capture")

    def __call__(self, ids, start, end, by_segment=False):
        from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor

        assert start % 32 == 0 and 0 < end - start <= self.chunk, (start, end)
        padded = [int(v) for v in ids[start:end]] + [0] * (self.chunk - (end - start))
        tt_in = prepare_prefill_input_tensor(padded, self.mesh, self.sp, False, pb.MESH, 0, chunk_start=start)
        extra = {}
        if self.bridge.mtp_levels:
            extra = dict(mtp_tokens=self.bridge.lookahead(ids, start, end), provided_levels=self.bridge.mtp_levels)
        ttnn.synchronize_device(self.mesh)
        t1 = time.perf_counter()
        md = self.rt._meta_words_dev((0, start, end))
        seen = {}
        replay = self.controller.replay

        def timed(variant=None):
            ttnn.synchronize_device(self.mesh)
            seen["t"] = time.perf_counter()
            if by_segment:
                seen["segments"] = []
                self.walk(self.controller._program, variant, seen["segments"])
            else:
                replay(variant)
            ttnn.synchronize_device(self.mesh)
            seen["end"] = time.perf_counter()

        self.controller.replay = timed
        try:
            self.rt.prefill_chunk(
                tt_in, self.kv, slot_id=0, actual_start=start, actual_end=end, metadata_msg=md, **extra
            )
            ttnn.synchronize_device(self.mesh)
        finally:
            self.controller.replay = replay
        t2 = time.perf_counter()
        ttnn.deallocate(md)
        return {
            "stage": seen["t"] - t1,
            "replay": seen["end"] - seen["t"],
            "pass": t2 - t1,
            "segments": seen.get("segments"),
        }


def prompt_ids(n):
    ids = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    return (ids * (n // len(ids) + 1))[:n]


@galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("rows", ROWS)
def test_profile(mesh_device, rows):
    if is_mock() and not MOCK_BUILD:
        pytest.skip("the prefill stack does not run on the mock (HY4_SP_MOCK_BUILD=1 compiles its warm pass)")
    from models.demos.deepseek_v3_d_p.tt.hy4 import ihc_fused
    from models.demos.deepseek_v3_d_p.utils import sub_device_trace

    mesh, n = mesh_device, TD.LAYERS
    short = rows != pb.CHUNK
    fuse = ",".join(sorted(ihc_fused.fuse())) or "none"
    label = (
        f"profile [{n} layers, {LAYOUT}, {rows} rows a pass, {MAX_SEQ} positions, shared {SHARED or 'none'}, trims "
        f"{os.environ.get('HY4_SHARED_TRIMS', '') or 'none'}, fuse {fuse}"
        + (", the stack's MTP level" if MTP else "")
        + f", marks {'fine' if sub_device_trace.FINE_MARKS else 'coarse' if sub_device_trace.MARKS else 'none'}]"
    )
    shared = None
    if SHARED:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        shared = SharedLayers(mesh, SHARED)
        shared.register()
    restore_mla = None
    if is_mock():
        import contextlib

        from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA

        restore_mla = ttMLA._sub_device_manager
        ttMLA._sub_device_manager = contextlib.contextmanager(lambda self, manager_id: (yield))
        os.environ["TT_SPARSE_MLA_OVERLAP_PROFILE"] = "off"
    bridge = pb.PrefillBridge(
        mesh,
        num_layers=n,
        num_users=1,
        max_seq_len=MAX_SEQ,
        use_trace=True,
        layout=LAYOUT,
        **({"mtp_levels": 1} if MTP else {}),
        **({"chunk": rows, "cache_chunk": pb.CHUNK} if short else {}),
        **({"overlap_dispatch": False} if is_mock() else {}),
    )
    ops = OpsByStage() if OPS else None
    try:
        t0 = time.perf_counter()
        if ops is not None:
            ops.start()
        try:
            bridge.build()
        finally:
            if ops is not None:
                ops.stop()
        if ops is not None and ops.stages:
            per_stage, total = ops.lines()
            for line in per_stage:
                logger.info(f"HY4_PF {label} OPS {line}"[:3000])
            if OUT:
                os.makedirs(os.path.dirname(OUT), exist_ok=True)
                with open(f"{OUT}_{rows}_ops.json", "w") as f:
                    json.dump({"label": label, "stages": [[list(k), v] for k, v in ops.stages]}, f)
                logger.info(f"HY4_PF {label}: the warm pass's operations by stage saved to {OUT}_{rows}_ops.json")
        if is_mock():
            logger.info(f"HY4_PF {label}: built on the mock, its warm pass compiled (no sub-device windows)")
            return
        # the trace region in use after every segment the capture closes: each segment's commands in bytes a chip
        ctrl, seg_bytes = bridge.runtime._controller, []
        split, variants = ctrl._split, ctrl.capture_variants

        def used():
            try:  # (the allocator's books only; never let the measurement break the capture)
                return int(ctrl.trace_bytes())
            except Exception as e:  # noqa: BLE001
                logger.warning(f"HY4_PF trace bytes: {e!r}")
                return -1

        def split_and_measure(kind, payload):
            split(kind, payload)
            seg_bytes.append(used())

        # A capture that an exception leaves OPEN takes the device's close down with it (2026-11-30 18:33: the board
        # had to be reset). With the fine marks a segment with no program in it would be such an exception, so: one
        # small program compiled now, and if the capture fails while a segment is open, that program is run into the
        # segment and the segment closed before the exception goes on.
        spare = ttnn.from_torch(
            torch.zeros(1, 1, ttnn.TILE_SIZE, ttnn.TILE_SIZE), layout=ttnn.TILE_LAYOUT, device=mesh, dtype=ttnn.bfloat16
        )
        ttnn.deallocate(ttnn.add(spare, spare))
        ttnn.synchronize_device(mesh)
        ctrl._split = split_and_measure
        try:
            bridge.capture()
        except BaseException:
            if ctrl._capturing and ctrl._current_tid is not None:
                logger.error("HY4_PF the capture failed with a segment open: closing the segment before going on")
                try:
                    ttnn.deallocate(ttnn.add(spare, spare))
                    ttnn.end_trace_capture(mesh, ctrl._current_tid, cq_id=ctrl.cq_id)
                    ctrl._program.append((ctrl._TRACE, ctrl._current_tid))
                except BaseException as e:  # noqa: BLE001
                    logger.error(f"HY4_PF the open segment could not be closed: {e!r}")
                ctrl._current_tid, ctrl._capturing = None, False
            raise
        ttnn.synchronize_device(mesh)
        ctrl._split = split
        total_bytes = used()
        names = segment_names(ctrl)
        kinds = {}
        for kind, _ in ctrl._program:
            kinds[kind] = kinds.get(kind, 0) + 1
        # bytes: the splits give the segments of the main program in order; a variant region's are not split out
        main = sum(1 for kind, _ in ctrl._program if kind == ctrl._TRACE)
        sizes = [b - a for a, b in zip([0] + seg_bytes[:-1], seg_bytes)] if seg_bytes and min(seg_bytes) >= 0 else []
        logger.info(
            f"HY4_PF {label}: built and captured in {time.perf_counter() - t0:.0f} s; trace region {trace_region(mesh)}, "
            f"the capture {total_bytes} B a chip in {ctrl.num_segments} segments ({main} in the main program) {kinds}; "
            f"{len(sizes)} split sizes"
        )
        run = Pass(bridge)
        ids = prompt_ids(CTX + 2 * pb.CHUNK)
        if CTX:
            fill = [run(ids, s, min(s + rows, CTX)) for s in range(0, CTX, rows)]
            logger.info(
                f"HY4_PF {label} FILL of [0, {CTX}) by {len(fill)} full passes: replay ms min / median "
                f"{ms([p['replay'] for p in fill])}"
            )
        record = {"label": label, "rows": rows, "layers": n, "ctx": CTX, "names": names, "bytes": sizes, "runs": {}}
        for tokens in [t for t in NEW if t <= rows] or sorted({32, rows}):
            got = [run(ids, CTX, CTX + tokens) for _ in range(REPS)]
            logger.info(
                f"HY4_PF {label} CTX {CTX} NEW {tokens}: AS SERVED pass min / median ms {ms([g['pass'] for g in got])} "
                f"(replay {ms([g['replay'] for g in got])}, staging {ms([g['stage'] for g in got])})"
            )
            segs = [run(ids, CTX, CTX + tokens, by_segment=True) for _ in range(SEG_REPS)]
            per = list(zip(*[s["segments"] for s in segs]))
            assert len(per) == len(names), f"{len(per)} timed segments, {len(names)} named"
            best = [None if v[0] is None else min(v) for v in per]
            total = sum(b for b in best if b is not None)
            ran = sum(1 for b in best if b is not None)
            served = min(g["replay"] for g in got)
            logger.info(
                f"HY4_PF {label} CTX {CTX} NEW {tokens}: A WAIT BEHIND EVERY SEGMENT: {ran} segments, sum of the "
                f"minima {1e3 * total:.1f} ms (a whole such replay min {1e3 * min(s['replay'] for s in segs):.1f}) "
                f"against {1e3 * served:.1f} as served: {1e6 * (total - served) / max(ran, 1):.0f} us a segment more"
            )
            record["runs"][str(tokens)] = {
                "served_replay_ms": [1e3 * g["replay"] for g in got],
                "served_pass_ms": [1e3 * g["pass"] for g in got],
                "segment_ms_min": [None if b is None else 1e3 * b for b in best],
                "segment_ms_median": [None if v[0] is None else 1e3 * statistics.median(v) for v in per],
            }
        if OUT:
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            path = f"{OUT}_{rows}.json"
            with open(path, "w") as f:
                json.dump(record, f)
            logger.info(f"HY4_PF {label}: the segments saved to {path}")
    finally:
        if restore_mla is not None:
            from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA

            ttMLA._sub_device_manager = restore_mla
            os.environ.pop("TT_SPARSE_MLA_OVERLAP_PROFILE", None)
        bridge.close()
        if shared is not None:
            shared.close()
