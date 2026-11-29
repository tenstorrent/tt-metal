# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The L1 a form of the decode model leaves, and the launches of its pass's trace that are recorded with a stall, on
the mesh as DecodeModel.open opens it (the kernel config ring 16,384 B longer than the device's default:
fused/model/program.py worker_l1_size). The method is fused/model/tests/test_launch_ring.py's (the JIT cache's
binaries per program, the host's layout of the ring replayed); here for the pass WITH DRAFTS, whose trace has more
programs (the block input's, the MTP layer's, the draft heads', per draft step again).

    HY4_MOCK=1 HY4_RING_FORM=draft pytest <this file>          (mock only: nothing runs)

Run it ALONE, one pytest process (as test_launch_ring.py): a kernel's binaries are found by the files its compile
rewrites, and a kernel an earlier test of the same process compiled is not compiled again ("no binary of .. was
written while its program was prepared").

HY4_RING_FORM   plain   DecodeModel as it is (no frame tables)
                tables  DecodeModel(tables=True)
                draft   DecodeModel(tables=True, mtp=True) with set_draft_input(block, steps=2): ranges, chain "rows"
HY4_RING_SHARDED=1      the embedding table (and the draft form's token table) sharded by token id (shard_tables)
HY4_RING_EXTRA=<bytes>  the ring's extra bytes (default: the model's, 16,384); HY4_SPEC_LAYERS (6), HY4_SPEC_SPLIT
Lines start with HY4_G50D.
"""

import os
import re
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import DEFAULT_RING, ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_launch_ring as RL

FORM = os.environ.get("HY4_RING_FORM", "draft")
LAYERS = int(os.environ.get("HY4_SPEC_LAYERS", "6"))
SPLIT = os.environ.get("HY4_SPEC_SPLIT", "tp8g4")
SHARDED = os.environ.get("HY4_RING_SHARDED", "0") == "1"
STEPS = int(os.environ.get("HY4_SPEC_STEPS", "2"))
# HY4_RING_MTP_FULL=1 (the 78-layer replay only; goal50/draft/PROMPT_ENTRIES.md section 5, stage B's ring question):
# the pass as it would be with the MTP layer as a FULL-indexer layer, replayed with stand-ins: the fill's P1 takes a
# full layer's P1's bytes and a scan, the merges and a cut (a backbone full layer's, as programs of their own: the
# MTP layer's site is another, so its binaries are not the backbone's entries) are launched in front of its P2; the
# draft steps as they are (they keep the fill's picks). Nothing of stage B is built: the sizes are the backbone's.
MTP_FULL = os.environ.get("HY4_RING_MTP_FULL", "0") == "1"


def structure(desc, mesh_shape):
    """What makes two launches the same program for the ring (one entry of binaries): the kernels with their compile
    time arguments and defines, on their cores, chip by chip."""
    rows, cols = mesh_shape
    out = []
    for coord in [(r, c) for r in range(rows) for c in range(cols)]:
        mc = ttnn.MeshCoordinate(*coord)
        try:
            prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        except Exception:
            continue
        kernels = sorted(
            (RL.Cache.signature(k), tuple(sorted((c.x, c.y) for c in ttnn.corerange_to_cores(k.core_ranges))))
            for k in prog.kernels
        )
        out.append((coord, tuple(kernels)))
    return hash(tuple(out))


def buffers(desc, mesh_shape):
    """The largest set of program-allocated circular buffers on one core: (bytes, chip, core)."""
    rows, cols = mesh_shape
    worst = (0, None, None)
    for coord in [(r, c) for r in range(rows) for c in range(cols)]:
        mc = ttnn.MeshCoordinate(*coord)
        try:
            prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        except Exception:
            continue
        per_core = {}
        for cb in prog.cbs:
            backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
            if backed:
                continue
            for c in ttnn.corerange_to_cores(cb.core_ranges):
                per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
        if per_core:
            core = max(per_core, key=per_core.get)
            if per_core[core] > worst[0]:
                worst = (per_core[core], coord, core)
    return worst


@pytest.mark.timeout(0)
def test_draft_ring(monkeypatch):
    assert is_mock(), "mock only: HY4_MOCK=1"
    extra = DM.ring_worker_l1(FORM == "draft")
    ring = DEFAULT_RING + (RL.DEFAULT_WORKER_L1 - extra)
    cache = RL.Cache()
    seen = []  # (name, structure, non-binary bytes, binary bytes, buffers)
    real = ttnn.experimental.prepare_generic_op
    state = {"on": False, "n": 0}

    def wrapped(io, desc):
        t0 = time.time_ns() - 2_000_000
        out = real(io, desc)
        if not state["on"]:
            return out
        shape = tuple(model.mesh.shape)
        kernels = []
        for coord in [(r, c) for r in range(shape[0]) for c in range(shape[1])]:
            mc = ttnn.MeshCoordinate(*coord)
            try:
                kernels += list(desc[ttnn.MeshCoordinateRange(mc, mc)].kernels)
            except Exception:
                continue
        cache.attribute(kernels, t0)
        (total, parts, coord, core, ks), _ = RL.program_entry(desc, shape, cache)
        seen.append(
            (state["n"], structure(desc, shape), parts["rta"] + parts["sems"] + parts["cbs"], parts["text"], buffers(desc, shape))
        )
        state["n"] += 1
        return out

    kwargs = dict(layers=LAYERS, max_positions=8192, check_every=0, mlp_split=SPLIT, shard_tables=SHARDED)
    if FORM == "draft":
        kwargs.update(tables=True, mtp=True)
    elif FORM == "tables":
        kwargs.update(tables=True)
    model = DM.DecodeModel.open(**kwargs)
    try:
        st = model.st
        if FORM == "draft":
            from models.experimental.hy4_preview.fused.mtp import block_input as BI

            table = torch.full((model.vocab, 6144), 1.0, dtype=torch.bfloat16)
            model.set_draft_input(BI.DeviceBlockInput(model, BI.Parts(), table), steps=STEPS)
        if model.tables:
            model.set_tables([model.identity_frames(r) for r in range(ROWS)])
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        core, tensors = view.total_bytes_per_bank, view.total_bytes_allocated_per_bank
        monkeypatch.setattr(ttnn.experimental, "prepare_generic_op", wrapped)
        state["on"] = True
        model._inputs([1] * ROWS, [0] * ROWS)
        model._launch()
        state["on"] = False
        # the pass's launches by name, in the order _launch queues them
        ins = 2 if getattr(model.ein, "sharded", False) else 1
        names = [f"IN{'ab'[i] if ins == 2 else ''}" for i in range(ins)] + [n for n, _, _ in model.programs] + ["HEAD"]
        if FORM == "draft":
            tins = 2 if getattr(model.draft_block.tin, "sharded", False) else 1
            tail = lambda tag: (
                [f"tin{'ab'[i] if tins == 2 else ''}{tag}" for i in range(tins)]
                + [f"post{tag}", f"hidden{tag}", f"gather{tag}", f"p1[mtp]{tag}", f"p2[mtp]{tag}", f"mlp[mtp]{tag}", f"head{tag}"]
            )
            names += tail("") + [n for i in range(len(model.draft_steps)) for n in tail(f".s{i + 1}")]
        assert len(names) == len(seen), (len(names), len(seen))
    finally:
        model.close()
    label = (
        f"ring and L1 [{FORM}, {LAYERS} layers, {SPLIT}{', tables sharded by token id' if SHARDED else ''}, the mesh's ring "
        f"{ring} B]"
    )
    worst = max(seen, key=lambda s: s[4][0])
    spare = core - tensors - worst[4][0]
    logger.info(
        f"HY4_G50D {label} L1: a core's allocatable L1 {core} B (worker_l1_size {extra}), tensors {tensors} B, the largest "
        f"set of a program's own buffers {worst[4][0]} B ({names[worst[0]]}, chip {worst[4][1]}, core {worst[4][2]}): "
        f"{spare} B to spare; every program of the pass was prepared on the mock"
    )
    assert spare >= 0
    launches = [(sid, nb, b) for _, sid, nb, b, _ in seen]
    distinct = {}
    for (_, sid, nb, b, _), name in zip(seen, names):
        distinct.setdefault(sid, (name, b))
    logger.info(
        f"HY4_G50D {label}: {len(launches)} launches of {len(distinct)} programs; binaries (the largest kernel group) by "
        f"program: { {n: b for n, b in distinct.values()} }; together {sum(b for _, b in distinct.values())} B"
    )

    def report(seq, seq_names, what):
        for r in sorted({ring, DEFAULT_RING} | {DEFAULT_RING + k * 2048 for k in (2, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128)}):
            got = RL.trace_stalls(seq, r)
            direct = [seq_names[i] for i, g in enumerate(got) if g[0] == 1]
            by = {}
            for n in direct:
                key = re.sub(r"\[\d+\]", "", n)
                by[key] = by.get(key, 0) + 1
            logger.info(
                f"HY4_G50D {label} {what} RING {r} B{' (the mesh)' if r == ring else ''}: {len(seq)} launches, binaries "
                f"written again at {sum(1 for g in got if g[2])}, a stall on the program directly before at "
                f"{len(direct)}: {by}"
            )

    report(launches, names, f"{LAYERS} LAYERS")
    # ---- the 78-layer pass from the same programs (the checkpoint's full-indexer layers; layer 0 dense): the
    # backbone's layers by kind, then the tail as it was collected
    if LAYERS != 78:
        ins = [i for i, n in enumerate(names) if n.startswith("IN")]
        of_layer = lambda k: [i for i, n in enumerate(names) if n.endswith(f"[{k}]")]
        full78 = [n for n in range(78) if DM.PP.is_full(n)]
        kinds = {"first": of_layer(0), "full": of_layer(1), "shared": of_layer(2)}
        assert DM.PP.is_full(1) and not DM.PP.is_full(2) and all(kinds.values())
        head = names.index("HEAD")
        order = list(ins) + kinds["first"]
        long_names = [names[i] for i in order]
        for n in range(1, 78):
            idx = kinds["full" if n in full78 else "shared"]
            order += idx
            long_names += [names[i].split("[")[0] + f"[{n}]" for i in idx]
        order += list(range(head, len(names)))
        long_names += names[head:]
        long = [launches[i] for i in order]
        report(long, long_names, "78 LAYERS (from these programs)")
        # the ring's extra bytes in steps of 64 B (worker_l1_size takes any multiple of 64): the launches of the
        # 78-layer pass that stall on the program directly before
        scan = {}
        for more in range(8192, 24576 + 1, 64):
            scan[more] = sum(1 for g in RL.trace_stalls(long, DEFAULT_RING + more) if g[0] == 1)
        runs, start = [], None
        for more in sorted(scan):
            if start is None or scan[more] != scan[start]:
                if start is not None:
                    runs.append((start, prev, scan[start]))
                start = more
            prev = more
        runs.append((start, prev, scan[start]))
        logger.info(
            f"HY4_G50D {label} 78 LAYERS, stalls on the program directly before by the ring's extra bytes (from, to, "
            f"stalls), 64 B steps: {runs}"
        )
        if MTP_FULL and FORM == "draft":
            full = kinds["full"]  # a full layer's launches at 6 layers: p1, scan, merge .., cut, p2, mlp
            kind_of = lambda i: names[i].split("[")[0]
            p1f = next(i for i in full if kind_of(i) == "p1")
            chain = [i for i in full if kind_of(i) in ("scan", "merge", "cut")]
            b_seq, b_names = [], []
            for entry, name in zip(long, long_names):
                if name == "p1[mtp]":  # (the fill's P1 with the key append: a full layer's P1's bytes, its own program)
                    b_seq.append(("p1[mtp] full", launches[p1f][1], launches[p1f][2]))
                    b_names.append("p1[mtp]")
                    continue
                if name == "p2[mtp]":  # (scan | merge | cut in front of the fill's P2)
                    for i in chain:
                        b_seq.append((f"{names[i]} mtp", launches[i][1], launches[i][2]))
                        b_names.append(f"{kind_of(i)}[mtp]")
                b_seq.append(entry)
                b_names.append(name)
            logger.info(
                f"HY4_G50D {label} STAGE B STAND-IN: the fill's P1 as a full layer's ({launches[p1f][2]} B of binaries "
                f"against {dict(zip(long_names, long))['p1[mtp]'][2]}) and {[(kind_of(i), launches[i][2]) for i in chain]} "
                f"in front of its P2: {len(b_seq)} launches (was {len(long)})"
            )
            report(b_seq, b_names, "78 LAYERS, STAGE B STAND-IN")
            for what, seq in (("as it is", long), ("STAGE B STAND-IN", b_seq)):
                scan = {more: sum(1 for g in RL.trace_stalls(seq, DEFAULT_RING + more) if g[0] == 1) for more in range(0, 24576 + 1, 64)}
                zero = [m for m in sorted(scan) if scan[m] == 0]
                logger.info(
                    f"HY4_G50D {label} 78 LAYERS {what}: stalls on the program directly before at the default ring "
                    f"({DEFAULT_RING} B): {scan[0]}; the smallest extra with none: {zero[0] if zero else None}; extras "
                    f"with none in 0 .. 24576: {len(zero)} of {len(scan)}; at 8192 / 16256 / 16384: "
                    f"{scan[8192]} / {scan[16256]} / {scan[16384]}"
                )
