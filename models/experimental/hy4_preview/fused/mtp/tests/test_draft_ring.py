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
                dfly2   DecodeModel(tables=True, dfly=True, feed=False) with the DFly2 draft section (fused/dfly2
                        section.py Drafter: 5 draft layers and Z in front of IN) and the drafter's state (the snapshot
                        copies behind the paired layers' cuts, the keep's three programs behind the HEAD); needs
                        HY4_DFLY_SHARD and HY4_DFLY2_WEIGHTS. The 78-layer pass made from it has the copies behind
                        the paired layers 61, 65, 69, 73, 77 only. On the draft ring (state.worker_l1()); the
                        replay also reports the default ring (DEFAULT_RING), the serving form's.
                dfly2s  the DFly2 pass as WP6 / WP7 build it: DecodeModel(tables=True, dfly=True, walk=True,
                        shard_tables) with the draft section, the drafter's state, D-in (its four programs and the
                        verify's IN in the feed form) and the correction (fused/dfly2 correction.py: A, B and
                        HY4_DF7_STEPS steps, default 6, each with its step head); needs the conversion's halves and
                        tables. The 78-layer pass made from it: D-in, the five draft layers, Z, the correction, then
                        the verify as above. On the draft ring; the default ring reported too.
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
    if FORM == "draft":  # the MTP form: only a checkpoint with the MTP layer has it
        from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

        ck = checkpoint_or_none()
        if ck is not None and "mtp" not in ck.forms:
            pytest.skip(f"{ck.name} has no MTP layer")
    extra = DM.ring_worker_l1(FORM in ("draft", "dfly2", "dfly2s"))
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
            (
                state["n"],
                structure(desc, shape),
                parts["rta"] + parts["sems"] + parts["cbs"],
                parts["text"],
                buffers(desc, shape),
            )
        )
        state["n"] += 1
        return out

    kwargs = dict(layers=LAYERS, max_positions=8192, check_every=0, mlp_split=SPLIT, shard_tables=SHARDED)
    if FORM == "draft":
        kwargs.update(tables=True, mtp=True)
    elif FORM == "tables":
        kwargs.update(tables=True)
    elif FORM == "dfly2":
        from models.experimental.hy4_preview.fused.dfly2 import section as SE

        kwargs.update(tables=True, dfly=True, feed=False, trace=False, drafter=SE.Drafter(), dfly_state=True)
    elif FORM == "dfly2s":
        from models.experimental.hy4_preview.fused.dfly2 import section as SE

        monkeypatch.setenv("HY4_DM_PACK", "1")
        kwargs.update(tables=True, dfly=True, walk=True, trace=False, drafter=SE.Drafter(), dfly_state=True)
        kwargs["shard_tables"] = True
    model = DM.DecodeModel.open(**kwargs)
    ds = None
    try:
        st = model.st
        if FORM == "dfly2":
            from models.experimental.hy4_preview.fused.dfly2 import state as S
            from models.experimental.hy4_preview.fused.dfly2.tests.test_state_board import fusion_half

            stream, _ = fusion_half(model.mesh)
            ds = S.DraftState(model, stream, layers=model.drafter.paired)
            assert ds.attach() == list(model.drafter.paired)
            model.drafter.arm(torch.zeros(ROWS, 6144), [0] * ROWS, [0] * ROWS)
        if FORM == "dfly2s":
            from models.experimental.hy4_preview.fused.dfly2 import correction as CO
            from models.experimental.hy4_preview.fused.dfly2 import state as S
            from models.experimental.hy4_preview.fused.dfly2.tests.test_state_board import fusion_half

            stream, _ = fusion_half(model.mesh)
            ds = S.DraftState(model, stream, layers=model.drafter.paired)
            assert ds.attach() == list(model.drafter.paired)
            model.drafter.attach_in(ds)
            model.drafter.attach_correction(CO.Correction(model), steps=int(os.environ.get("HY4_DF7_STEPS", "6")))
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
        if ds is not None and FORM == "dfly2":  # (dfly2s: the keep is in _launch behind the HEAD)
            ds.keep.launch()
        state["on"] = False
        # the pass's launches by name, in the order _launch queues them
        ins = 2 if getattr(model.ein, "sharded", False) else 1
        names = [f"IN{'ab'[i] if ins == 2 else ''}" for i in range(ins)] + [n for n, _, _ in model.programs] + ["HEAD"]
        if FORM == "dfly2":
            names = [n for n, _, _ in model.drafter.programs()] + names + [n for n, _, _ in ds.programs()]
        if FORM == "dfly2s":
            dr = model.drafter
            front = [n for n, _, _ in dr.d_in.programs()] + [n for n, _, _ in dr.programs()]
            front += [n for n, _, _ in dr.correction.programs(dr.steps)]
            names = front + names + [n for n, _, _ in ds.programs()]
        if FORM == "draft":
            tins = 2 if getattr(model.draft_block.tin, "sharded", False) else 1
            tail = lambda tag: (
                [f"tin{'ab'[i] if tins == 2 else ''}{tag}" for i in range(tins)]
                + [
                    f"post{tag}",
                    f"hidden{tag}",
                    f"gather{tag}",
                    f"p1[mtp]{tag}",
                    f"p2[mtp]{tag}",
                    f"mlp[mtp]{tag}",
                    f"head{tag}",
                ]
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
        for r in sorted(
            {ring, DEFAULT_RING}
            | {DEFAULT_RING + k * 2048 for k in (2, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128)}
        ):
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
        section = list(range(ins[0]))  # (the DFly2 draft section in front of IN; none in the other forms)
        pre = post = []
        if section:  # (the 78-layer model has five draft layers: layers 1 .. 4 as this depth's draft layer 1)
            d0 = [i for i in section if names[i].endswith("[d0]")]
            d1 = [i for i in section if names[i].endswith("[d1]")]
            z = names.index("z")
            # (dfly2s: D-in in front of the layers, the correction behind Z; both as they are)
            pre = [i for i in section if i < min(d0)]
            post = [i for i in section if i > z]
            assert d0 and d1 and z in section and all(names[i].startswith("d_in_") for i in pre), [
                names[i] for i in section
            ]
            section = pre + d0 + d1 * 4 + [z] + post
        of_layer = lambda k: [i for i, n in enumerate(names) if n.endswith(f"[{k}]")]
        full78 = [n for n in range(78) if DM.PP.is_full(n)]
        kinds = {"first": of_layer(0), "full": of_layer(1), "shared": of_layer(2)}
        assert DM.PP.is_full(1) and not DM.PP.is_full(2) and all(kinds.values())
        # (a full layer's snapshot copy, dfly2: only behind the 78-layer model's paired layers)
        kinds["full_plain"] = [i for i in kinds["full"] if not names[i].startswith("snap[")]
        if FORM == "dfly2":
            from models.experimental.hy4_preview.fused.dfly2.state import PAIRED

            assert len(kinds["full_plain"]) < len(kinds["full"]), "layer 1 is a paired layer at this depth"
        else:
            PAIRED = ()
        head = names.index("HEAD")
        order = section + list(ins) + kinds["first"]
        long_names = [names[i] for i in order]
        if section:  # (the repeated draft layer's programs named d1 .. d4)
            k = len(pre) + len([i for i in section if names[i].endswith("[d0]")])
            per = len([i for i in range(ins[0]) if names[i].endswith("[d1]")])
            for j in range(k, len(section) - 1 - len(post)):
                long_names[j] = names[section[j]].split("[")[0] + f"[d{1 + (j - k) // per}]"
        for n in range(1, 78):
            idx = kinds[("full" if n in PAIRED else "full_plain") if n in full78 else "shared"]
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
        # HY4_RING_WHATIF="sel:16000:40000:16" (a what-if on the DEFAULT ring): the same replay with the binaries of
        # the program whose name starts so at every size from lo to hi: runs of sizes with the same stalls
        if os.environ.get("HY4_RING_WHATIF"):
            who, lo, hi, step = os.environ["HY4_RING_WHATIF"].split(":")
            sid = next(long[i][0] for i, n in enumerate(long_names) if n.startswith(who + "["))
            runs, last = [], None
            for b in range(int(lo), int(hi) + 1, int(step)):
                got = RL.trace_stalls([(s, nb, b if s == sid else bb) for s, nb, bb in long], DEFAULT_RING)
                by = {}
                for i, g in enumerate(got):
                    if g[0] == 1:
                        key = re.sub(r"\[\d+\]", "", long_names[i])
                        by[key] = by.get(key, 0) + 1
                if last is not None and last[2] == by:
                    last[1] = b
                else:
                    last = [b, b, by]
                    runs.append(last)
            logger.info(
                f"HY4_G50D {label} 78 LAYERS WHAT-IF, the DEFAULT ring, the binaries of {who} (from, to, stalls on the "
                f"program directly before): {[(a, b, sum(by.values()), by) for a, b, by in runs]}"
            )
