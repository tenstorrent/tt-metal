# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""(diagnosis, img_b1) DFLASH_B1_OPPROF=N: on the N-th traced batch-1 drafter round of the server, one EAGER round (draft,
verify, context passes) with the device profiler on (TT_METAL_DEVICE_PROFILER=1, TT_METAL_PROFILER_MID_RUN_DUMP=1): every
outermost ttnn op is followed by a device sync and a profiler read, so its programs' device kernel time (lowest chip) is
attributed to it. Then the traced round is timed (synced replays). The round's device-written next inputs advance more than
once: the server's later output is NOT valid; diagnosis runs only. Logs DFLASH_B1P lines; DFLASH_B1_OPPROF_OUT=path: JSON."""
import json
import os
import sys
import time

from loguru import logger

import ttnn


def _chip_ns(mesh):
    ttnn.ReadDeviceProfiler(mesh)
    try:
        data = ttnn._ttnn.profiler.get_latest_programs_perf_data()
    except Exception:
        return 0, 0
    if not data:
        return 0, 0
    chip = sorted(data)[0]
    tot = n = 0
    for d in data[chip]:
        res = {k: v.duration for k, v in d.program_analyses_results.items()}
        kd = res.get("DEVICE KERNEL DURATION [ns]") or res.get("DEVICE FW DURATION [ns]") or 0
        tot += int(kd)
        n += 1
    return tot, n


def run(r, tag, replay=True):
    """r: the DFlashRunner (batch-1), traces captured, inputs on device."""
    from ttnn.decorators import FastOperation

    mesh = r.model.mesh_device
    ttnn.synchronize_device(mesh)
    _chip_ns(mesh)
    orig_call = FastOperation.__call__
    ops, depth, stage = [], [0], ["?"]

    def call(self, *a, **k):
        if depth[0]:
            return orig_call(self, *a, **k)
        f = sys._getframe(1)
        site = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}"
        f2 = f.f_back
        site2 = f"{os.path.basename(f2.f_code.co_filename)}:{f2.f_lineno}" if f2 is not None else ""
        name = getattr(self, "python_fully_qualified_name", "?").replace("ttnn.", "")
        depth[0] += 1
        try:
            return orig_call(self, *a, **k)
        finally:
            try:
                ttnn.synchronize_device(mesh)
                ns, n = _chip_ns(mesh)
            finally:
                depth[0] -= 1
            uq = -1
            if stage[0] == "verify" and site.startswith("moe_fused.py") and name == "generic_op":
                try:  # (the router's union: [U, ids...]; read after the synced program)
                    uq = int(ttnn.to_torch(ttnn.get_device_tensors(r.verify.union)[0]).reshape(-1)[0])
                except Exception as e:
                    uq = -2
            ops.append([stage[0], name, site, site2, ns, n, uq])
            if len(ops) % 50 == 0:
                logger.info(f"DFLASH_B1P {tag}: {len(ops)} ops profiled")

    FastOperation.__call__ = call
    try:
        for st, fn in (("draft", r.fused.forward), ("verify", r.verify.forward), ("context", r.fused.context)):
            stage[0] = st
            fn()
            ttnn.synchronize_device(mesh)
    finally:
        FastOperation.__call__ = orig_call
    ts = []
    for _ in range(20 if replay else 0):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, r.round_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ts.append((time.perf_counter() - t0) * 1e3)
    _chip_ns(mesh)
    ts.sort()
    traced = ts[len(ts) // 2] if ts else 0.0
    stages, sites = {}, {}
    for st, name, site, site2, ns, n, uq in ops:
        z = stages.setdefault(st, [0, 0, 0])
        z[0] += ns
        z[1] += n
        z[2] += 1
        z = sites.setdefault((st, name, site, site2), [0, 0, 0])
        z[0] += ns
        z[1] += n
        z[2] += 1
    tot = sum(z[0] for z in stages.values())
    progs = sum(z[1] for z in stages.values())
    logger.info(
        f"DFLASH_B1P {tag}: device kernel sum {tot / 1e6:.3f} ms over {progs} programs ({len(ops)} op calls); "
        f"traced round (synced replay, median of 20) {traced:.3f} ms -> between programs + sync "
        f"{traced - tot / 1e6:.3f} ms"
    )
    for st, (ns, n, c) in sorted(stages.items(), key=lambda kv: -kv[1][0]):
        logger.info(f"DFLASH_B1P {tag} stage {st}: {ns / 1e6:.3f} ms, {n} programs, {c} op calls")
    for (st, name, site, site2), (ns, n, c) in sorted(sites.items(), key=lambda kv: -kv[1][0])[:50]:
        logger.info(f"DFLASH_B1P {tag}   {ns / 1e3:9.1f} us {n:4d} progs {c:4d}x {st} {name} @ {site} <- {site2}")
    moe = [(o[6], o[4]) for o in ops if o[6] != -1]
    logger.info(f"DFLASH_B1P {tag} moe per layer (union U, us): {[(u_, round(ns_ / 1e3, 1)) for u_, ns_ in moe]}")
    out = os.environ.get("DFLASH_B1_OPPROF_OUT")
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(dict(tag=tag, traced_ms=traced, ops=ops)) + "\n")


def run_look(r, tag, toks, pos):
    """(img_b1k, DFLASH_B1_OPPROF_LOOK=1, diagnosis) at a profiled batch-1 round: the 8-row lookup round (verify +
    drafter context, tokens toks[:8]) and the 16-row one (DFLASH_B1_K15: verify16 + pad zero + both context halves,
    tokens toks[:16]) at positions pos .., each op device-profiled as run() does (stages look8 / look16), then each
    lookup trace timed (synced replays, median of 20). Writes K / V rows past the accepted length and the 8-row verify's
    device-written next inputs: the caller restores the round's inputs after it."""
    import torch
    from ttnn.decorators import FastOperation

    from .draft import ROWS

    mesh = r.model.mesh_device
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def host(vals, dtype, shape=None):
        t = torch.tensor(vals, dtype=torch.int32)
        return ttnn.from_torch(
            t.reshape(shape) if shape else t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
        )

    def inputs8():
        ttnn.copy_host_to_device_tensor(host(toks[:8], ttnn.uint32, (1, 8)), r.verify.tokens)
        r.verify.set_positions(pos)

    def inputs16():
        v = r.verify16
        ttnn.copy_host_to_device_tensor(host(toks[:16], ttnn.uint32, (1, 16)), v.tokens)
        v.set_positions(pos)
        for h in (0, 1):
            p = [pos + 8 * h + i for i in range(8)]
            ttnn.copy_host_to_device_tensor(host(p + [-1] * (ROWS - 8), ttnn.int32), r.cpos16[h])
            ttnn.copy_host_to_device_tensor(host(p + [0] * (ROWS - 8), ttnn.uint32, (1, ROWS)), r.crot16[h])

    ttnn.synchronize_device(mesh)
    _chip_ns(mesh)
    orig_call = FastOperation.__call__
    ops, depth, stage = [], [0], ["?"]
    union_of = {"look8": r.verify.union}
    if r.verify16 is not None:
        union_of["look16"] = r.verify16.union
    if getattr(r, "verify4", None) is not None:
        union_of["look4"] = r.verify4.union

    def inputs4():
        ttnn.copy_host_to_device_tensor(host(toks[:8], ttnn.uint32, (1, 8)), r.verify.tokens)  # (verify4 aliases it)
        r.verify.set_positions(pos)  # (verify4 aliases the 8-row verify's positions)

    def call(self, *a, **k):
        if depth[0]:
            return orig_call(self, *a, **k)
        f = sys._getframe(1)
        site = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}"
        f2 = f.f_back
        site2 = f"{os.path.basename(f2.f_code.co_filename)}:{f2.f_lineno}" if f2 is not None else ""
        name = getattr(self, "python_fully_qualified_name", "?").replace("ttnn.", "")
        depth[0] += 1
        try:
            return orig_call(self, *a, **k)
        finally:
            try:
                ttnn.synchronize_device(mesh)
                ns, n = _chip_ns(mesh)
            finally:
                depth[0] -= 1
            uq = -1
            if site.startswith("moe_fused.py") and name == "generic_op" and stage[0] in union_of:
                try:
                    uq = int(ttnn.to_torch(ttnn.get_device_tensors(union_of[stage[0]])[0]).reshape(-1)[0])
                except Exception:
                    uq = -2
            ops.append([stage[0], name, site, site2, ns, n, uq])

    def look16():
        r.verify16.forward()
        r._zero_partial(device=True)
        r._context_half(0)
        r._context_half(1)

    FastOperation.__call__ = call
    try:
        inputs8()
        stage[0] = "look8"
        r.verify.forward()
        r.fused.context()
        ttnn.synchronize_device(mesh)
        if r.verify16 is not None:
            inputs16()
            stage[0] = "look16"
            look16()
            ttnn.synchronize_device(mesh)
        if getattr(r, "verify4", None) is not None:
            inputs4()
            stage[0] = "look4"
            r.look4_pass()
            ttnn.synchronize_device(mesh)
    finally:
        FastOperation.__call__ = orig_call
    traced = {}
    for name, tr, setup in (
        ("look8", r.lookup_trace, inputs8),
        ("look16", r.lookup16_trace, inputs16),
        ("look4", getattr(r, "look4_trace", None), inputs4),
    ):
        if tr is None:
            continue
        ts = []
        for _ in range(20):
            setup()
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, tr, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        traced[name] = ts[len(ts) // 2]
    _chip_ns(mesh)
    stages, sites = {}, {}
    for st, name, site, site2, ns, n, uq in ops:
        z = stages.setdefault(st, [0, 0, 0])
        z[0] += ns
        z[1] += n
        z[2] += 1
        z = sites.setdefault((st, name, site, site2), [0, 0, 0])
        z[0] += ns
        z[1] += n
        z[2] += 1
    for st, (ns, n, c) in sorted(stages.items()):
        logger.info(
            f"DFLASH_B1L {tag} stage {st}: device kernel sum {ns / 1e6:.3f} ms, {n} programs, {c} op calls; "
            f"traced (synced replay, median of 20) {traced.get(st, 0.0):.3f} ms"
        )
    for (st, name, site, site2), (ns, n, c) in sorted(sites.items(), key=lambda kv: (kv[0][0], -kv[1][0])):
        if ns >= 5000:
            logger.info(f"DFLASH_B1L {tag}   {ns / 1e3:9.1f} us {n:4d} progs {c:4d}x {st} {name} @ {site} <- {site2}")
    for st in ("look8", "look16", "look4"):
        moe = [(o[6], o[4]) for o in ops if o[0] == st and o[6] != -1]
        logger.info(
            f"DFLASH_B1L {tag} {st} moe per layer (union U, us): {[(u_, round(ns_ / 1e3, 1)) for u_, ns_ in moe]}"
        )
    out = os.environ.get("DFLASH_B1_OPPROF_OUT")
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(dict(tag=tag, kind="look", traced_ms=traced, ops=ops)) + "\n")
