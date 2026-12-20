# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Router and shared expert of a decode MoE layer as ONE program (DSV41_ROUTER_SHARED=1, call time; default off).

Both read the same h and nothing of each other, but as two programs they run back to back: the router (60 cores, 3.9 MB of gate weight,
about 35 % of the DRAM ceiling) and SkinnyShared (the 8 DRAM-bank cores, 4.7 MB). Merged, the router's cores and the bank cores stream at the
same time. Every kernel and its arithmetic are unchanged, only the router's cores move off the bank-core columns (x = 0, 6, 7 on both
harvesting classes of the galaxy), so the outputs are bit-identical to the two programs.
"""

import os
import re

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

# router core (n, s) of the 12 x S grid: column COLS[n % 6], row 2 s + n // 6 (S <= 5 fits the 10 rows)
COLS = (1, 2, 3, 4, 5, 8)
SEQ_SEM = 3  # DSV41_ROUTER_SHARED_SEQ: semaphore of the bank cores (SkinnyShared uses 0..2) counting the router cores whose reads landed


# DSV41_ROUTER_LAYOUT (call time; default "" = the 6 x 10 rectangle above). dense2 j1 [M]: there the router's weight reads land by the row of
# the rectangle (logical row 9 at 7.5 us ... row 1 at 20 us), 3.9 MB at ~200 GB/s. The other layouts spread the same 60 cores over the 9
# columns of the 12 x 10 grid that hold no bank core, 7 rows: "wide" rows 0..6, "wide_lo" rows 3..9. Core (n, s) keeps its K slice, column
# tile and role, so the outputs are bit-identical.
COLS9 = (1, 2, 3, 4, 5, 8, 9, 10, 11)


def router_cores(S, lay=None):
    lay = os.environ.get("DSV41_ROUTER_LAYOUT", "") if lay is None else lay
    if lay in ("wide", "wide_lo"):
        assert 12 * S <= 63, S
        y0 = 3 if lay == "wide_lo" else 0
        return [ttnn.CoreCoord(COLS9[(n * S + s) % 9], y0 + (n * S + s) // 9) for n in range(12) for s in range(S)]
    assert lay == "", f"DSV41_ROUTER_LAYOUT={lay!r}"
    return [ttnn.CoreCoord(COLS[n % 6], 2 * s + n // 6) for n in range(12) for s in range(S)]


def run(gate, sk, h, T, shared=True, dspo=None):
    """-> (shared-expert partial [1,1,32,5120], (router weights, router ids)), or None when the gate's one-program router does not
    apply at T (the caller then runs the two ops). ``dspo`` = (MoE decode block, dispatch token rows): DSV41_FZTAIL_DSPO, the MoE dispatch
    joins this program (see _dspo); the block then skips its dispatch op."""
    if not hasattr(gate, "fused2_program"):
        return None
    rc = router_cores(gate.fused2_s())
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    # DSV41_KF_TAIL_RPF: the attention-side call_post left the router weights in L1 (tt/kft_fpf.py)
    rpf = kft_fpf.take(sk.md, "router", gate._mm_consts(gate.fused2_s())[0]) if kft_fpf.rpf_enabled() else None
    _kw = {"rpf": rpf} if rpf is not None else {}  # (switch off: the stock call)
    got = gate.fused2_program(h, rc, **_kw)
    if got is None:
        if rpf is not None:
            ttnn.deallocate(rpf)
        return None
    rprog, rio, routs = got
    taken = {(c.x, c.y) for c in rc}
    md = sk.md
    MT = 1 if T <= 8 else 2
    if not shared:
        # DSV41_OVL_SHMOE (tt/ovl_shmoe.py): the shared expert runs inside moe_compute's program; this program is the router alone
        BP.generic_op(md, *CD.host(md, list(rio), lambda cores: rprog))
        if rpf is not None:
            ttnn.deallocate(rpf)
        return None, routs
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )

    # DSV41_ROUTER_SHARED_SEQ=1 (call time): SkinnyShared's bank readers wait until all router cores' weight reads have landed, so the
    # router streams alone and its serial tail (partial reduce, score, top-k) runs under the SkinnyShared stream
    seq = os.environ.get("DSV41_ROUTER_SHARED_SEQ", "0") == "1"
    # DSV41_KF_TAIL_RS_PAR_T=<T0> (call time): from T0 rows up the two streams run together (SEQ off): one chip, h in L1, T12 / T16 34.7 vs
    # 38.9 us [M kf_tail m46a]; at T <= 8 SEQ stays faster. Timing only, bit-identical
    _pt = int(os.environ.get("DSV41_KF_TAIL_RS_PAR_T", "0") or 0)
    if _pt and T >= _pt:
        seq = False
    # DSV41_KF_TAIL_RS_WAIT=<n> (call time, with SEQ): the bank readers start once n of the router cores' reads have landed instead of all of
    # them, so the shared-expert stream overlaps the router's last weight blocks. Timing only: the same reads and arithmetic, bit-identical.
    nwait = int(os.environ.get("DSV41_KF_TAIL_RS_WAIT", "0") or 0)
    nwait = len(rc) if nwait <= 0 else min(nwait, len(rc))

    def build(cores, done=None):
        assert not taken & {(c.x, c.y) for c in cores}, "router cores overlap the bank cores"
        if seq or done is not None:
            phys = [md.worker_core_from_logical_core(ttnn.CoreCoord(c.x, c.y)) for c in cores]
            rp = gate.fused2_program(
                h,
                rc,
                signal=(phys, SEQ_SEM) if seq else None,
                outs=routs,
                **_kw,
                **({"done": done} if done is not None else {}),
            )[0]
            sprog = sk._program(cores, h, MT, out, wait=(SEQ_SEM, nwait) if seq else None)
        else:
            rp, sprog = rprog, sk._program(cores, h, MT, out)
        prog = ttnn.merge_program_descriptors([rp, sprog])
        prog.custom_program_hash = _hash(0x5BA, int(seq), rp.custom_program_hash, sprog.custom_program_hash)
        return prog

    if dspo is not None and _dspo(md, gate, rc, routs, build, rio + [sk.w01, sk.w2, out], dspo, T):
        if rpf is not None:
            ttnn.deallocate(rpf)
        return out, routs
    BP.generic_op(md, *CD.host(md, rio + [sk.w01, sk.w2, out], build))  # + a deferred mHC comb Sinkhorn
    if rpf is not None:
        ttnn.deallocate(rpf)  # (enqueued: the router reads it before any later program can reuse the space)
    return out, routs


def dspo_enabled():
    """DSV41_FZTAIL_DSPO=1 (call time, default off): the MoE dispatch (all_to_all_dispatch_metadata) runs inside the router + shared-expert
    program; its fabric connections open and its token rows go out while the shared-expert stream still runs"""
    return os.environ.get("DSV41_FZTAIL_DSPO", "0") == "1"


DSPO_CANDIDATES = [
    (x, y) for y in (9, 8, 7) for x in (1, 2, 3, 4, 5, 8, 9, 10, 11)
]  # dispatch worker cores: rows below the router


_DSPO_SKIPS = set()


def _dspo_skip(why):
    if why not in _DSPO_SKIPS:  # once per reason: the stock dispatch op runs
        _DSPO_SKIPS.add(why)
        print(f"DSV41_FZTAIL_DSPO not applied: {why}", flush=True)


def _dspo(md, gate, rc, routs, build, io, dspo, T):
    """DSV41_FZTAIL_DSPO: one program per chip = router + shared expert (+ deferred comb Sinkhorn) + the chip's MoE dispatch. The dispatch's
    reader waits on semaphore DSPO_SEM of its core until the T router row owners have each written their row of the routing outputs (L1)
    and incremented it; everything else of the dispatch (mapping read, fabric connections, the cross-device handshake) starts with the
    program. The dispatch kernels, their arguments and outputs are the op's own (its persistent-mode descriptor): bit-identical outputs.
    Returns False (nothing run) when it does not apply."""
    dec, x_tok = dspo
    w_out, i_out = routs
    # the cores of every chip class's router + shared program: the dispatch workers must avoid all of them
    cls = BP.classes(md) if BP.enabled() else [(tuple((c.x, c.y) for c in BP.front_cores(md)), None)]
    used = set()
    for cores, _ in cls:
        used |= CD._used(build([ttnn.CoreCoord(x, y) for x, y in cores]))
    wc = [c for c in DSPO_CANDIDATES if c not in used][:4]
    if len(wc) < 4:
        _dspo_skip(f"{len(wc)} free dispatch cores")
        return False
    got = dec.dspo_descriptor(
        x_tok, w_out, i_out, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in wc])
    )
    if got is None:
        _dspo_skip("the dispatch inputs or the MoE block do not take it")
        return False
    dmesh, dio = got
    progs = list(dmesh)
    readers = [k for k in progs[0][1].kernels if "reader_all_to_all_dispatch_metadata" in str(k.kernel_source)]
    rcores = sorted(
        {
            (x, y)
            for k in readers
            for r in k.core_ranges.ranges()
            for x in range(r.start.x, r.end.x + 1)
            for y in range(r.start.y, r.end.y + 1)
        }
    )
    taken_ids = {
        sd.id
        for sd in progs[0][1].semaphores
        for r in sd.core_ranges.ranges()
        for x in range(r.start.x, r.end.x + 1)
        for y in range(r.start.y, r.end.y + 1)
        if (x, y) in rcores
    }
    sem = min(i for i in range(16) if i not in taken_ids)
    rphys = [md.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in rcores]
    rset = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in rcores])
    for _, p in progs:
        for k in p.kernels:
            if "reader_all_to_all_dispatch_metadata" in str(k.kernel_source):
                k.defines = list(k.defines) + [("DSPO_SEM", str(sem)), ("DSPO_N", str(T))]
        p.semaphores = list(p.semaphores) + [ttnn.SemaphoreDescriptor(sem, ttnn.CoreType.WORKER, rset, 0)]
    ttnn.freeze_program_hashes(dmesh)  # each dispatch program's structural hash (after the edits above)
    progs = list(dmesh)
    cur = {}

    def build_d(cores):
        rs = build(cores, done=(rphys, sem))
        prog = ttnn.merge_program_descriptors([rs, cur["d"]])
        prog.custom_program_hash = _hash(0x5BD, rs.custom_program_hash, cur["d"].custom_program_hash)
        return prog

    io2, build2 = CD.host(md, io + dio, build_d)
    cls_of = {}
    for cores, chips in cls:
        for rc_ in chips or [(r, c) for r in range(int(md.shape[0])) for c in range(int(md.shape[1]))]:
            cls_of[tuple(rc_)] = cores
    mpd = ttnn.MeshProgramDescriptor()
    for rng, p in progs:
        # (MeshCoordinateRange has no Python accessors; its repr names the coordinates)
        co = tuple(int(v) for v in re.search(r"start=MeshCoordinate\(\[(\d+), (\d+)\]\)", repr(rng)).groups())
        cur["d"] = p
        cores = cls_of[co]
        mpd[rng] = build2([ttnn.CoreCoord(x, y) for x, y in cores])
    ttnn.generic_op(io2, mpd)
    dec.dspo_mark(x_tok, w_out, i_out)
    return True
