"""Exact fp32 indexer selection for the dense MQA prefill (NEMOCHONK_MQA_SEL32; default on with NEMOCHONK_MQA_FP8IDX,
which it needs; =0 off).

indexer_score_dsa sums the 4 heads in bf16 and returns bf16 scores, so the dense path's top-2048 is decided on
bf16-rounded scores (a known defect, README "bf16 selection"). Here:
  * scores in fp32: per head one ttnn.matmul of the fp8-valued qI [R,128] and kI [L,128] (bf16 holding e4m3 values:
    the products are exact; HiFi4, fp32 accumulation), relu, times the fp32 head weight, summed; -inf past each row's
    position (the causal mask of indexer_score_dsa);
  * tau_b = the 2048th largest of bf16(sc32) (topk_large_indices, the dense path's op; monotone rounding maps the fp32
    2048th largest onto it);
  * kernels/sel32.cpp: the fp32 2048th largest tau32 per row from the scores within one bf16 step of tau_b (radix
    select on the 32-bit order keys; exact, with a rescan when the candidates overflow CAP);
  * keep = finite & (sc32 >= tau32): ties at tau32 are kept (the bf16 path's rule; the golden's torch.topk keeps
    exactly 2048), counted in STATS.
NEMOCHONK_SEL32_FAST=1 (opt-in until its device check; sel32_prof1): the same results with fewer passes over the
fp32 [R, L] scores: relu fused into the head-weight multiply, the kernel reads tau_b itself (sc_b at the top-k's last
index; ttnn.gather took 5.5 ms per pass) and scans with plain unrolled loads, keep = sc32 >= max(tau32, -1e30)
(equals finite & (sc32 >= tau32): a finite tau32 implies finite; a -inf tau32, a row with < 2048 causal keys, keeps
exactly the finite keys). sel32_prof1 measured bit-equality of the stock-op parts; FAST=0 is the reference.
STATS (tests): a dict -> per call counters read from the device (synchronizes): rows, tie rows (keep > 2048), tie
extra keys, candidate overflows (rescans), max candidates, errors (need outside the candidates; must stay 0).
"""
from __future__ import annotations

import os

import torch

import ttnn

from ...fused.program import FusedProgram, Role, Variant

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TOPK = 2048
CAP = 4096  # candidate keys per row kept in L1 (more: two rescans of the row)
HALF = 13312 + 4 * CAP  # scratch per RISC (kernels/sel32.cpp)
STATS = None


def fast() -> bool:
    # default on since rc_cand (12-20 12:03Z, served); bit-equal to FAST=0 (sel32_fast1, sel32_pieces1); =0 off
    return os.environ.get("NEMOCHONK_SEL32_FAST", "1") != "0"


def enabled() -> bool:
    from .. import prefill as P  # one switch (default on with the fp8 indexer, sel32_t5)

    return P._sel32()


def _cfg():
    """HiFi4, fp32 DEST; packer_l1_acc: partial sums over K blocks accumulate in L1 at fp32 instead of being reloaded
    through srcA (tf32: sel32_dbg, packer_l1_acc off, matmul off the fp32 product sums by ~3e-4 relative)."""
    return ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)


_CONST = {}


def _colidx(mesh, L):
    """Replicated fp32 [1, 1, 1, L]: key positions 0 .. L-1."""
    key = ("col", id(mesh), L)
    if key not in _CONST:
        _CONST[key] = ttnn.from_torch(torch.arange(L, dtype=torch.float32).reshape(1, 1, 1, L), dtype=ttnn.float32,
                                      layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return _CONST[key]


def _rowoff(mesh, R, stride=None):
    """Per-chip fp32 [1, 1, R, 1]: chip c row i -> c stride + i (stride R: its offset in the nd R-row sub-chunk; a
    row piece of a sub-chunk passes the sub-chunk's R)."""
    nd = mesh.shape[1]
    stride = R if stride is None else stride
    key = ("row", id(mesh), R, stride)
    if key not in _CONST:
        t = (torch.arange(nd, dtype=torch.float32).reshape(nd, 1, 1, 1) * stride
             + torch.arange(R, dtype=torch.float32).reshape(1, 1, R, 1))
        _CONST[key] = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    return _CONST[key]


def scores32(qI, kI, wI32, first_pos: int, row_stride=None):
    """qI [1,4,R,128] bf16 (e4m3 values), kI [1,1,L,128] bf16 (e4m3 values), wI32 [1,1,R,>=4] fp32 (scaled head
    weights) -> fp32 [1,1,R,L] scores, -inf on keys past the row (chip c row i is position first_pos + c R + i)."""
    mesh = qI.device()
    R, L = int(qI.shape[2]), int(kI.shape[2])
    acc = None
    for h in range(4):
        qh = ttnn.slice(qI, [0, h, 0, 0], [1, h + 1, R, 128])
        s = ttnn.matmul(qh, kI, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=_cfg())  # [1,1,R,L]
        wh = ttnn.slice(wI32, [0, 0, 0, h], [1, 1, R, h + 1])
        if fast():
            s2 = ttnn.multiply(s, wh, input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
            ttnn.deallocate(s)
            s = s2
        else:
            s = ttnn.multiply(ttnn.relu(s), wh)
        if acc is None:
            acc = s
        else:
            acc2 = ttnn.add(acc, s)
            ttnn.deallocate(acc)
            ttnn.deallocate(s)
            acc = acc2
    thr = ttnn.add(_rowoff(mesh, R, row_stride), float(first_pos))  # row positions [1,1,R,1]
    future = ttnn.gt(_colidx(mesh, L), thr)  # [1,1,R,L]
    sc = ttnn.where(future, float("-inf"), acc)
    ttnn.deallocate(acc)
    ttnn.deallocate(future)
    return sc


def _cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def tau32(sc32, tau_b, out=None, sc_b=None):
    """sc32 fp32 [1,1,R,L] TILE, tau_b bf16 [1,1,R,1] TILE -> out uint32 [1,1,R,32] TILE (sel32.cpp: col 0 tau32 bits;
    cols 1..5: keep count, candidates, flags, above, need; 6..8 debug)."""
    mesh = sc32.device()
    R, L = int(sc32.shape[2]), int(sc32.shape[3])
    fst = sc_b is not None  # FAST: tau_b is the uint32 [R, 1] TILE top-k index, sc_b the bf16 scores
    assert R % 32 == 0 and L % 32 == 0 and sc32.dtype == ttnn.float32
    assert (tau_b.dtype == ttnn.uint32) if fst else (tau_b.dtype == ttnn.bfloat16)
    cores = _cores(mesh)
    per = -(-R // len(cores))
    rows = {(c.x, c.y): [min(R, i * per), max(0, min(R, (i + 1) * per) - min(R, i * per))]
            for i, c in enumerate(cores)}
    if out is None:  # (tests pass a pre-filled one)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
    P = FusedProgram(mesh, "sel32")
    cb = dict(cb_bs=P.cb("bs", cores, ttnn.uint32, 1, page=2 * HALF))
    named = dict(CAP=CAP, FAST=int(fst), **cb)
    common = [sc32.buffer_address(), tau_b.buffer_address(), out.buffer_address(), L,
              sc_b.buffer_address() if fst else 0]
    pc = lambda chip, c: rows[(c.x, c.y)]  # noqa: E731
    P.add_role(Role(name="sel32", source=f"{KDIR}/sel32.cpp", named=named, variants=[Variant(cores)],
                    common={"brisc": common, "ncrisc": common}, per_core={"brisc": pc, "ncrisc": pc}))
    P.run(extra_tensors=[sc32, tau_b, out] + ([sc_b] if fst else []))
    return out


def _stats(out, R):
    b = torch.cat([ttnn.to_torch(t).reshape(R, 32) for t in ttnn.get_device_tensors(out)], 0).to(torch.int64) & 0xFFFFFFFF
    keepc, nc, fl = b[:, 1], b[:, 2], b[:, 3]
    full = (fl & 1) == 0
    d = dict(rows=int(full.sum()), tie_rows=int((full & (keepc > TOPK)).sum()),
             tie_extra=int((keepc[full] - TOPK).clamp(min=0).sum()), overflow=int(((fl & 2) != 0).sum()),
             errors=int(((fl & 4) != 0).sum()), max_cand=int(nc.max()))
    for k, v in d.items():
        STATS[k] = (max if k == "max_cand" else (lambda x, y: x + y))(STATS.get(k, 0), v)
    if d["errors"]:
        print(f"SEL32 ERROR: {d['errors']} rows with need outside the candidates (tau32 = tau_b used)", flush=True)


def select(sc32, finite=None):
    """sc32 fp32 [1,1,R,L] (L > 2048) -> keep (bool-like [1,1,R,L]): the exact fp32 top-2048 (ties kept)."""
    R, L = int(sc32.shape[2]), int(sc32.shape[3])
    assert L > TOPK
    sc_b = ttnn.typecast(sc32, ttnn.bfloat16)
    idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc_b, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
    last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
    last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
    last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)  # sentinel -> a future key (-inf)
    fst = fast()
    tau_b = last if fst else ttnn.gather(sc_b, -1, last)
    # the kernel writes raw 32-bit words: into an fp32 tensor, so col 0 is tau32 with no conversion. ttnn.bitcast of
    # the uint32 output truncated tau32 to tf32 (sel32_t32: 48 / 128 rows bit-equal, 0xbeffbc3a -> 0xbeffa000), and
    # the keep mask then differed from the selected count (sel32_t4 / sel32_keep1).
    out = tau32(sc32, tau_b, out=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 32]), ttnn.float32,
                                                                 ttnn.TILE_LAYOUT, sc32.device(),
                                                                 ttnn.DRAM_MEMORY_CONFIG), sc_b=sc_b if fst else None)
    if STATS is not None:  # counters are small integers (fp32 denormals would read back as 0): a uint32 rerun
        ou = tau32(sc32, tau_b, sc_b=sc_b if fst else None)
        _stats(ou, R)
        ttnn.deallocate(ou)
    t32 = ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, 1])  # fp32 data movement: bit-exact (sel32_t32 J)
    if fst:
        t32c = ttnn.maximum(t32, -1e30)
        keep = ttnn.ge(sc32, t32c)
        ttnn.deallocate(t32c)
        if finite is not None:
            ttnn.deallocate(finite)
    else:
        finite = finite if finite is not None else ttnn.gt(sc32, -1e30)
        keep = ttnn.logical_and(finite, ttnn.ge(sc32, t32))
    for t in (sc_b, idx, out, t32) + (() if fst else (tau_b,)):
        ttnn.deallocate(t)
    return keep
