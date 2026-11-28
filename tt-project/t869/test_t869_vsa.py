# t869 copy of t840's throwaway timing driver (never pushed; a case that raises is recorded in errors.jsonl and
# the session goes on; a case with two errors is given up): LoFi op timings of the sparse ring SDPA on VSA cube-order
# fixed-k masks (vsa869.py) beside Sol masks in raster order. exa869.sh copies it beside the nightly tests.
# New mask names: solsub<d> (the s5l24 Sol dump thinned to kept share d, forced blocks kept: a modelled "Sol at d"),
#   vsa[<pct>]:<sol|near|rand|diag> (cube order, 9664 rows a device, block_counts for the ragged cubes; <pct> kept
#   share in percent, default 10; sol = top k by the s5l24 dump's kept pairs, near = k nearest cubes, rand = k random).
#   T767_ROWS   rows per device (9184 = 10 s)      T767_CASES  comma list, see `timed`
#   T767_LOGICAL_N  real tokens over the ring (default: every row; sulphur's 10 s bucket: rows 9600, 73419)
#   T767_OUT    results.jsonl folder (appended; cases already there are skipped)   T767_DEADLINE  epoch to stop at
# Cases: gather | dense | dense-hifi | <sparse|kept>[-hifi][@<k_chunk>]:<mask>, mask = rand<d> (band +-1, block 0 per shard, random d),
#   diag (the diagonal only), steps<n> (every n-th Q block keeps one block of every 256-token piece: all steps, no
#   math), clus<d> / uneven<d> / band<d> (make_structured_mask), sol:<npz> or sol:[t<tau>]s<step>l<layer> (a #764 mask dump
#   from T767_MASKS/f243 at 9600 rows, f158 at 6144; t100 = the tau 100 dump).
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa import test_sparse_ring_sdpa_perf as P
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import MESH_CONFIG, call_sdpa
from tests.nightly.blackhole.sdpa.test_sparse_ring_sdpa import (
    BLOCK,
    _block_lengths,
    _density,
    make_mask,
    make_structured_mask,
    vsa_counts,
)

sys.path.insert(0, os.environ.get("T869_LIB") or os.path.dirname(os.path.abspath(__file__)))
import vsa869  # noqa: E402

runtime = P.runtime
ROWS = int(os.environ.get("T767_ROWS", "9184"))
LOGICAL_N = int(os.environ.get("T767_LOGICAL_N", "0")) or None
CASES = [c for c in os.environ.get("T767_CASES", "gather,dense,sparse:rand0.2").split(",") if c]
OUT = os.environ.get("T767_OUT", ".")
DEADLINE = float(os.environ.get("T767_DEADLINE", "0")) or time.time() + 480
K_CHUNK = 256  # the case's K / V piece in tokens (<mode>@<k> sets it)
P.DENSE_CHUNKS.setdefault(ROWS, (320, 384) if ROWS <= 6144 else (256, 512))
VSA_GRID, VSA_PREFIX = (72, 24, 42), (33, 810)  # sulphur's 10 s bucket: 243 frames at 1344x768, 33 text + 810 audio
VSA_ROWS = vsa869.rows_per_device(VSA_GRID, VSA_PREFIX, MESH_CONFIG.sp_size)  # 9664
COUNTS = {}  # the VSA shape's block_counts: host tensor "host", device tensor "dev"


def steps_mask(geo, S, H, every):
    """Every `every`-th Q block keeps the first block of every K / V piece (and its diagonal block)."""
    nb, nb_pad = geo.nb(), geo.nb_pad()
    full = (_block_lengths(geo, S) == BLOCK).reshape(-1)
    k_local = torch.arange(S * nb_pad) % nb_pad
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    mask[:, :, ::every, :] = ((k_local % (K_CHUNK // BLOCK)) == 0).to(torch.int64)
    mask |= make_mask(geo, S, H, density=0.0, band=0, keep_block0=False)
    mask = mask * full.to(torch.int64)
    mask[:, :, nb:] = 0
    return mask


def sol_mask(path, geo, S, H):
    """A #764 dump (bool [S, 14 heads of TP rank 0, nb, S * nb]) laid out as the op's [S, H, nb_pad, S * nb_pad]."""
    m = torch.from_numpy(np.load(path)["mask"].astype(np.int64))
    nb, nb_pad = geo.nb(), geo.nb_pad()
    assert m.shape[0] == S and m.shape[2] == nb and m.shape[3] == S * nb, (m.shape, S, nb)
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    reps = H // m.shape[1]
    mask.view(S, H, nb_pad, S, nb_pad)[:, :, :nb, :, :nb] = m.repeat(1, reps, 1, 1).view(S, H, nb, S, nb)
    return mask


def sol_dump(tag):
    root = os.environ.get("T767_MASKS", "/home/smarton/fasth3/data/t764/masks")
    return np.load(f"{root}/f243/mask_sol_{tag}.npz")["mask"]


def place(m, geo, S, H):
    """A dump-layout mask (bool [S, 14, nb, S * nb]) laid out as the op's [S, H, nb_pad, S * nb_pad]."""
    m = torch.as_tensor(m).to(torch.int64)
    nb, nb_pad = geo.nb(), geo.nb_pad()
    assert m.shape[0] == S and m.shape[2] == nb and m.shape[3] == S * nb, (m.shape, S, nb)
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    mask.view(S, H, nb_pad, S, nb_pad)[:, :, :nb, :, :nb] = m.repeat(1, H // m.shape[1], 1, 1).view(S, H, nb, S, nb)
    return mask


def vsa_mask(name, geo, S, H):
    """vsa[<pct>]:<kind> on the VSA shape; returns (the op's mask, load stats)."""
    head, kind = name.split(":")
    keep = float(head[3:] or 10) / 100
    counts = COUNTS["host"]
    if kind == "diag":
        return make_mask(geo, S, H, density=0.0, band=0, keep_block0=False, counts=counts), {}
    dump = sol_dump("step5_layer24") if kind == "sol" else None
    m = vsa869.build(kind, VSA_GRID, VSA_PREFIX, S, geo.nb(), dump=dump, keep=keep)
    return place(m, geo, S, H), vsa869.load_stats(m, S, geo.nb())


def build_mask(name, geo, S, H):
    if name.startswith("solsub"):
        valid = (_block_lengths(geo, S) > 0).view(S, geo.nb_pad())[:, : geo.nb()].reshape(-1)
        m = vsa869.sol_subset(sol_dump("step5_layer24"), sol_dump("tau100_step5_layer24"), float(name[6:]), valid)
        return place(m, geo, S, H)
    if name.startswith("rand"):
        return make_mask(geo, S, H, density=float(name[4:]), band=1)
    if name == "diag":
        return make_mask(geo, S, H, density=0.0, band=0, keep_block0=False)
    if name.startswith("steps"):
        return steps_mask(geo, S, H, int(name[5:]))
    if name.startswith("sol:"):
        tag = name[4:]
        if not tag.startswith("/"):
            tau = ""
            if tag.startswith("t"):  # t100s5l24: the tau 100 dump (forced blocks only)
                tau, tag = f"tau{tag[1:tag.index('s')]}_", tag[tag.index("s") :]
            step, layer = tag[1:].split("l")
            root = os.environ.get("T767_MASKS", "/home/smarton/fasth3/data/t764/masks")
            tag = f"{root}/f{243 if ROWS > 6144 else 158}/mask_sol_{tau}step{step}_layer{layer}.npz"
        return sol_mask(tag, geo, S, H)
    for prefix, structure in (("clus", "clustered"), ("uneven", "uneven"), ("band", "band")):
        if name.startswith(prefix):
            return make_structured_mask(geo, S, H, structure=structure, density=float(name[len(prefix) :]))
    raise ValueError(name)


def vsa_shape(bench, lofi):
    """Bench.shape for the VSA layout: every row logical, the ragged blocks by block_counts, pooled K / V over each
    block's real rows."""
    key = ("vsa", VSA_ROWS, lofi)
    if bench.key != key:
        bench._free()
        free_counts()
        geo = P.Geometry(VSA_ROWS, VSA_ROWS * MESH_CONFIG.sp_size, P.K_CHUNKS[0], dense_chunks=(256, 512))
        case = P.Case(bench.rt, geo, dtype=ttnn.bfloat8_b, lofi=True) if lofi else P.Case(bench.rt, geo)
        counts = vsa_counts(geo, case.S, grid=VSA_GRID, prefix=VSA_PREFIX)
        assert counts is not None, "the VSA layout does not fit"
        shape = (1, case.H, case.S * VSA_ROWS, P.D)
        g = torch.Generator().manual_seed(VSA_ROWS)
        q, k, v = case.prepare(*(torch.randn(shape, generator=g, dtype=torch.bfloat16) for _ in range(3)))
        bench.tensors = (
            case._upload(q, case.seq_dims, dtype=case.q_dtype),
            *(case._upload(x, case.seq_dims, dtype=case.dtype) for x in (k, v)),
        )
        pooled = (case.quantize(P.pool(x, geo, case.S, counts), bits=case.kv_bits()) for x in (k, v))
        bench.pooled = tuple(case._upload(x, case.dims(None, 1), dtype=case.dtype) for x in pooled)
        COUNTS["host"] = counts
        COUNTS["dev"] = case._upload(
            counts.reshape(1, 1, 1, -1), case.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        bench.key, bench.case = key, case
    return bench.case


def free_counts():
    if "dev" in COUNTS:
        ttnn.deallocate(COUNTS.pop("dev"))
    COUNTS.clear()


def sparse_counts(bench, t_mask, k_chunk, pooled):
    """Bench.sparse with block_counts."""
    rt, case = bench.rt, bench.case
    q, k, v = bench.tensors
    pk, pv = bench.pooled if pooled else (None, None)
    config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=rt.sdpa_compute_grid,
        q_chunk_size=BLOCK,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
        matmul_math_fidelity=case.sparse_config.matmul_math_fidelity,
    )
    t_counts = COUNTS["dev"]
    return lambda: case.call(
        q, k, v, t_mask, pk, pv, program_config=config, compute_kernel_config=bench.ckc, block_counts=t_counts
    )


def piece_stats(mask, case):
    """Per core (flat (head, Q block) units split evenly, one device): share of streamed pieces (and of K blocks) some
    resident Q block keeps, kept blocks per used piece; the same shares per head (all its Q blocks). Device 0, TP 0."""
    geo, nb, nb_pad = case.geo, case.geo.nb(), case.geo.nb_pad()
    cols, rws = case.rt.sdpa_compute_grid
    cores, hp = cols * rws, case.heads_per_device
    m = mask[0, :hp, :nb].reshape(hp * nb, case.S, nb_pad)[:, :, :nb]  # [units, S, nb]
    bpp = K_CHUNK // BLOCK
    pieces = -(-nb // bpp)
    m = torch.nn.functional.pad(m, (0, pieces * bpp - nb)).view(hp * nb, case.S, pieces, bpp)
    per = -(-hp * nb // cores)
    used, blocks, members, block_union = [], [], [], []
    for c in range(0, hp * nb, per):
        kept = m[c : c + per]  # [units on the core, S, pieces, bpp]
        any_piece = kept.sum((0, 3)) > 0
        used.append(float(any_piece.float().mean()))
        block_union.append(float((kept.sum(0) > 0).sum()) / (case.S * nb))
        blocks.append(float(kept.sum()) / max(1, int(any_piece.sum())))
        members.append(float((kept.sum(3) > 0).sum()) / max(1, int(any_piece.sum())))
    return {
        "q_blocks_per_core": per,
        "pieces_used": round(statistics.mean(used), 4),
        "blocks_used": round(statistics.mean(block_union), 4),
        "pieces_used_head": round(float((m.view(hp, nb, case.S, pieces, bpp).sum((1, 4)) > 0).float().mean()), 4),
        "blocks_used_head": round(float((m.view(hp, nb, case.S, pieces, bpp).sum(1) > 0).sum()) / (hp * case.S * nb), 4),
        "kept_blocks_per_used_piece": round(statistics.mean(blocks), 2),
        "members_per_used_piece": round(statistics.mean(members), 2),
    }


PROF = os.environ.get("T767_PROF") == "1"
if PROF:
    P.REPS = 3


EAGER = {}


def traced_ms(mesh, fn):
    """P.traced_ms; outside profile runs the same call is then timed eagerly too (one sync per call, as #777's
    pipeline per-call numbers are), into EAGER."""
    EAGER.clear()
    times = P.traced_ms(mesh, fn)
    if not PROF:
        try:
            eager = []
            for _ in range(P.REPS):
                t0 = time.perf_counter()
                out = fn()
                ttnn.synchronize_device(mesh)
                eager.append((time.perf_counter() - t0) * 1e3)
                P._free(out)
            EAGER.update(eager_op_ms=statistics.median(eager), eager_all_ms=eager)
        except Exception as e:  # the traced result above still counts
            EAGER["eager_err"] = repr(e)[:200]
    return times


def timed(bench, name):
    rt, mesh = bench.rt, bench.rt.mesh_device
    if name == "dense-hifi":
        case = bench.shape(ROWS, LOGICAL_N)
        return traced_ms(mesh, bench.dense()), {}
    if name == "dense":  # main's dense ring op takes one dtype: bf16 Q, K and V with LoFi matmuls
        case = bench.shape(ROWS, LOGICAL_N)
        q, k, v = bench.tensors
        qc, kc = P.DENSE_CHUNKS[ROWS]
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=rt.sdpa_compute_grid,
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi,
        )
        fn = lambda: call_sdpa(
            q,
            k,
            v,
            case.geo.logical_n,
            False,
            False,
            case.buf_k,
            case.buf_v,
            cfg,
            bench.ckc,
            rt.ccl_semaphore_handles,
            rt.num_links,
            rt.sp_axis,
            rt.mesh_device,
            rt.topology,
            rt.worker_sub_device_id,
            rt.ccl_column,
        )
        return traced_ms(mesh, fn), {"chunks": [qc, kc]}
    if name == "gather":
        bench.shape(ROWS, LOGICAL_N, lofi=True)
        return traced_ms(mesh, bench.gather()), {}
    global K_CHUNK
    mode, mask_name = name.split(":", 1)
    mode, _, k = mode.partition("@")
    K_CHUNK = int(k or 256)
    hifi = mode.endswith("-hifi")
    mode = mode[:-5] if hifi else mode
    vsa = mask_name.startswith("vsa")
    if vsa:
        case = vsa_shape(bench, lofi=not hifi)
        mask, load = vsa_mask(mask_name, case.geo, case.S, case.H)
        counts = COUNTS["host"]
    else:
        free_counts()
        case = bench.shape(ROWS, LOGICAL_N, lofi=not hifi)
        mask, load, counts = build_mask(mask_name, case.geo, case.S, case.H), {}, None
        if mask_name.startswith(("sol", "rand")):
            m = mask.view(case.S, case.H, case.geo.nb_pad(), case.S, case.geo.nb_pad())
            load = vsa869.load_stats(m[:, :14, : case.geo.nb(), :, : case.geo.nb()].reshape(case.S, 14, case.geo.nb(), -1), case.S, case.geo.nb())
    info = {
        "rows_per_device": case.geo.rows,
        "density": round(_density(mask, case.geo, case.S, counts), 4),
        **piece_stats(mask, case),
        **load,
    }
    t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    del mask
    try:
        fn = sparse_counts(bench, t_mask, K_CHUNK, mode == "sparse") if vsa else bench.sparse(t_mask, K_CHUNK, mode == "sparse")
        return traced_ms(mesh, fn), info
    finally:
        ttnn.deallocate(t_mask)


def test_t869_vsa(runtime):
    path = os.path.join(OUT, "results.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["case"] for l in open(path) if l.strip()}
    epath, errs = os.path.join(OUT, "errors.jsonl"), {}
    if os.path.exists(epath):
        for l in open(epath):
            if l.strip():
                errs[json.loads(l)["case"]] = errs.get(json.loads(l)["case"], 0) + 1
    bench = P.Bench(runtime)
    left, failed = [], []
    try:
        for i, name in enumerate(CASES):
            key = f"{ROWS}/{name}"
            if key in done or errs.get(key, 0) >= 2:
                continue
            if time.time() > DEADLINE - 40:
                left = [c for c in CASES[i:] if f"{ROWS}/{c}" not in done and errs.get(f"{ROWS}/{c}", 0) < 2]
                break
            t0 = time.time()
            try:
                times, info = timed(bench, name)
            except Exception as e:  # recorded; the next session tries it once more
                logger.error(f"[t869] case {key} failed: {e!r}"[:3000])
                errs[key] = errs.get(key, 0) + 1
                with open(epath, "a") as f:
                    f.write(json.dumps({"case": key, "error": repr(e)[:3000]}) + "\n")
                if PROF:  # the profiler buffers may hold part of this case: the reducer drops the rest of the session
                    with open(os.path.join(OUT, "prof_order.jsonl"), "a") as f:
                        f.write(json.dumps({"case": key, "error": True}) + "\n")
                if errs[key] < 2:
                    failed.append(name)
                continue
            if PROF:  # this case's kernel runs: REPS + 2 launches, read out before the next case
                ttnn.ReadDeviceProfiler(bench.rt.mesh_device)
                with open(os.path.join(OUT, "prof_order.jsonl"), "a") as f:
                    f.write(json.dumps({"case": key, "runs": P.REPS + 2}) + "\n")
            rec = {"case": key, "op_ms": statistics.median(times), "all_ms": times, **EAGER, **info}
            rec["wall_s"] = round(time.time() - t0, 1)
            logger.info(f"[t869] {json.dumps(rec)}")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
    finally:
        bench._free()
        free_counts()
    print(f"T767_LEFT={','.join(failed + left)}")
