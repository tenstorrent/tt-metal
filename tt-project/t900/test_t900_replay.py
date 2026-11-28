# t900 copy of t873's copy of t767's throwaway timing driver, plus an md5 of the op's output per case (out_md5: equal
# across kernel arms = bit-identical output; the inputs are seeded). Never pushed; a case that raises is recorded in
# errors.jsonl and the session goes on; a case with two errors is given up: LoFi op timings of the dense ring SDPA, the K / V gather and the
# sparse ring SDPA on masks that separate the sparse op's cost terms. run767.sh copies it beside the nightly tests.
#   T767_ROWS   rows per device (9184 = 10 s)      T767_CASES  comma list, see `timed`
#   T767_LOGICAL_N  real tokens over the ring (default: every row; sulphur's 10 s bucket: rows 9600, 73419)
#   T767_OUT    results.jsonl folder (appended; cases already there are skipped)   T767_DEADLINE  epoch to stop at
# Cases: gather | dense | dense-hifi | <sparse|kept>[-hifi][@<k_chunk>]:<mask>, mask = rand<d> (band +-1, block 0 per shard, random d),
#   diag (the diagonal only), steps<n> (every n-th Q block keeps one block of every 256-token piece: all steps, no
#   math), clus<d> / uneven<d> / band<d> (make_structured_mask), sol:<npz> or sol:[t<tau>]s<step>l<layer> (a #764 mask dump
#   from T767_MASKS/f243 at 9600 rows, f158 at 6144; t100 = the tau 100 dump).
import hashlib
import json
import os
import statistics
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
)

runtime = P.runtime
ROWS = int(os.environ.get("T767_ROWS", "9184"))
LOGICAL_N = int(os.environ.get("T767_LOGICAL_N", "0")) or None
CASES = [c for c in os.environ.get("T767_CASES", "gather,dense,sparse:rand0.2").split(",") if c]
OUT = os.environ.get("T767_OUT", ".")
DEADLINE = float(os.environ.get("T767_DEADLINE", "0")) or time.time() + 480
K_CHUNK = 256  # the case's K / V piece in tokens (<mode>@<k> sets it)
P.DENSE_CHUNKS.setdefault(ROWS, (320, 384) if ROWS <= 6144 else (256, 512))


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


def build_mask(name, geo, S, H):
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
elif os.environ.get("T873_REPS"):  # t873 blx04 A/B: more timed replays per case
    P.REPS = int(os.environ["T873_REPS"])
HOST = None
if os.environ.get("T873_AB"):  # folder of the harness's fasth3_ab.py: host load and free memory go into each row
    import sys

    sys.path.insert(0, os.environ["T873_AB"])
    from fasth3_ab import host_state as HOST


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
            out = fn()
            ttnn.synchronize_device(mesh)
            h, total, absum, bad = hashlib.md5(), 0.0, 0.0, 0
            for t in ttnn.get_device_tensors(out):
                x = ttnn.to_torch(t).float()
                h.update(x.contiguous().numpy().tobytes())
                bad += int((~torch.isfinite(x)).sum())
                x = torch.nan_to_num(x.double(), nan=0.0, posinf=0.0, neginf=0.0)
                total += float(x.sum())
                absum += float(x.abs().sum())
            P._free(out)
            EAGER.update(out_md5=h.hexdigest(), out_sum=total, out_abs_sum=absum, out_nonfinite=bad)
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
    case = bench.shape(ROWS, LOGICAL_N, lofi=not hifi)
    mask = build_mask(mask_name, case.geo, case.S, case.H)
    info = {"density": round(_density(mask, case.geo, case.S), 4), **piece_stats(mask, case)}
    t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    del mask
    try:
        return traced_ms(mesh, bench.sparse(t_mask, K_CHUNK, mode == "sparse")), info
    finally:
        ttnn.deallocate(t_mask)


def test_t767_profile(runtime):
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
                logger.error(f"[t873] case {key} failed: {e!r}"[:3000])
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
            rec = {"case": key, "rows": ROWS, "op_ms": statistics.median(times), "all_ms": times, **EAGER, **info}
            rec["wall_s"] = round(time.time() - t0, 1)
            if HOST:
                rec["host"] = HOST()
            logger.info(f"[t767] {json.dumps(rec)}")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
    finally:
        bench._free()
    print(f"T767_LEFT={','.join(failed + left)}")
