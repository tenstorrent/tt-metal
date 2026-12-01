"""Bounded, knob-driven reproducer for ttnn.transformer.sparse_ring_sdpa on the WH Galaxy.

Knobs (env): MESH=TPxSP (4x8, 1x8, 1x4, 1x2), ROWS (rows per device, 1024), KCHUNK (256), DENSITY (1.0 = keep all),
POOLED (1), COUNTS (0), GRID_COLS / GRID_ROWS (sdpa grid, default 7 x 9), NUM_LINKS (2), TOPOLOGY (ring|linear),
QBPP (q_blocks_per_pass, unset), EXP_APPROX (0), MODE (sparse|dense|both: dense = the ring-joint op only, as a control;
both = dense first, then sparse), HEADS_PER_DEV (14), SEMS (3), FP32ACC (0), DTYPE (bf16|bf8).
Every op is bounded by TT_METAL_OPERATION_TIMEOUT_SECONDS (set by the driver script).
"""
import dataclasses
import os
import sys
import time

import torch

import tests.nightly.blackhole.sdpa.test_sparse_ring_sdpa as tsr
import ttnn
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (
    Topology,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    open_ring_joint_sdpa_runtime,
)
from tests.nightly.sdpa_perf_utils import MeshConfig

E = os.environ.get
tp, sp = (int(x) for x in E("MESH", "4x8").split("x"))
rows, kchunk = int(E("ROWS", "1024")), int(E("KCHUNK", "256"))
density, pooled, counts = float(E("DENSITY", "1.0")), E("POOLED", "1") == "1", E("COUNTS", "0") == "1"
grid_cols, grid_rows = int(E("GRID_COLS", "7")), int(E("GRID_ROWS", "9"))
num_links, topo = int(E("NUM_LINKS", "2")), E("TOPOLOGY", "ring")
qbpp = int(E("QBPP")) if E("QBPP") else None
exp_approx, mode = E("EXP_APPROX", "0") == "1", E("MODE", "sparse")
heads_per_dev, sems, fp32acc = int(E("HEADS_PER_DEV", "14")), int(E("SEMS", "3")), E("FP32ACC", "0") == "1"
dtype = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[E("DTYPE", "bf16")]

cfg = MeshConfig(is_galaxy=(tp * sp == 32), num_devices=tp * sp, sp_size=sp, tp_size=tp, grid_cols=int(E("FULL_GRID_COLS", "8")), grid_rows=int(E("FULL_GRID_ROWS", "9")))
tsr.MESH_CONFIG = cfg
tsr.HEADS_PER_DEVICE = heads_per_dev
geo = tsr.Geometry(rows, rows * sp, kchunk)
print(
    f"CONFIG mesh={tp}x{sp} rows={rows} logical_n={geo.logical_n} kchunk={kchunk} density={density} pooled={pooled} "
    f"counts={counts} grid={grid_cols}x{grid_rows} links={num_links} topo={topo} qbpp={qbpp} exp_approx={exp_approx} "
    f"mode={mode} heads/dev={heads_per_dev} sems={sems} fp32acc={fp32acc} dtype={E('DTYPE','bf16')} "
    f"op_timeout={E('TT_METAL_OPERATION_TIMEOUT_SECONDS')}",
    flush=True,
)

t0 = time.time()
rt = open_ring_joint_sdpa_runtime(
    cfg,
    fp32_dest_acc_en=fp32acc,
    num_global_semaphores=sems,
    topology=Topology.Ring if topo == "ring" else Topology.Linear,
)
rt = dataclasses.replace(rt, num_links=num_links, sdpa_compute_grid=(grid_cols, grid_rows))
print(
    f"OPEN mesh {tuple(rt.mesh_device.shape)} compute grid {rt.mesh_device.compute_with_storage_grid_size()} "
    f"in {time.time()-t0:.1f}s",
    flush=True,
)
rc = 0
try:
    case = tsr.Case(rt, geo, dtype=dtype)
    q, k, v = case.inputs(0)
    cnt = tsr.random_counts(geo, case.S) if counts else None
    mask = tsr.make_mask(geo, case.S, case.H, density=density, counts=cnt)
    print(
        f"MASK density {tsr._density(mask, geo, case.S):.3f} blocks/shard {geo.nb()} (pad {geo.nb_pad()})", flush=True
    )
    tq = case._upload(q, case.seq_dims, dtype=case.q_dtype)
    tk, tv = (case._upload(x, case.seq_dims, dtype=case.dtype) for x in (k, v))
    ttnn.synchronize_device(rt.mesh_device)
    dense = None
    if mode in ("dense", "both"):
        t1 = time.time()
        out = call_sdpa(
            tq,
            tk,
            tv,
            geo.logical_n,
            False,
            False,
            case.buf_k,
            case.buf_v,
            case.dense_config,
            rt.compute_kernel_config,
            rt.ccl_semaphore_handles,
            rt.num_links,
            rt.sp_axis,
            rt.mesh_device,
            rt.topology,
            rt.worker_sub_device_id,
            rt.ccl_column,
        )
        dense = ttnn.to_torch(out, mesh_composer=case.composer).float()
        print(f"DENSE ok in {time.time()-t1:.1f}s finite={bool(torch.isfinite(dense).all())}", flush=True)
    if mode in ("sparse", "both"):
        t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        t_pk = t_pv = None
        if pooled:
            pk, pv = (case.quantize(tsr.pool(x, geo, case.S, cnt)) for x in (k, v))
            t_pk, t_pv = (case._upload(x, case.dims(None, 1), dtype=case.dtype) for x in (pk, pv))
        t_counts = None
        if counts:
            t_counts = case._upload(
                cnt.reshape(1, 1, 1, -1), case.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
        case.sparse_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid_cols, grid_rows),
            q_chunk_size=tsr.BLOCK,
            k_chunk_size=kchunk,
            exp_approx_mode=exp_approx,
        )
        ttnn.synchronize_device(rt.mesh_device)
        t1 = time.time()
        out = case.call(tq, tk, tv, t_mask, t_pk, t_pv, q_blocks_per_pass=qbpp, block_counts=t_counts)
        print(f"SPARSE launched in {time.time()-t1:.1f}s; reading back", flush=True)
        sparse = ttnn.to_torch(out, mesh_composer=case.composer).float()
        print(f"SPARSE ok in {time.time()-t1:.1f}s finite={bool(torch.isfinite(sparse).all())}", flush=True)
        if dense is not None and density >= 1.0:
            print(f"PCC sparse vs dense {tsr._pcc(sparse, dense):.6f}", flush=True)
    print("RESULT PASS", flush=True)
except Exception as e:
    print(f"RESULT FAIL {type(e).__name__}: {str(e)[:600]}", flush=True)
    rc = 1
finally:
    t2 = time.time()
    try:
        close_ring_joint_sdpa_runtime(rt)
    except Exception as e:
        print(f"CLOSE error {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"CLOSE in {time.time()-t2:.1f}s", flush=True)
sys.exit(rc)
