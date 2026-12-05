# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b probe: the per-user commit ops of the V2 round (masked blend of GDN state / conv ring rows by the accept flag) on ONE chip: which stock
formulation works on the head-major DRAM height-sharded state and what it costs (trace replay, us per op).

    chips.sh run b5-model -- python bench_commit.py --live 4
"""

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, REPO.as_posix())
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402


def emit(**kw):
    print(json.dumps(kw), flush=True)


def timed(mesh, fn, reps=20, windows=5):
    fn()  # eager (compile)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    wins = []
    for _ in range(windows):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / reps * 1e6)
    ttnn.release_trace(mesh, tid)
    return sorted(wins)[len(wins) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=4)
    ap.add_argument("--trace-mb", type=int, default=64)
    a = ap.parse_args()
    B = a.live
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    try:
        gdn_p3.configure()
        rep = ttnn.ReplicateTensorToMesh(mesh)
        st_a = gdn_p3.alloc_state(mesh, B, torch.randn(B, D.HEADS, 128, 128))
        st_b = gdn_p3.alloc_state(mesh, B, torch.randn(B, D.HEADS, 128, 128))
        acc = torch.tensor([1.0, 0.0, 1.0, 0.0] * 8)[:B]

        def mask(shape, dtype, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.from_torch(
                acc.reshape(shape), dtype=dtype, layout=layout, device=mesh, memory_config=mc, mesh_mapper=rep
            )

        # reference result on the host
        ha, hb = gdn_p3.read_state(st_a), gdn_p3.read_state(st_b)  # [B, 8, 128, 128]
        ref = torch.where(acc.bool().reshape(B, 1, 1, 1), ha, hb)

        def check(out):
            got = gdn_p3.read_state(out)
            return float((got - ref).abs().max())

        tries = {}
        m_bf = mask((1, B, 1, 1), ttnn.bfloat16)
        m_f32 = mask((1, B, 1, 1), ttnn.float32)
        tries["where_bf16_mask"] = lambda: ttnn.where(m_bf, st_a, st_b)
        tries["where_f32_mask"] = lambda: ttnn.where(m_f32, st_a, st_b)
        tries["where_f32_mask_sharded_out"] = lambda: ttnn.where(m_f32, st_a, st_b, memory_config=st_a.memory_config())
        tries["mul_add_f32"] = lambda: ttnn.add(
            st_b, ttnn.multiply(ttnn.subtract(st_a, st_b), m_f32), memory_config=st_a.memory_config()
        )
        for name, fn in tries.items():
            try:
                out = fn()
                ttnn.synchronize_device(mesh)
                err = check(out) if out.shape == st_a.shape else f"shape {out.shape}"
                emit(
                    ev="commit_variant",
                    name=name,
                    live=B,
                    maxdiff=err,
                    us=round(timed(mesh, fn), 1),
                    sharded=out.is_sharded(),
                )
            except Exception as e:  # noqa: BLE001
                emit(ev="commit_variant", name=name, live=B, error=str(e).strip().splitlines()[-1][:300])
                traceback.print_exc(limit=1)
        # in-place where on the state (output_tensor=) and on ring-like rows [1,1,32,2048] bf16 with a 32-row mask
        try:
            fn = lambda: ttnn.where(m_bf, st_a, st_b, output_tensor=st_b)  # noqa: E731
            fn()
            ttnn.synchronize_device(mesh)
            emit(ev="state_where_inplace", maxdiff=check(st_b), us=round(timed(mesh, fn), 1))
        except Exception as e:  # noqa: BLE001
            emit(ev="state_where_inplace", error=str(e).strip().splitlines()[-1][:300])
        rm_host = torch.zeros(1, 1, 32, 1)
        rm_host[0, 0, :B, 0] = acc
        for mc_name, mc in (("L1", ttnn.L1_MEMORY_CONFIG), ("DRAM", ttnn.DRAM_MEMORY_CONFIG)):
            mk = lambda t: ttnn.from_torch(
                t.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc
            )  # noqa: E731
            ra, rb = mk(torch.randn(1, 1, 32, D.QKV_WIDTH)), mk(torch.randn(1, 1, 32, D.QKV_WIDTH))
            rm = mk(rm_host)
            for name, fn in (
                ("ring_where_new", lambda: ttnn.where(rm, ra, rb, memory_config=mc)),
                ("ring_where_inplace", lambda: ttnn.where(rm, ra, rb, output_tensor=rb)),
            ):
                try:
                    fn()
                    emit(ev=name, mem=mc_name, us=round(timed(mesh, fn), 1))
                except Exception as e:  # noqa: BLE001
                    emit(ev=name, mem=mc_name, error=str(e).strip().splitlines()[-1][:300])
            emit(ev="ring_copy", mem=mc_name, us=round(timed(mesh, lambda: ttnn.copy(ra, rb)), 1))
        emit(ev="state_copy", us=round(timed(mesh, lambda: ttnn.copy(st_a, st_b)), 1))
        # PLE lane-select gather on the stacked ring [9,4,32,2048]: multiply by a one-hot [9,1,32,1] mask, sum over the slots
        ring9 = ttnn.from_torch(torch.randn(9, 4, 32, 2048).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        oh = torch.zeros(9, 1, 32, 1)
        for u in range(B):
            oh[(u * 2) % 9, 0, u, 0] = 1
        ohd = ttnn.from_torch(
            oh.bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        try:
            gat = lambda: ttnn.sum(
                ttnn.multiply(ring9, ohd, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                dim=0,
                keepdim=True,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # noqa: E731
            out = ttnn.to_torch(gat()).float()
            r9 = ttnn.to_torch(ring9).float()
            ref = torch.stack([r9[(u * 2) % 9, :, u, :] for u in range(B)], dim=1)  # [4, B, 2048]
            emit(ev="ple_gather", maxdiff=float((out[0, :, :B] - ref).abs().max()), us=round(timed(mesh, gat), 1))
        except Exception as e:  # noqa: BLE001
            emit(ev="ple_gather", error=str(e).strip().splitlines()[-1][:300])
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
