"""Probe: fused DRAM-streaming matmul (hub mcast -> bank-adjacent workers -> gather) correctness and GB/s."""
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused import smm


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def run(
    mesh,
    K,
    N,
    wdtype,
    per_bank,
    block_tiles,
    num_bufs,
    reader_noc=0,
    skip_math=False,
    fid=ttnn.MathFidelity.HiFi2,
    il=0,
    iters=30,
):
    Kt, Nt = K // 32, N // 32
    torch.manual_seed(0)
    x = torch.randn(32, K)
    w = torch.randn(K, N) * 0.02
    lay = smm.make_layout(Kt, Nt, per_bank, interleave=block_tiles if il else 0)
    hub = (9, 9)
    rect = ((0, 0), (7, 9))
    xt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    xt = ttnn.to_device(xt, mesh, memory_config=smm.core_l1_mem(hub, (32, K)))
    out = ttnn.from_torch(
        torch.zeros(32, N),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    out = ttnn.to_device(out, mesh, memory_config=smm.core_l1_mem(hub, (32, N)))
    wt = smm.upload_weight(mesh, smm.shuffle_weight(w, lay, Kt), wdtype, lay.tiles_per_bank)
    try:
        prog = smm.build_smm_program(
            mesh,
            xt,
            wt,
            out,
            lay,
            Kt,
            wdtype,
            hub,
            rect,
            block_tiles,
            num_bufs,
            reader_noc,
            fidelity=fid,
            skip_math=skip_math,
        )
        ttnn.generic_op([xt, wt, out], prog)
        ttnn.synchronize_device(mesh)
        got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        # golden with the weight as stored
        wq = ttnn.to_torch(ttnn.from_torch(w, dtype=wdtype, layout=ttnn.TILE_LAYOUT)).float()
        ref = x.bfloat16().float() @ wq
        p = pcc(got, ref)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(iters):
            ttnn.generic_op([xt, wt, out], prog)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        dt = (time.perf_counter() - t0) / iters
        ttnn.release_trace(mesh, tid)
        nbytes = K * N * smm.TILE_BYTES[wdtype] / 1024
        print(
            f"K={K} N={N} {wdtype} per_bank={per_bank} W={len(lay.workers)} blk={block_tiles} bufs={num_bufs} "
            f"noc={reader_noc} skip={skip_math} il={il} fid={fid}: pcc={p:.5f} {dt*1e6:.1f} us {nbytes/dt/1e9:.1f} GB/s",
            flush=True,
        )
    finally:
        for t in (xt, out, wt):
            ttnn.deallocate(t)


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=32 << 20)
    try:
        cfgs = [
            (3840, 7680, ttnn.bfloat8_b, 1, 15, 6, 0, True),
            (3840, 7680, ttnn.bfloat8_b, 1, 15, 6, 0, False),
            (3840, 7680, ttnn.bfloat8_b, 5, 15, 6, 0, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat8_b, 5, 15, 6, 0, False, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat8_b, 3, 15, 6, 0, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat8_b, 2, 15, 6, 0, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat8_b, 5, 8, 8, 0, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat8_b, 5, 15, 6, 1, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat4_b, 5, 24, 6, 0, True, ttnn.MathFidelity.HiFi2, 1),
            (3840, 7680, ttnn.bfloat4_b, 5, 24, 6, 0, False, ttnn.MathFidelity.LoFi, 1),
            (3840, 4096, ttnn.bfloat8_b, 4, 15, 6, 0, False, ttnn.MathFidelity.HiFi2, 1),
        ]
        for c in cfgs:
            try:
                run(mesh, *c)
            except Exception as e:  # noqa
                print("FAIL", c, str(e)[:400], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
