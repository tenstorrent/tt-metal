"""The model's gdp.py:_project call on a (1,4) line of 4 Galaxy chips: stock (ttnn.linear fp32 out, HiFi4 fp32 DEST, the
model's program config + ttnn.reduce_scatter fp32 over the TP line, then the bf16 rounding the wide write does) or
generated (matmul_reduce_scatter, scatter_dim -1). MRS_IMPL=stock|gen, MRS_ITERS, MRS_SAVE=<path>, MRS_K (640: GDP wo;
1792: shared-expert down)."""
import os
import torch
import ttnn

IMPL = os.environ.get("MRS_IMPL", "stock")
ITERS = int(os.environ.get("MRS_ITERS", "10"))
M, K, N, G = 640, int(os.environ.get("MRS_K", "640")), 5632, 4


def _pc(mesh, M, K, N):  # tt/mm_config.py's rule, fp32 DEST
    g = mesh.compute_with_storage_grid_size()
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    pm = -(-Mt // min(g.y, Mt)); pn = -(-Nt // min(g.x, Nt))
    gy, gx = -(-Mt // pm), -(-Nt // pn)
    ibw = next(b for b in (16, 8, 4, 2, 1) if Kt % b == 0)
    sh, sw = 1, 1
    for h in range(1, pm + 1):
        for v in range(1, pn + 1):
            if pm % h == 0 and pn % v == 0 and h * v <= 4 and (h * v, v) > (sh * sw, sw):
                sh, sw = h, v
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, fuse_batch=True)


def test_mrs_bench():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, G))
    try:
        torch.manual_seed(0)
        a = (torch.randn(1, G, M, K) * 0.5).bfloat16()          # each chip its own K-slice activation
        w = (torch.randn(G, K, N) / K ** 0.5).bfloat16()        # each chip its own K-slice weight
        at = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(None, 1), mesh_shape=(1, G)))
        at = ttnn.reshape(at, (1, 1, M, K))
        wt = ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(None, 0), mesh_shape=(1, G)))
        wt = ttnn.reshape(wt, (1, 1, K, N))
        cfg = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                     math_approx_mode=False, fp32_dest_acc_en=True,
                                                     packer_l1_acc=False)
        mc = ttnn.DRAM_MEMORY_CONFIG
        if IMPL == "stock":
            pc = _pc(mesh, M, K, N)

            def call():
                part = ttnn.linear(at, wt, dtype=ttnn.float32, memory_config=mc, compute_kernel_config=cfg,
                                   program_config=pc)
                red = ttnn.reduce_scatter(part, dim=3, cluster_axis=1, memory_config=mc)
                ttnn.deallocate(part)
                return red
        else:
            from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
            gcfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
            w2 = ttnn.reshape(wt, (K, N))

            def call():
                return matmul_reduce_scatter(at, w2, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Linear,
                                             num_links=2, compute_kernel_config=gcfg, memory_config=mc,
                                             output_dtype=ttnn.float32)
        for _ in range(2):
            ttnn.deallocate(call())
        ttnn.synchronize_device(mesh)
        for i in range(ITERS):
            out = call()
            ttnn.synchronize_device(mesh)
            if i < ITERS - 1:
                ttnn.deallocate(out)
        save = os.environ.get("MRS_SAVE")
        if save:
            outs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
            torch.save({"a": a, "w": w, "out": outs}, save)
        ttnn.deallocate(out)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
