"""The model's norm.py:tail call on a (1,4) line of 4 Galaxy chips: stock (ttnn.all_gather + ttnn.rms_norm) or generated
(all_gather_rms_norm), warm, AGRMS_ITERS calls. AGRMS_IMPL=stock|gen. AGRMS_SAVE=<path>: save chip 0's output and the
input (same seed both impls) for the bit-exactness check. Inputs: the model's per-chip slice [1,1,640,1408] bf16 (the
wide read's output, ~N(0, 1) scale), gamma [1,1,1,5632] bf16 TILE, eps 1e-5, HiFi4 + fp32 DEST accumulation."""
import os
import torch
import ttnn

IMPL = os.environ.get("AGRMS_IMPL", "stock")
ITERS = int(os.environ.get("AGRMS_ITERS", "10"))
M, W, G, EPS = 640, 5632, 4, float(os.environ.get("AGRMS_EPS", "1e-5"))


def test_agrms_bench():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, G))
    try:
        torch.manual_seed(0)
        x = (torch.randn(1, 1, M, W) * 0.7 + 0.05).bfloat16()
        gamma = (1.0 + 0.2 * torch.randn(1, 1, 1, W)).bfloat16()
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(None, 3), mesh_shape=(1, G)))
        gt = ttnn.from_torch(gamma, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        cfg = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                     math_approx_mode=False, fp32_dest_acc_en=True,
                                                     packer_l1_acc=False)
        mc = ttnn.DRAM_MEMORY_CONFIG
        if IMPL == "stock":
            def call():
                full = ttnn.all_gather(xt, dim=3, cluster_axis=1, memory_config=mc)
                out = ttnn.rms_norm(full, weight=gt, epsilon=EPS, memory_config=mc, compute_kernel_config=cfg)
                ttnn.deallocate(full)
                return out
        else:
            from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm
            gcfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
            topo = getattr(ttnn.Topology, os.environ.get("AGRMS_TOPOLOGY", "Linear"))

            def call():
                return all_gather_rms_norm(xt, cluster_axis=1, gamma=gt, epsilon=EPS, topology=topo,
                                           compute_kernel_config=gcfg, memory_config=mc)
        for _ in range(2):
            ttnn.deallocate(call())
        ttnn.synchronize_device(mesh)
        for _ in range(ITERS):
            out = call()
            ttnn.synchronize_device(mesh)
            if _ < ITERS - 1:
                ttnn.deallocate(out)
        save = os.environ.get("AGRMS_SAVE")
        if save:
            outs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
            torch.save({"x": x, "gamma": gamma, "out": outs}, save)
            ref = torch.nn.functional.rms_norm(x.float(), (W,), gamma.float().reshape(W), EPS)
            o = outs[0].float()
            print(f"AGRMS {IMPL}: rel_l2 vs fp32 torch {((o - ref).norm() / ref.norm()).item():.3e}; "
                  f"chips equal {all(torch.equal(outs[0], t) for t in outs)}", flush=True)
        ttnn.deallocate(out)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
