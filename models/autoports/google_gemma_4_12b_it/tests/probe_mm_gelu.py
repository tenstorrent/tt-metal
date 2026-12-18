"""Is the 1D matmul (fused GELU_TANH) bit-identical to minimal_matmul (fused GELU_TANH) at M=256 on the gate shape?"""
import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.prefill import PrefillModel

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
try:
    rep = ttnn.ReplicateTensorToMesh(dev)
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    pm = PrefillModel.__new__(PrefillModel)
    pm.mesh = dev
    g = torch.load("/dev/null") if False else None
    for K, N in ((3840, 7680), (7680, 3840), (3840, 4096), (2048, 3840)):
        w = ttnn.from_torch(
            torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep
        )
        x = ttnn.from_torch(
            torch.randn(1, 1, 256, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep
        )
        for act in (None, ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)):
            a = ttnn.experimental.minimal_matmul(
                x, w, fused_activation=act, compute_kernel_config=ck, dtype=ttnn.bfloat16
            )
            b = ttnn.matmul(
                x,
                w,
                program_config=pm._cfg_1d(256, K, N, act),
                compute_kernel_config=ck,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ta, tb = (ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float() for t in (a, b))
            print(
                K,
                N,
                "act" if act else "none",
                "max|d|",
                (ta - tb).abs().max().item(),
                "n diff",
                (ta != tb).sum().item(),
                flush=True,
            )
finally:
    ttnn.close_mesh_device(dev)
