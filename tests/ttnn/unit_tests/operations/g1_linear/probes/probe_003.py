import torch, ttnn, math
from ttnn.operations.g1_linear import g1_linear
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

device = ttnn.open_device(device_id=0)
cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)
shapes = [
    ((1, 1024, 3072), (3072, 3072)),
    ((1, 4096, 3072), (3072, 3072)),
    ((1, 512, 5120), (5120, 8192)),
    ((1, 2048, 3072), (3072, 12288)),
]
for ash, bsh in shapes:
    for act in ["none", "relu", "silu", "gelu"]:
        torch.manual_seed(0)
        A = torch.randn(ash)
        B = torch.randn(bsh) / math.sqrt(bsh[0])
        a = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        b = ttnn.from_torch(B, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(ash[:-1]) + [bsh[-1]]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        desc = pd.create_program_descriptor(
            a,
            b,
            out,
            cfg,
            bias=None,
            activation=act,
            placement="interleaved",
            out_own_spec=False,
            transpose_a=False,
            transpose_b=False,
        )
        raw = any(any(d[0] == "GM_NONE_RAW_WALK" for d in k.defines) for k in desc.kernels)
        y = ttnn.to_torch(g1_linear(a, b, activation=None if act == "none" else act, compute_kernel_config=cfg)).float()
        ref = A.float() @ ttnn.to_torch(b).float()
        ref = {
            "none": lambda t: t,
            "relu": torch.relu,
            "silu": torch.nn.functional.silu,
            "gelu": torch.nn.functional.gelu,
        }[act](ref)
        pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
        rrms = ((y - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print(f"PROBE {ash}x{bsh} act={act} raw_walk={raw} pcc={pcc:.6f} rrms={rrms:.5f}")
ttnn.close_device(device)
