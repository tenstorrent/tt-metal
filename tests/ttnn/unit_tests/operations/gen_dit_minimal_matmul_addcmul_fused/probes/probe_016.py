import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

device = ttnn.open_device(device_id=0)
try:
    torch.manual_seed(0)
    for m in (16384, 37824):
        a = torch.randn(1, 1, m, 5120).bfloat16()
        b = (torch.randn(5120, 2560) / 64).bfloat16()
        r = torch.randn(1, 1, m, 2560).bfloat16()
        g = torch.randn(1, 1, 1, 2560).bfloat16()
        z = torch.randn(1, 2560).bfloat16()
        to = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        ckc = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        outs = []
        for _ in range(2):
            outs.append(
                ttnn.to_torch(
                    gen_dit_minimal_matmul_addcmul_fused(
                        to(a), to(b), 1.0, to(r), to(g), to(z), compute_kernel_config=ckc
                    )
                ).float()
            )
        ref = r.float() + (a.float() @ b.float() + z.float()) * g.float()
        got = outs[0].reshape(ref.shape)
        pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
        rms = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print(f"ACC M={m}: PCC={pcc:.6f} relRMS={rms:.5f} bit_identical_repeat={torch.equal(outs[0], outs[1])}")
finally:
    ttnn.close_device(device)
