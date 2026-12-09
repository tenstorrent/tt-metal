import torch, ttnn, sys
from ttnn.operations.gen_clone import gen_clone

dev = ttnn.open_device(device_id=0)
D = {
    "f32": ttnn.float32,
    "bf16": ttnn.bfloat16,
    "bf8": ttnn.bfloat8_b,
    "bf4": ttnn.bfloat4_b,
    "i32": ttnn.int32,
    "u32": ttnn.uint32,
    "u16": ttnn.uint16,
    "u8": ttnn.uint8,
}


def make(dt, shape=(2, 64, 96)):
    torch.manual_seed(0)
    if dt == ttnn.int32:
        t = torch.randint(-3000000, 3000000, shape, dtype=torch.int32)
    elif dt == ttnn.uint32:
        t = torch.randint(0, 3000000, shape, dtype=torch.int32)
    elif dt == ttnn.uint16:
        t = torch.randint(0, 60000, shape, dtype=torch.int32)
    elif dt == ttnn.uint8:
        t = torch.randint(0, 255, shape, dtype=torch.int32)
    else:
        t = torch.randn(shape) * 300
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


cfgs = {"fp32acc": ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)}
for cn, cfg in cfgs.items():
    for ni, di in D.items():
        x = make(di)
        for no, do in D.items():
            if do == di:
                continue
            try:
                ref = ttnn.to_torch(ttnn.clone(x, dtype=do, compute_kernel_config=cfg))
            except Exception as e:
                print(f"FORM {cn} {ni}->{no}: stock-refuses")
                continue
            try:
                out = ttnn.to_torch(gen_clone(x, dtype=do, compute_kernel_config=cfg))
                ne = (
                    (out.view(torch.int32) != ref.view(torch.int32)).sum().item()
                    if out.dtype == ref.dtype == torch.float32
                    else (out.double() != ref.double()).sum().item()
                )
                print(
                    f"FORM {cn} {ni}->{no}: {'EQUAL' if ne==0 else 'DIFF '+str(ne)+' e.g. g6 '+str(out.flatten()[:3].tolist())+' stock '+str(ref.flatten()[:3].tolist())}"
                )
            except Exception as e:
                print(f"FORM {cn} {ni}->{no}: g6-FAIL {str(e).splitlines()[0][:120]}")
ttnn.close_device(dev)
