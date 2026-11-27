import math, torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul
from eval.golden_tests.g1_matmul.helpers import quantize

dev = ttnn.open_device(device_id=0)
F = {None: lambda y: y, "relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu}


def run(a_l, b_l, act, adt=ttnn.bfloat16, bdt=ttnn.bfloat16, acc=True):
    torch.manual_seed(0)
    A = torch.randn(a_l)
    B = torch.randn(b_l) / math.sqrt(a_l[-1])
    ta = ttnn.from_torch(A, dtype=adt, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(B, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=dev)
    exp = F[act](torch.matmul(quantize(A, adt).float(), quantize(B, bdt).float()))
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=acc)
    got = ttnn.to_torch(g1_matmul(ta, tb, activation=act, compute_kernel_config=cfg)).float()
    e = (got - exp).flatten()
    x = exp.flatten()
    pcc = torch.corrcoef(torch.stack([got.flatten(), x]))[0, 1].item()
    rms = e.pow(2).mean().sqrt().item() / x.std().item()
    print(f"RESULT {a_l}x{b_l} act={act} A={adt} B={bdt} acc={acc}: pcc={pcc:.6f} rel_rms={rms:.5f}")


for act in ["relu", "silu", "gelu"]:
    run((1, 1, 256, 512), (512, 512), act)
    run((1, 1024, 2048), (2048, 1024), act)
    run((1, 256, 2048), (2048, 512), act, ttnn.bfloat8_b, ttnn.bfloat8_b, False)
for adt in [ttnn.bfloat16, ttnn.float32]:
    run((1, 128, 512), (512, 256), None, adt, ttnn.float32)
    run((1, 512, 4096), (4096, 1024), None, adt, ttnn.float32)
run((1, 256, 2048), (2048, 512), None, ttnn.bfloat8_b, ttnn.float32, False)
ttnn.close_device(dev)
