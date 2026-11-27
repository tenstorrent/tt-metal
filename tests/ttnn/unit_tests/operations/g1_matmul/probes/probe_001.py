import math, torch, ttnn
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor, quantize
from ttnn.operations.g1_matmul import g1_matmul

device = ttnn.open_device(device_id=0)


def ratio(actual, expected):
    thresh = 0.1 * expected.std().item()
    mask = torch.isfinite(actual) & (expected.abs() > thresh)
    r = (actual[mask] / expected[mask]).double()
    return torch.quantile(r[: 1 << 20], torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()


try:
    for a_s, b_s in [((1, 384, 1536), (1536, 1024)), ((1, 64, 8192), (8192, 256))]:
        torch.manual_seed(0)
        A = torch.randn(a_s)
        B = torch.randn(b_s) / math.sqrt(a_s[-1])
        exp = torch.matmul(quantize(A, ttnn.bfloat8_b), quantize(B, ttnn.bfloat8_b))
        print("PROBE", a_s, "host bfp8 quantize(ref)/ref:", ratio(quantize(exp, ttnn.bfloat8_b), exp))
        ta = create_ttnn_input_tensor(A, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        tb = create_ttnn_input_tensor(B, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        for acc in (False, True):
            for od in (ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32):
                cfg = ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=acc, math_approx_mode=False
                )
                out = ttnn.to_torch(g1_matmul(ta, tb, dtype=od, compute_kernel_config=cfg)).float()
                print("PROBE", a_s, f"acc={acc} out={od}", [round(x, 5) for x in ratio(out, exp)])
finally:
    ttnn.close_device(device)
