import sys, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/groupnorm_sc_N_1_HW_C_b")
import test_groupnorm_sc_N_1_HW_C_b_large_mean as T

dev = ttnn.open_device(device_id=0)
try:
    shape, G = (1, 1, 512, 200), 8
    C = shape[-1]
    torch.manual_seed(1)
    g = torch.randn(C).to(torch.bfloat16)
    b = torch.randn(C).to(torch.bfloat16)
    for mean in [0.0, 1.0, 10.0, 30.0, 100.0, 1000.0]:
        torch.manual_seed(0)
        x = T._quantize(torch.randn(shape) + mean, T.BF16)
        e = T._reference(x, G, g, b)
        y = T._generated(
            dev,
            x.to(torch.bfloat16),
            G,
            g,
            b,
            dtype=T.BF16,
            layout=T.TILE,
            mem=T.DRAM,
            grid=None,
            in_place=False,
            tuning={},
        )
        try:
            rn = T._rel_rms(T._native_dram(dev, x.to(torch.bfloat16), G, g, b), e)
        except Exception as ex:
            rn = float("nan")
            print("ERR native", repr(ex)[:200], flush=True)
        print(f"ROW c_non_aligned 512x200 G8 | {mean:g} | {T._rel_rms(y, e):.5f} | {rn:.5f}", flush=True)
finally:
    ttnn.close_device(dev)
