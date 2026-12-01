import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import create_ttnn_input_tensor, pytorch_groupnorm_sc_N_1_HW_C

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for name, x in [
    ("randn", torch.randn(1, 1, 32, 32)),
    ("rowidx", torch.arange(32).float().view(1, 1, 32, 1).expand(1, 1, 32, 32).contiguous() / 8),
    ("colidx", torch.arange(32).float().view(1, 1, 1, 32).expand(1, 1, 32, 32).contiguous() / 8),
]:
    x = x.to(torch.bfloat16)
    tt = create_ttnn_input_tensor(x, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt, 1)).float()
    ref = pytorch_groupnorm_sc_N_1_HW_C(x, 1).float()
    xf = x.float().flatten()
    yf = y.flatten()
    A = torch.stack([xf, torch.ones_like(xf)], 1)
    sol = torch.linalg.lstsq(A, yf.unsqueeze(1)).solution.flatten()
    resid = (A @ sol - yf).abs().max()
    m = xf.mean()
    s = xf.var(unbiased=False)
    print(
        name,
        "fit a,b",
        sol.tolist(),
        "resid",
        float(resid),
        "true a",
        float(1 / torch.sqrt(s + 1e-5)),
        "true -b",
        float(-m / torch.sqrt(s + 1e-5)),
    )
    print(" y[0,:8]", y[0, 0, 0, :8].tolist())
    print(" ref[0,:8]", ref[0, 0, 0, :8].tolist())
    print(" y[:8,0]", y[0, 0, :8, 0].tolist())
    print(" y[16:20,16]", y[0, 0, 16:20, 16].tolist(), "ref", ref[0, 0, 16:20, 16].tolist())
ttnn.close_device(device)
