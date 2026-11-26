import ttnn, torch
import eval.golden_tests.conv2d_nhwc.helpers as H
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES

real = H.check_output


def spy(out, exp, **kw):
    o = ttnn.to_torch(out).float().reshape(exp.shape) if not isinstance(out, torch.Tensor) else out.float()
    e = exp.float()
    pcc = torch.corrcoef(torch.stack([o.flatten(), e.flatten()]))[0, 1].item()
    rr = ((o - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
    print("ACC", kw.get("shape"), "pcc=%.7f relrms=%.5f" % (pcc, rr), flush=True)
    return real(out, exp, **kw)


H.check_output = spy
dev = ttnn.open_device(device_id=0)
by = {c["extras"]["case_id"]: c for c in LOOSE_CASES}
AX = (
    "dtype",
    "weight_dtype",
    "output_dtype",
    "layout",
    "output_layout",
    "memory_layout",
    "fp32_dest_acc_en",
    "bias_mode",
    "padding_mode",
    "activation",
)
for cid in ("conv2d-002", "conv2d-006"):
    c = by[cid]
    H.run_conv2d_nhwc(c["inputs"], device=dev, extras=c["extras"], **{a: c[a] for a in AX})
ttnn.close_device(dev)
