import torch, ttnn
import eval.metrics as M
import eval.golden_tests.gen_avg_pool2d.helpers as H
from eval.golden_tests.gen_avg_pool2d.feature_spec import LOOSE_CASES

by = {c["extras"]["case_id"].split("-")[-1]: c for c in LOOSE_CASES}
orig = H.check_output


def spy(out, exp, **kw):
    o = (
        ttnn.to_torch(out).float().reshape(exp.shape)
        if not isinstance(out, torch.Tensor)
        else out.float().reshape(exp.shape)
    )
    e = exp.float()
    pcc = torch.corrcoef(torch.stack([o.flatten(), e.flatten()]))[0, 1].item()
    rr = ((o - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
    print(f"ACC {cid} pcc={pcc:.6f} rel_rms={rr:.5f}")
    return orig(out, exp, **kw)


H.check_output = spy
device = ttnn.open_device(device_id=0)
for cid in ["001", "008", "011", "015", "003", "006"]:
    torch.manual_seed(0)
    c = dict(by[cid])
    H.run_gen_avg_pool2d(c.pop("inputs"), device=device, **c)
ttnn.close_device(device)
