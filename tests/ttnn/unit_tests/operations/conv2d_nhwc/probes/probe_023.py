import ttnn
import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd
import ttnn.operations.conv2d_nhwc._old_pd as old

cur = {}
orig = pd.select_plan


def sp(g, nc, *a):
    p = orig(g, nc, *a)
    RES.append(0)
    o = old.select_plan(g, nc, *a)
    cur["d"] = (p, o)
    return p


pd.select_plan = sp
ttnn.generic_op = lambda io, desc: io[-1]
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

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
dev = ttnn.open_device(device_id=0)
for c in LOOSE_CASES:
    cid = c["extras"]["case_id"]
    cur.clear()
    try:
        run_conv2d_nhwc(c["inputs"], device=dev, extras=c["extras"], **{a: c[a] for a in AX})
    except Exception as e:
        pass
    if "d" not in cur:
        print("ERR", cid)
        continue
    p, o = [tuple(vars(x).values()) for x in cur["d"]]
    print(("SAME " if p == o else "DIFF ") + cid, "" if p == o else f"\n   new {p}\n   old {o}")
ttnn.close_device(dev)
