import ttnn
import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd

orig = pd.select_plan


def sp(g, nc, *a):
    p = orig(g, nc, *a)
    print("PLAN", nc, p, "banks", a[-1])
    return p


pd.select_plan = sp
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
    if c["extras"]["case_id"] in ("conv2d-005", "conv2d-022"):
        run_conv2d_nhwc(c["inputs"], device=dev, extras=c["extras"], **{a: c[a] for a in AX})
        print("OK", c["extras"]["case_id"])
ttnn.close_device(dev)
