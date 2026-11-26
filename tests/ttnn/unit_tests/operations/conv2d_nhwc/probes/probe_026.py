import ttnn, torch
import eval.golden_tests.conv2d_nhwc.helpers as h
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES

real = h.check_output
cur = {}


def spy(*a, **k):
    m = real(*a, **k)
    print("ACC", cur["id"], m)
    return m


h.check_output = spy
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
device = ttnn.open_device(device_id=0)
try:
    for c in LOOSE_CASES:
        if c["extras"]["case_id"] in (
            "conv2d-008",
            "conv2d-009",
            "conv2d-013",
            "conv2d-014",
            "conv2d-015",
            "conv2d-016",
            "conv2d-017",
            "conv2d-012",
        ):
            cur["id"] = c["extras"]["case_id"]
            h.run_conv2d_nhwc(c["inputs"], device=device, extras=c["extras"], **{a: c[a] for a in AX})
finally:
    ttnn.close_device(device)
