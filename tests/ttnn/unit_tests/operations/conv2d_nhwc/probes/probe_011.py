import ttnn, torch
import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd

orig = pd.select_plan


def wrap(g, *a, **k):
    p = orig(g, *a, **k)
    nm = g.N * -(-g.H_out // p.block_h_out) * -(-g.W_out // p.block_w_out)
    print(
        "PLAN",
        g.H,
        g.W,
        g.C_in,
        g.C_out,
        "sharded",
        g.sharded,
        p,
        "m_blocks",
        nm,
        "nkb",
        -(-g.num_taps // p.k_block_taps) * -(-g.tap_tiles // p.k_block_chunk_tiles),
        flush=True,
    )
    return p


pd.select_plan = wrap
from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

_ML = ttnn.TensorMemoryLayout
dev = ttnn.open_device(device_id=0, l1_small_size=0)
for co in (512, 256):
    try:
        run_conv2d_nhwc(
            ((1, 130, 256, 256), co, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1),
            device=dev,
            extras={"math_fidelity": ttnn.MathFidelity.HiFi4},
            dtype=ttnn.bfloat16,
            weight_dtype=ttnn.bfloat16,
            output_dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=_ML.HEIGHT_SHARDED,
            fp32_dest_acc_en=True,
            bias_mode="no_bias",
            padding_mode="zeros",
            activation="none",
        )
        print("pass", co)
    except Exception as e:
        print("Error", e)
ttnn.close_device(dev)
