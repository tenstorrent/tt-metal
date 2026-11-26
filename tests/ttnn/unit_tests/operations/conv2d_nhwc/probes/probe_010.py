import torch, ttnn
import eval.golden_tests.conv2d_nhwc.helpers as h
import eval.metrics as m

real = h.check_output


def spy(*a, **k):
    r = real(*a, **k)
    print("METRIC", r)
    return r


h.check_output = spy
dev = ttnn.open_device(device_id=0)
try:
    torch.manual_seed(0)
    for g in [((1, 258, 512, 256), 256, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1)]:
        h.run_conv2d_nhwc(
            g,
            dtype=ttnn.bfloat16,
            weight_dtype=ttnn.bfloat16,
            output_dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
            fp32_dest_acc_en=True,
            bias_mode="no_bias",
            padding_mode="zeros",
            activation="none",
            device=dev,
            extras={"math_fidelity": ttnn.MathFidelity.HiFi4},
        )
finally:
    ttnn.close_device(dev)
