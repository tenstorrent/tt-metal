# Trial only: run a few ops and print the mean time of each, to check that TT_LLK_NULL builds, does not hang,
# and makes compute-bound ops faster. Outputs are garbage with TT_LLK_NULL set.
import sys
import time

import torch
import ttnn

dev = ttnn.open_device(device_id=0)
t = lambda shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(
    torch.randn(shape), dtype=dtype, layout=layout, device=dev
)
a, b = t((1, 1, 1024, 1024)), t((1, 1, 1024, 1024))
w = t((1, 1, 1024, 4096), ttnn.bfloat8_b)
g = t((1, 1, 32, 1024))
q, k, v = t((1, 8, 256, 128)), t((1, 8, 256, 128)), t((1, 8, 256, 128))
rm = t((1, 1, 1024, 1024), layout=ttnn.ROW_MAJOR_LAYOUT)
f32 = t((1, 1, 1024, 1024), ttnn.float32)
lofi = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi)
ops = {
    "add": lambda: ttnn.add(a, b),
    "mul": lambda: ttnn.mul(a, b),
    "silu": lambda: ttnn.silu(a),
    "exp": lambda: ttnn.exp(a),
    "typecast": lambda: ttnn.typecast(f32, ttnn.bfloat16),
    "matmul": lambda: ttnn.matmul(a, w, compute_kernel_config=lofi),
    "rms_norm": lambda: ttnn.rms_norm(a, weight=g),
    "layer_norm": lambda: ttnn.layer_norm(a),
    "softmax": lambda: ttnn.softmax(a, dim=-1),
    "sum": lambda: ttnn.sum(a, dim=-1),
    "tilize": lambda: ttnn.to_layout(rm, ttnn.TILE_LAYOUT),
    "untilize": lambda: ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT),
    "transpose": lambda: ttnn.transpose(a, -2, -1),
    "sdpa": lambda: ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True),
}
for name, op in ops.items():
    try:
        op()
        ttnn.synchronize_device(dev)
        start = time.perf_counter()
        for _ in range(20):
            op()
        ttnn.synchronize_device(dev)
        print(f"SMOKE {name} {(time.perf_counter() - start) / 20 * 1e6:.1f} us", flush=True)
    except Exception as e:  # report and go on: one op's failure must not hide the others
        print(f"SMOKE {name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
ttnn.close_device(dev)
sys.exit(0)
