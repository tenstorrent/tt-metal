import ttnn
from models.tt_dit.models.transformers.minimax_h3.agmm_config import AgmmMode, agmm_block_size, agmm_pins, agmm_kwargs

G = ttnn.CoreCoord(12, 10)
ckc = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True
)
L = {"to_qkv": (5376, 5376), "ff1": (5376, 7168), "to_out": (7168, 1344)}
for name, (k, n) in L.items():
    p = agmm_pins(
        k, n, full_grid=G, num_links=2, compute_kernel_config=ckc, mode=AgmmMode.BALANCED, dynamic_length=False
    )
    print(name, "bucketed balanced pin:", None if p is None else sorted(p))
    for rows in (4608, 9728, 9760, 9984):
        print(
            "  rows",
            rows,
            "table off",
            agmm_block_size(k, n, rows),
            "floor on",
            agmm_block_size(k, n, rows, floor=True),
        )
