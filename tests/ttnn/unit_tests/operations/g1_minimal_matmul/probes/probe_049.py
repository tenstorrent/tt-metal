import itertools, ttnn
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD
from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES, INPUTS, FEATURE_CASES

dev = ttnn.open_device(device_id=0)
DR = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def T(shape, dt, mc=DR):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, ttnn.TILE_LAYOUT, dev, mc)


cells = []
for i, c in enumerate(LOOSE_CASES):
    cells.append(
        (
            f"L{i}",
            c["inputs"],
            c["dtype"],
            c["weight_dtype"],
            c["fp32_dest_acc_en"],
            c["bias"],
            c["activation"],
            c["extras"],
        )
    )
for i, c in enumerate(FEATURE_CASES):
    cells.append(
        (
            f"F{i}",
            c["inputs"],
            c["dtype"],
            c["weight_dtype"],
            c["fp32_dest_acc_en"],
            c["bias"],
            c["activation"],
            c["extras"],
        )
    )
for i, inp in enumerate(INPUTS):
    for dt, wdt, acc, bias, act in [
        (ttnn.bfloat16, ttnn.bfloat16, True, "none", "none"),
        (ttnn.bfloat16, ttnn.bfloat4_b, True, "bias", "silu"),
        (ttnn.bfloat8_b, ttnn.bfloat8_b, False, "none", "swiglu"),
        (ttnn.float32, ttnn.bfloat16, True, "bias", "gelu"),
    ]:
        if act == "swiglu" and inp[1][-1] % 64:
            continue
        cells.append((f"I{i}", inp, dt, wdt, acc, bias, act, {"math_fidelity": ttnn.MathFidelity.HiFi4}))


def plan_of(cell):
    name, inp, dt, wdt, acc, bias, act, ex = cell
    a_shape, b_shape = list(inp[0]), list(inp[1])
    amc = L1 if ex.get("act_buffer") == "l1" else DR
    if len(inp) > 2:
        kp, ks = inp[2]
        a = [T(a_shape[:-1] + [kp], dt, amc), T(a_shape[:-1] + [ks], dt, amc)]
    else:
        a = T(a_shape, dt, amc)
    b = T(b_shape, wdt)
    row = T([1, b_shape[-1]], wdt) if bias == "bias" else None
    n = b_shape[-1] // 2 if act == "swiglu" else b_shape[-1]
    omc = L1 if ex.get("memory_config") == "l1" or (ex.get("memory_config") is None and amc == L1) else DR
    out = T((a_shape[:-1]) + [n], ex.get("output_dtype", dt), omc)
    epi = PD.make_epilogue(bias == "bias", act)
    g, grid, blk, _ = PD.plan(a, b, out, acc, dev, epi, row, ex.get("math_fidelity"))
    for t in ([*a] if isinstance(a, list) else [a]) + [b, out] + ([row] if row else []):
        t.deallocate()
    z = (
        ""
        if not grid.zones
        else " | ".join(
            f"z{zz.grid.grid_m}x{zz.grid.grid_n}:{zz.grid.core_m_tiles}x{zz.grid.core_n_tiles}" for zz in grid.zones
        )
    )
    return f"{grid.placement} {grid.grid_m}x{grid.grid_n} core {grid.core_m_tiles}x{grid.core_n_tiles} blk {blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} wr={blk.weight_resident} mode={PD.operand_mode(g, grid, blk)} split={PD.r1a_split(g, grid, blk)} xchg={g.xchg} {z}"


import sys

OLD = dict(SPLIT_TRAILING_OUTPUT=False)
NEW = dict(SPLIT_TRAILING_OUTPUT=True)


def with_(d, f):
    saved = {k: getattr(PD, k) for k in d}
    for k, v in d.items():
        setattr(PD, k, v)
    try:
        return f()
    finally:
        for k, v in saved.items():
            setattr(PD, k, v)


nd = 0
for cell in cells:
    o = with_(OLD, lambda: plan_of(cell))
    n_ = with_(NEW, lambda: plan_of(cell))
    if o != n_:
        nd += 1
        print("DIFF", cell[0], cell[1], cell[2], cell[3], cell[5], cell[6], "\n   old:", o, "\n   new:", n_)
print("PLANDIFF cells", len(cells), "diffs", nd)
ttnn.close_device(dev)
