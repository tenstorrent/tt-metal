import ttnn, itertools
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD
from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES, INPUTS

device = ttnn.open_device(device_id=0)
DR = ttnn.DRAM_MEMORY_CONFIG


def T(shape, dt):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, ttnn.TILE_LAYOUT, device, DR)


def plans(a_shape, b_shape, adt, bdt, acc, epi, fid, bias, segs=None):
    if segs:
        a = [T(list(a_shape[:-1]) + [segs[0]], adt), T(list(a_shape[:-1]) + [segs[1]], adt)]
    else:
        a = T(a_shape, adt)
    b = T(b_shape, bdt)
    n = b_shape[-1]
    sw = "swiglu" in epi
    out = T(list(a_shape[:-1]) + [n // 2 if sw else n], adt if adt != ttnn.float32 or acc else ttnn.bfloat16)
    row = T([1, n], bdt) if bias else None
    res = []
    for flag in [False, True]:
        PD.R1E_EXACT_PRICE = flag
        try:
            g, grid, blk, _ = PD.plan(a, b, out, acc, device, epi, row, fid)
            res.append((grid, blk))
        except Exception as e:
            res.append(str(e)[:60])
    PD.R1E_EXACT_PRICE = True
    return res


n = 0
ch = 0
cases = []
for c in LOOSE_CASES:
    ep = c["extras"]
    cases.append(
        (
            c["inputs"][0],
            c["inputs"][1],
            c["dtype"],
            c["weight_dtype"],
            c["fp32_dest_acc_en"],
            PD.make_epilogue(c["bias"] == "bias", c["activation"]),
            ep["math_fidelity"],
            c["bias"] == "bias",
            c["inputs"][2] if len(c["inputs"]) > 2 else None,
        )
    )
DT = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32]
for inp in INPUTS:
    for adt, bdt, acc in itertools.product(DT, DT, [True, False]):
        if adt == ttnn.float32 and not acc:
            continue
        for bias, act in [(False, "none"), (True, "none"), (True, "swiglu")]:
            if act == "swiglu" and inp[1][-1] % 64:
                continue
            cases.append(
                (
                    inp[0],
                    inp[1],
                    adt,
                    bdt,
                    acc,
                    PD.make_epilogue(bias, act),
                    ttnn.MathFidelity.HiFi4,
                    bias,
                    inp[2] if len(inp) > 2 else None,
                )
            )
# the fp32-B variants of the LOOSE cases
for c in LOOSE_CASES:
    for acc in [True, False]:
        cases.append(
            (
                c["inputs"][0],
                c["inputs"][1],
                ttnn.bfloat16,
                ttnn.float32,
                acc,
                PD.make_epilogue(c["bias"] == "bias", c["activation"]),
                c["extras"]["math_fidelity"],
                c["bias"] == "bias",
                c["inputs"][2] if len(c["inputs"]) > 2 else None,
            )
        )
for cs in cases:
    r = plans(*cs)
    n += 1
    if r[0] != r[1]:
        ch += 1
        print("R CHANGED", cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], "\nR   old", r[0], "\nR   new", r[1])
print("R total", n, "changed", ch)
ttnn.close_device(device)
