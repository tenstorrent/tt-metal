#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_trig (vec_sin, vec_cos): the 2.0 kernel (compare/kernels/compute/vec_trig_llk2.cpp:
copy, vec_sin or vec_cos, pack) against its 1.0 twin (vec_trig.cpp: copy_tile, sin_tile_init / cos_tile_init,
sin_tile<DST_ACCUM_MODE> / cos_tile<DST_ACCUM_MODE>, pack_tile) on the same inputs, through compare.py op. Judged
bit-exact (the 2.0 SFPI arithmetic is 1.0's); the run's sfpu class (pcc 0.9999, max_rel 0.01, ulp 2, nonfinite 0)
is reported too. Negative controls must fail both.
Traced (evidence/op:llk2::vec_trig/apis_rows.json): the DiT's eltwise_sfpu kernels 8f512b2b (cos) and b5d241b3 (sin),
Float32 CBs, fp32 Dest, UnpackToDestFp32, math_approx_mode false, 1x1x1x128. The rest is the matrix (16-bit Dest, the
Default unpack through SrcA, bf16 data, LeftFaces, the pack thread, per-tile calls, APPROX on the 1.0 side).
Inputs: "angle" = uniform(-1000, 1000) (timestep x frequency arguments), "activation" = normal(0, 1), "huge" =
lognormal(0, 6) (positive, ~1e-8..1e8: arguments beyond the reduction's exact range), each with specials (+-0,
+-inf, +-max, denormals, NaN).

Usage: vec_trig_tests.py specs                    # (re)write compare/specs/vec_trig/*.json
       vec_trig_tests.py run OUT_DIR [CASE ...]   # every case (or the named ones); OUT_DIR/summary.txt, OUT_DIR/pt/
       vec_trig_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                  # side A of run A_DIR against side B of run B_DIR (same inputs)
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "vec_trig"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_trig.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_trig_llk2.cpp"
PREFIX = "vec_trig_"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm", "nan"]}
INPUTS = {
    "angle": {"dist": "uniform", "params": {"lo": -1000.0, "hi": 1000.0}},
    "activation": {"dist": "activation"},
    "huge": {"dist": "lognormal", "params": {"mu": 0.0, "sigma": 6.0}},
}
SHAPE = [1, 2, 64, 256]
TRACED_SHAPE = [1, 1, 32, 128]  # 1x1x1x128 in tiles: one tile row of 4
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}
COS = {"VEC_COS": "1"}
LEFT = {"VEC_LEFT_FACES": "1"}
PACK = {"VEC_PACK": "1"}


def case(name, fn, dtype, fp32_dest, inputs="angle", shape=SHAPE, approx=False, a=None, a_defines=None, b_defines=None):
    """fn = "sin" | "cos" on both sides (a_defines / b_defines may override; a value None drops a define)."""
    g = f"torch.{fn}(x0)"
    if (a_defines or {}).get("VEC_LEFT_FACES"):
        g = f"torch.where((torch.arange({shape[-1]}) % 32 < 16).reshape(1, 1, 1, {shape[-1]}), {g}, x0)"
    fn_defs = COS if fn == "cos" else {}
    a_defs = {**fn_defs, **(a_defines or {})}
    b_defs = {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **fn_defs, **(a_defines or {})}
    b_defs.update(b_defines or {})
    return name, {
        "name": f"{PREFIX}{name}",
        "pattern": "eltwise",
        "seed": 37,
        "cores": 2,
        "inputs": [{"shape": shape, "dtype": dtype, **INPUTS[inputs], "special": SPECIALS}],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest, "math_approx_mode": approx},
        "a": {"kernel": V1, **(a or {}), "defines": {k: v for k, v in a_defs.items() if v is not None}},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[dtype]},
            "defines": {k: v for k, v in b_defs.items() if v is not None},
        },
        "golden": g,
        "tolerance_class": "sfpu",
    }


CASES = dict(
    [
        # Traced: Float32 CBs, fp32 Dest, UnpackToDestFp32 (2.0 copy .straight, its default), APPROX off.
        case("sin_fp32_d32_straight", "sin", "float32", True, a=UTD),
        case("cos_fp32_d32_straight", "cos", "float32", True, a=UTD),
        case("sin_fp32_d32_straight_traced_shape", "sin", "float32", True, shape=TRACED_SHAPE, a=UTD),
        case("cos_fp32_d32_straight_traced_shape", "cos", "float32", True, shape=TRACED_SHAPE, a=UTD),
        case("sin_fp32_d32_straight_act", "sin", "float32", True, inputs="activation", a=UTD),
        case("cos_fp32_d32_straight_act", "cos", "float32", True, inputs="activation", a=UTD),
        case("sin_fp32_d32_straight_huge", "sin", "float32", True, inputs="huge", a=UTD),
        case("cos_fp32_d32_straight_huge", "cos", "float32", True, inputs="huge", a=UTD),
        # The matrix: Float32 through SrcA (1.0 Default unpack), bf16 data on either Dest, the 16-bit polynomial.
        case("sin_fp32_d32", "sin", "float32", True, b_defines=SRCA),
        case("cos_fp32_d32", "cos", "float32", True, b_defines=SRCA),
        case("sin_bf16_d32", "sin", "bfloat16", True),
        case("cos_bf16_d32", "cos", "bfloat16", True),
        case("sin_bf16_d16", "sin", "bfloat16", False),
        case("cos_bf16_d16", "cos", "bfloat16", False),
        case("sin_bf16_d16_act", "sin", "bfloat16", False, inputs="activation"),
        case("cos_bf16_d16_act", "cos", "bfloat16", False, inputs="activation"),
        # 1.0's APPROX does not change sin / cos: the same 2.0 call.
        case("sin_fp32_d32_straight_approx", "sin", "float32", True, approx=True, a=UTD),
        case("cos_bf16_d16_approx", "cos", "bfloat16", False, approx=True),
        # Region, thread and call form of the driver.
        case("sin_fp32_d32_left_faces", "sin", "float32", True, a=UTD, a_defines=LEFT),
        case("cos_bf16_d16_left_faces", "cos", "bfloat16", False, a_defines=LEFT),
        case("cos_fp32_d32_pack", "cos", "float32", True, a=UTD, b_defines=PACK),
        case("sin_bf16_d16_pack", "sin", "bfloat16", False, b_defines=PACK),
        case("cos_bf16_d32_per_tile", "cos", "bfloat16", True, b_defines={"VEC_PER_TILE": "1"}),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        case("neg_sin_vs_cos", "cos", "float32", True, a=UTD, b_defines={"VEC_COS": None}),
        case("neg_left_faces_missing", "cos", "bfloat16", False, a_defines=LEFT, b_defines={"VEC_LEFT_FACES": None}),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def _line(ok, name, extra, m, ms):
    return (
        f"{'OK ' if ok else 'BAD'} {name} {extra}pcc={m.get('pcc')} max_abs={m.get('max_abs')} max_rel={m.get('max_rel')} "
        f"ulp={m.get('ulp_max')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_mismatch')} "
        f"sfpu_bound={'pass' if ms else 'FAIL'}"
    )


def run(out_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    from cmp_metrics import verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        res = out_dir / f"{name}.json"
        with open(out_dir / f"{name}.log", "w") as f:
            rc = subprocess.call(
                cmp
                + ["--spec", str(SPECS / f"{name}.json"), "--tol", json.dumps(BIT), "--out", str(res)]
                + ["--save", str(out_dir / "pt")],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=root,
                env=os.environ.copy(),
            )
        m, ms = {}, False
        try:
            r = json.loads(res.read_text())
            m = (r.get("outputs") or [{}])[0].get("metrics", {})
            ms, _ = verdict(m, SFPU)
        except Exception:
            pass
        ok = rc == want and (ms != bool(want))
        bad += 0 if ok else 1
        line = _line(ok, name, f"rc={rc} want={want} ", m, ms)
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


def cross(out_dir: Path, a_dir: Path, b_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    import torch
    from cmp_metrics import compute_metrics, verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"{PREFIX}{name}.pt")
        pb = torch.load(b_dir / "pt" / f"{PREFIX}{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"], pb["b"])
        ok, _ = verdict(m, BIT)
        ms, _ = verdict(m, SFPU)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = _line(ok, name, f"same_inputs={same_in} ", m, ms)
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text(f"A: {a_dir}\nB: {b_dir}\n" + "\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 5 and sys.argv[1] == "cross":
        sys.exit(cross(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
