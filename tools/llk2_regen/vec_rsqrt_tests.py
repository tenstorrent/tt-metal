#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_rsqrt: the 2.0 kernel (compare/kernels/compute/vec_rsqrt_llk2.cpp: copy, vec_rsqrt,
pack) against its 1.0 twin (vec_rsqrt.cpp: copy_tile, rsqrt_tile_init, rsqrt_tile<Default, DST_ACCUM_MODE, 8>,
pack_tile) on the same inputs, through compare.py op. Judged bit-exact (the 2.0 SFPI arithmetic is 1.0's); the run's
sfpu class (pcc 0.9999, max_rel 0.01, ulp 2, nonfinite 0) is reported too. Negative controls must fail both.
Traced modes (evidence/op:llk2::vec_rsqrt/apis_rows.json): APPROX off with an fp32 Dest (DiT norms, Float32 CBs;
layernorm, bf16 data), APPROX on with a 16-bit Dest (layer_norm f576afb0, bf16). The other two pairs are the matrix.
Inputs: "norm" = lognormal over ~1e-6..1e5 (a variance plus epsilon) with specials (+-0, +-inf, +-max, denormals,
NaN); "activation" = normal(0, 1) (half negative: the NaN edge) with the same specials.

Usage: vec_rsqrt_tests.py specs                    # (re)write compare/specs/vec_rsqrt/*.json
       vec_rsqrt_tests.py run OUT_DIR [CASE ...]   # every case (or the named ones); OUT_DIR/summary.txt, OUT_DIR/pt/
       vec_rsqrt_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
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
SPECS = HERE / "compare" / "specs" / "vec_rsqrt"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_rsqrt.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_rsqrt_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm", "nan"]}
INPUTS = {
    "norm": {"dist": "lognormal", "params": {"mu": -2.0, "sigma": 4.0}},
    "activation": {"dist": "activation"},
}
SHAPE = [1, 2, 64, 256]
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}
FAST = {"VEC_FAST": "1"}
LEFT = {"VEC_LEFT_FACES": "1"}
PACK = {"VEC_PACK": "1"}


def case(name, dtype, fp32_dest, approx, inputs="norm", a=None, a_defines=None, b_defines=None):
    """1.0 with math_approx_mode = approx; 2.0 with .form = Fast when approx (b_defines may override, None drops)."""
    g = "torch.rsqrt(x0)"
    if (a_defines or {}).get("VEC_LEFT_FACES"):
        g = f"torch.where((torch.arange(256) % 32 < 16).reshape(1, 1, 1, 256), {g}, x0)"
    b_defs = {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **(FAST if approx else {}), **(a_defines or {})}
    b_defs.update(b_defines or {})
    return name, {
        "name": f"vec_rsqrt_{name}",
        "pattern": "eltwise",
        "seed": 31,
        "cores": 2,
        "inputs": [{"shape": SHAPE, "dtype": dtype, **INPUTS[inputs], "special": SPECIALS}],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest, "math_approx_mode": approx},
        "a": {"kernel": V1, **(a or {}), "defines": dict(a_defines or {})},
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
        # Traced: APPROX off, fp32 Dest. DiT rmsnorm/layernorm and layernorm_large_tensor (Float32 CBs, Default unpack:
        # through SrcA as Tf32, so .straight = false); the layernorms with bf16 data.
        case("fp32_d32", "float32", True, False, b_defines=SRCA),
        case("bf16_d32", "bfloat16", True, False),
        # Traced: APPROX on, 16-bit Dest (layer_norm f576afb0).
        case("bf16_d16_fast", "bfloat16", False, True),
        # The matrix: the other form per Dest mode, and Float32 straight to Dest.
        case("bf16_d16", "bfloat16", False, False),
        case("fp32_d32_fast", "float32", True, True, b_defines=SRCA),
        case("bf16_d32_fast", "bfloat16", True, True),
        case("fp32_d32_straight", "float32", True, False, a=UTD),
        # Negative inputs (the NaN edge), each form and Dest mode.
        case("fp32_d32_act", "float32", True, False, inputs="activation", b_defines=SRCA),
        case("bf16_d16_fast_act", "bfloat16", False, True, inputs="activation"),
        case("bf16_d16_act", "bfloat16", False, False, inputs="activation"),
        # Region, thread and call form of the driver.
        case("bf16_d16_fast_left_faces", "bfloat16", False, True, a_defines=LEFT),
        case("fp32_d32_pack", "float32", True, False, b_defines={**SRCA, **PACK}),
        case("bf16_d32_per_tile", "bfloat16", True, False, b_defines={"VEC_PER_TILE": "1"}),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        case("neg_fast_vs_exact", "float32", True, False, b_defines={**SRCA, **FAST}),
        case("neg_left_faces_missing", "bfloat16", False, True, a_defines=LEFT, b_defines={"VEC_LEFT_FACES": None}),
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
        pa = torch.load(a_dir / "pt" / f"vec_rsqrt_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_rsqrt_{name}.pt")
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
