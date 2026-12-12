#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_reduce: the 2.0 kernel (compare/kernels/compute/vec_reduce_llk2.cpp: copy,
vec_reduce, pack) against its 1.0 twin (vec_reduce.cpp: copy_tile, sfpu_reduce_init + sfpu_reduce<MAX|SUM, fmt,
REDUCE_ROW> per tile, pack_tile) on the same inputs, through compare.py op. The whole tile is compared (column 0 holds
the row results; the rest is what 1.0 leaves there). Judged bit-exact (2.0 issues 1.0's SFPU sequence); the run's sfpu
class (pcc 0.9999, max_rel 0.01, ulp 2, nonfinite 0) is reported too. Negative controls must fail both. Formats and
modes are the traced ones (evidence/op:llk2::vec_reduce/apis_rows.json), plus untraced ones marked "matrix".
Each positive result also gets a torch golden check of column 0 (both sides against the row max / sum of the input).

Usage: vec_reduce_tests.py specs                    # (re)write compare/specs/vec_reduce/*.json
       vec_reduce_tests.py run OUT_DIR [CASE ...]   # every case (or the named ones); OUT_DIR/summary.txt, OUT_DIR/pt/
       vec_reduce_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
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
SPECS = HERE / "compare" / "specs" / "vec_reduce"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_reduce.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_reduce_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm"]}
SPECIALS_NAN = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm", "nan"]}
SHAPE = [1, 2, 64, 256]
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}
SUM = {"REDUCE_SUM": "1"}
FP16B = {"REDUCE_FP16B": "1"}
PER_TILE = {"VEC_PER_TILE": "1"}
INIT_PER_TILE = {"REDUCE_INIT_PER_TILE": "1"}

# Inputs. SDPA's QK scores (the max before scaling: large magnitudes); softmax's x (max) and exps (sum, in [0, 1]);
# a wide signed range for the sum (cancellation: the add order shows in the low bits).
SCORES = ("normal", {"mean": 0.0, "std": 30.0})
LOGITS = ("logits", {})
EXPS = ("uniform", {"lo": 0.0, "hi": 1.0})
WIDE = ("uniform", {"lo": -1.0e4, "hi": 1.0e4})


def case(name, dtype, fp32_dest, dist, a=None, defines=None, b_defines=None, a_defines=None, special=SPECIALS):
    inp = {"shape": SHAPE, "dtype": dtype, "dist": dist[0], "params": dist[1], "special": special}
    both = defines or {}
    return name, {
        "name": f"vec_reduce_{name}",
        "pattern": "eltwise",
        "seed": 37,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "defines": {**both, **(a_defines or {})}},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[dtype]},
            "defines": {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **both, **(b_defines or {})},
        },
        "tolerance_class": "sfpu",
    }


CASES = dict(
    [
        # Traced. SDPA 14e23a4c's reduce_max_row_fp32 (SDPA_EXACT_FP32_ROW_MAX): Float32 cb_qk_im, fp32 Dest, 1.0
        # Default unpack (through SrcA), the init before every one-tile reduce.
        case("max_fp32_d32_srca", "float32", True, SCORES, defines={**INIT_PER_TILE, **PER_TILE}, b_defines=SRCA),
        # Softmax e91694fd (text encoder, FP32_SFPU_PRE_EXP / POST_EXP): Float32 CBs unpacked to Dest as fp32, the
        # reduce helper's Accurate fp32 path: row max of x, row sum of the exps.
        case("max_fp32_d32", "float32", True, LOGITS, a=UTD),
        case("sum_fp32_d32", "float32", True, EXPS, a=UTD, defines=SUM),
        # Matrix (untraced: other inputs, formats, Dest modes, one call per tile).
        case("max_fp32_d32_per_tile", "float32", True, SCORES, a=UTD, defines=PER_TILE),
        case("sum_fp32_d32_per_tile", "float32", True, EXPS, a=UTD, defines={**SUM, **PER_TILE}),
        case("sum_fp32_d32_wide", "float32", True, WIDE, a=UTD, defines=SUM),
        case("sum_fp32_d32_srca", "float32", True, WIDE, defines=SUM, b_defines=SRCA),
        case("max_fp32_d32_nan", "float32", True, LOGITS, a=UTD, special=SPECIALS_NAN),
        case("sum_fp32_d32_nan", "float32", True, EXPS, a=UTD, defines=SUM, special=SPECIALS_NAN),
        case("max_bf16_d32", "bfloat16", True, SCORES),
        case("sum_bf16_d32", "bfloat16", True, WIDE, defines=SUM),
        case("max_bf16_d16", "bfloat16", False, SCORES, defines=FP16B),
        case("sum_bf16_d16", "bfloat16", False, WIDE, defines={**SUM, **FP16B}),
        # Negative controls: each must fail bit-exact and the sfpu bound.
        case("neg_sum_vs_max", "float32", True, LOGITS, a=UTD, b_defines=SUM),
        case("neg_no_reduce", "float32", True, LOGITS, a=UTD, b_defines={"NO_REDUCE": "1"}),
        # the Src path's Tf32 (19 bits) against 1.0 straight to Dest: why the op exists
        case("neg_srca_tf32", "float32", True, SCORES, a=UTD, b_defines=SRCA),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def golden_check(pt: Path, name: str):
    """Column 0 of each tile row of both sides against torch's row max / sum (float64) of the input. Rows whose 32
    inputs are all finite and below 1e30 in magnitude (no specials): max |x - g| and max |x - g| / |g| over them."""
    import torch

    d = torch.load(pt)
    x = d["inputs"][0].double()
    t = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    kind_sum = CASES[name]["a"]["defines"].get("REDUCE_SUM") == "1"
    g = t.sum(-1) if kind_sum else t.amax(-1)
    clean = (torch.isfinite(t) & (t.abs() < 1e30)).all(-1)
    out = {"rows": int(clean.sum()), "of": int(clean.numel())}
    for side in ("a", "b"):
        col0 = d[side].double()[..., 0::32][clean]
        err = (col0 - g[clean]).abs()
        rel = err / g[clean].abs().clamp_min(1e-30)
        out[side] = {"max_abs": float(err.max()), "max_rel": float(rel.max())}
    return out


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
    lines, bad, goldens = [], 0, {}
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        res = out_dir / f"{name}.json"
        log = out_dir / f"{name}.log"
        with open(log, "w") as f:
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
        if not want:
            try:
                goldens[name] = golden_check(out_dir / "pt" / f"vec_reduce_{name}.pt", name)
                ga, gb = goldens[name]["a"], goldens[name]["b"]
                line += f" golden_col0({goldens[name]['rows']} rows): a max_rel={ga['max_rel']:.3g} b max_rel={gb['max_rel']:.3g}"
            except Exception as e:  # informational
                line += f" golden_col0: error {e}"
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    (out_dir / "goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
    return 1 if bad else 0


def cross(out_dir: Path, a_dir: Path, b_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    import torch
    from cmp_metrics import compute_metrics, verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"vec_reduce_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_reduce_{name}.pt")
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
