#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_exp: the 2.0 kernel (compare/kernels/compute/vec_exp_llk2.cpp: copy, vec_exp, pack)
against its 1.0 twin (vec_exp.cpp: copy_tile, exp_tile / exp_packthread_tile / SDPA's exp_tile_first_column after
their inits, pack_tile) on the same inputs, through compare.py op. Judged bit-exact (2.0 issues 1.0's SFPU sequence
and constants); the run's sfpu class (pcc 0.9999, max_rel 0.01, ulp 2, nonfinite 0) is reported too. Negative
controls must fail both. Formats, modes, scales and threads are the traced ones (evidence/op:llk2::vec_exp/
apis_rows.json), plus a few untraced forms marked "matrix".

Usage: vec_exp_tests.py specs                    # (re)write compare/specs/vec_exp/*.json
       vec_exp_tests.py run OUT_DIR [CASE ...]   # every case (or the named ones); OUT_DIR/summary.txt, OUT_DIR/pt/
       vec_exp_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                 # side A of run A_DIR against side B of run B_DIR (same inputs)
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...: the Fast form runs its plain sequence there, both sides,
DISABLE_SFPLOADMACRO) or on the board (bin/regen board run ...: the SFPLOADMACRO sequence).
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "vec_exp"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_exp.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_exp_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm"]}
SHAPE = [1, 2, 64, 256]
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}
PACK = {"VEC_PACK": "1"}

# Traced scales (FP32 bits): ring/joint SDPA 1/sqrt(128) (exp_packthread_tile_init<true, 1035273459>, first column
# scale_bf16 15797 = 0x3DB5); SDPA 14e23a4c's first column scale_bf16 15697 = 0x3D51 (its FP32 scale's high half).
S128 = 0x3DB504F3
S_3D51 = 0x3D5105EC  # a scale whose high half is 0x3D51 (0.0510)
ONE = 0x3F800000

# Inputs: the whole range of each form (overflow, underflow, the fast form's region below -88 / s) plus specials.
WIDE = ("uniform", {"lo": -100.0, "hi": 100.0})  # exact: e^x over- and underflows
SDPA_FAST = ("uniform", {"lo": -1100.0, "hi": 10.0})  # s x in [-97, 0.9]: SDPA's x - max <= 0, and past both ends
SDPA_STATS = ("uniform", {"lo": -300.0, "hi": 10.0})  # (m_prev - m) in the first column


def f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bf16(bits: int) -> float:
    return f32(bits & 0xFFFF0000)


FORMS = {
    # name: (defines, golden(s))
    "exact": ({"EXP_EXACT": "1"}, lambda s, sc: f"torch.exp(x0 * {bf16(s) if sc else 1.0!r})"),
    "fast": ({"EXP_FAST": "1"}, lambda s, sc: f"torch.exp(x0 * {f32(s)!r})"),
    "fast_pack": ({"EXP_FAST_PACK": "1"}, lambda s, sc: f"torch.exp(x0 * {f32(s)!r})"),
    "first_column": (
        {"EXP_FIRST_COLUMN": "1"},
        lambda s, sc: (
            "torch.where(((torch.arange(256) % 32 < 16) & (torch.arange(256) % 2 == 0)).reshape(1, 1, 1, 256), "
            f"torch.exp(x0 * {bf16(s)!r}), x0)"
        ),
    ),
}


def case(name, form, dtype, fp32_dest, s=ONE, dist=WIDE, a=None, defines=None, b_defines=None, b_form=None, b_s=None):
    defs, golden = FORMS[form]
    b_defs, _ = FORMS[b_form or form]
    scale_en = (defines or {}).get("EXP_SCALE_EN") == "1"
    inp = {"shape": SHAPE, "dtype": dtype, "dist": dist[0], "params": dist[1], "special": SPECIALS}
    both = defines or {}
    return name, {
        "name": f"vec_exp_{name}",
        "pattern": "eltwise",
        "seed": 29,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "named_compile_args": {"s": s}, "defines": {**defs, **both}},
        "b": {
            "kernel": V2,
            "named_compile_args": {
                "in0_format": FMT[dtype],
                "out_format": FMT[dtype],
                "s": s if b_s is None else b_s,
            },
            "defines": {**b_defs, "LLK2_DEST_FP32": "1" if fp32_dest else "0", **both, **(b_defines or {})},
        },
        "golden": golden(s, scale_en or form != "exact"),
        "tolerance_class": "sfpu",
    }


WHOLE = {"EXP_ITER": "32", "EXP_VMODE": "0"}  # SDPA: 32 iterations, VectorMode::None
RC8 = {"EXP_ITER": "8", "EXP_VMODE": "4"}  # softmax: 8 iterations, VectorMode::RC
C8 = {"EXP_ITER": "8", "EXP_VMODE": "2", "EXP_LEFT_FACES": "1"}
SCALED = {"EXP_SCALE_EN": "1"}
ON_PACK = {"EXP_ON_PACK": "1"}
PER_TILE = {"VEC_PER_TILE": "1"}

CASES = dict(
    [
        # Traced. SDPA 14e23a4c's sub_exp_block_bcast_cols_inplace: exact exp, fp32 Dest, the whole tile.
        case("exact_bf16_d32", "exact", "bfloat16", True, defines=WHOLE),
        # softmax (text encoder): Float32 CBs unpacked to Dest as fp32, exact exp, 8 iterations per face.
        case("exact_fp32_d32_rc8", "exact", "float32", True, a=UTD, defines=RC8),
        # ring / joint SDPA's P = exp(s (S - max)) on the pack thread, fast, no clamp, 16-bit Dest; and on math.
        case("fast_bf16_d16_pack", "fast_pack", "bfloat16", False, s=S128, dist=SDPA_FAST),
        case("fast_bf16_d16", "fast", "bfloat16", False, s=S128, dist=SDPA_FAST),
        # SDPA's first column (row statistics): ring / joint on pack, 16-bit Dest, degree 2; 14e23a4c on math with
        # fp32 Dest (Float32 statistics, 1.0 Default unpack through SrcA), degree 4. Per tile, as SDPA calls it.
        case(
            "first_column_bf16_d16_pack",
            "first_column",
            "bfloat16",
            False,
            s=S128,
            dist=SDPA_STATS,
            defines={**ON_PACK, **PER_TILE},
        ),
        case("first_column_fp32_d32", "first_column", "float32", True, s=S_3D51, dist=SDPA_STATS, b_defines=SRCA),
        # Matrix (untraced forms the op accepts).
        case("exact_bf16_d16", "exact", "bfloat16", False, defines=WHOLE),
        case("exact_bf16_d16_scaled_rc8", "exact", "bfloat16", False, s=S128, defines={**RC8, **SCALED}),
        case("exact_fp32_d32_scaled_rc8", "exact", "float32", True, s=S128, a=UTD, defines={**RC8, **SCALED}),
        case("exact_fp32_d32_left_faces", "exact", "float32", True, a=UTD, defines=C8),
        case("exact_bf16_d32_pack", "exact", "bfloat16", True, defines=WHOLE, b_defines=PACK),
        case("first_column_bf16_d16", "first_column", "bfloat16", False, s=S128, dist=SDPA_STATS),
        # Negative controls: each must fail bit-exact and the sfpu bound.
        case("neg_fast_scale", "fast_pack", "bfloat16", False, s=S128, dist=SDPA_FAST, b_s=0x3E000000),
        case("neg_exact_vs_fast", "exact", "bfloat16", False, s=ONE, defines=WHOLE, b_form="fast"),
        case(
            "neg_first_column_vs_left_faces",
            "first_column",
            "bfloat16",
            False,
            s=S128,
            dist=SDPA_STATS,
            b_form="exact",
            b_defines={**SCALED, "EXP_LEFT_FACES": "1"},
        ),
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
        f"ulp={m.get('ulp_max')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))} "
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
        pa = torch.load(a_dir / "pt" / f"vec_exp_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_exp_{name}.pt")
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
