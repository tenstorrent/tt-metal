#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::vec_welford op: the 2.0 kernel (compare/kernels/compute/vec_welford_llk2.cpp: copy
with transpose, vec_welford per tile or per block, vec_welford_finalize, pack) against its 1.0 twin (vec_welford.cpp:
the DiT layernorm's PRE phase, transpose_tile + welford_update + welford_finalize_to_row) on the same inputs, through
compare.py op (pattern row_stats). Judged bit-exact (the 2.0 SFPU sequence is 1.0's instruction for instruction); the
run's sfpu class (pcc 0.9999, max_rel 0.01, ulp 2) is the acceptance bound and is reported too. Negative controls must
fail. Formats and modes are the traced ones (evidence/op:llk2::vec_welford/apis_rows.json): bf16 input, fp32 Dest,
HiFi4, Default unpack, a Float32 reciprocal table, Float32 outputs, W = 2560 (DiT layernorm width).
The finalize writes rows 0..3 of faces 0 and 1 of its two tiles (pattern_args valid_rows 4): the rest of those tiles
is whatever Dest held, on either side.

Usage: vec_welford_tests.py specs                    # (re)write compare/specs/vec_welford/*.json
       vec_welford_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt,
                                                     # tensors in OUT_DIR/pt/
       vec_welford_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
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
SPECS = HERE / "compare" / "specs" / "vec_welford"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_welford.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_welford_llk2.cpp"
PREFIX = "vec_welford_"
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
LUT_WORDS = 3072  # three Float32 tiles: covers the 2560 samples of the traced row plus a start offset


def _golden(transpose: bool) -> str:
    """Row 0 of the mean tile and of the variance tile per tile row (rows 1..3 zero); start0 = 0, no restore."""
    if transpose:
        m, v = "x0.mean(-1)", "x0.var(-1, unbiased=False)"
    else:
        g = "x0.reshape(*x0.shape[:-2], -1, 32, x0.shape[-1] // 32, 32)"
        m, v = f"{g}.mean((-3, -2))", f"{g}.var((-3, -2), unbiased=False)"
    pad = "torch.nn.functional.pad({}.reshape(*x0.shape[:-2], -1, 1, 32), (0, 0, 0, 31)).reshape(*x0.shape[:-1], 32)"
    return f"torch.cat([{pad.format(m)}, {pad.format(v)}], -1)"


def case(
    name,
    w=2560,
    h=128,
    lut=True,
    transpose=True,
    block=1,
    restore=False,
    save=False,
    start0=0,
    special=None,
    b_args=None,
    b_defines=None,
):
    inputs = [
        {"shape": [1, 1, h, w], "dtype": "bfloat16", "dist": "activation", **({"special": special} if special else {})}
    ]
    defs = {}
    if lut:
        inputs.append({"shape": [1, 1, 32, LUT_WORDS // 32], "dtype": "float32", "dist": "recip_table"})
        defs["WELFORD_LUT"] = "1"
    if not transpose:
        defs["WELFORD_NO_TRANSPOSE"] = "1"
    if restore:
        # A starting state (mean tile, M2 tile): any Float32 values; both sides copy it into Dest through SrcA.
        inputs.append({"shape": [1, 1, 32, 64], "dtype": "float32", "dist": "positive"})
        defs["WELFORD_RESTORE"] = "1"
    if save:
        defs["WELFORD_SAVE_STATE"] = "1"
    named = {"start0": start0, **({"lut_words": LUT_WORDS} if lut else {})}
    golden = _golden(transpose) if not (restore or save or start0) else None
    spec = {
        "name": PREFIX + name,
        "pattern": "row_stats",
        "pattern_args": {"out_tiles": 2, "valid_rows": 32 if save else 4},
        "seed": 31,
        "cores": 2,
        "inputs": inputs,
        "output": {"dtype": "float32"},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": True},
        "a": {"kernel": V1, "named_compile_args": named, "defines": defs},
        "b": {
            "kernel": V2,
            "named_compile_args": {
                **named,
                "in0_format": 5,
                "out_format": 0,
                "block": block,
                "start_skew": 0,
                "count_skew": 0,
                **(b_args or {}),
            },
            "defines": {**defs, "LLK2_DEST_FP32": "1", **(b_defines or {})},
        },
        "tolerance_class": "sfpu",
    }
    if golden:
        spec["golden"] = golden
    return name, spec


SPECIALS = {"fraction": 0.0002, "values": ["zero", "-zero", "denorm", "inf"]}
CASES = dict(
    [
        # The DiT layernorm's PRE phase as traced: 80 tiles per row, transposed, reciprocals from the table.
        case("lut_t_w2560"),
        # Two tiles per vec_welford call (the 2.0 call takes a block; 1.0 calls per tile).
        case("lut_t_w2560_block2", block=2),
        # Reciprocals by division (welford_update<0>), no transpose (copy_tile), and both.
        case("div_t_w2560", lut=False),
        case("lut_plain_w2560", transpose=False),
        case("div_plain_w512", w=512, lut=False, transpose=False),
        # A starting state from L1 (welford_restore_state) at sample offset 64; then the saved state (no finalize).
        case("lut_t_restore_w1024", w=1024, restore=True, start0=64),
        case("lut_t_save_w1024", w=1024, restore=True, save=True, start0=64),
        case("div_plain_restore_save_w512", w=512, lut=False, transpose=False, restore=True, save=True, start0=96),
        # Special values in the input (zeros, denormals, a few infinities: those rows go non-finite on both sides).
        case("lut_t_specials_w2560", special=SPECIALS),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        case("neg_start_skew", w=512, b_args={"start_skew": 1}),
        case("neg_count_skew", w=512, b_args={"count_skew": 1}),
        case("neg_no_accumulate", w=512, b_defines={"WELFORD_NO_ACCUMULATE": "1"}),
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
