#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_typecast: the 2.0 kernel (compare/kernels/compute/vec_typecast_llk2.cpp: copy,
vec_typecast<{.to = out}>, pack) against its 1.0 twin (vec_typecast.cpp: copy_tile, typecast_tile<IN, OUT> after
typecast_tile_init, pack_tile) on the same inputs, through compare.py op. Judged bit-exact (the run's data_movement
class; 2.0 issues 1.0's SFPU sequences and constants); negative controls (neg_*) must fail it; probes (probe_*) are
reported only. Each positive case is also
checked against an exact torch golden from the saved tensors (golden_exact: bf16 nearest even, or the integer part
mod 256). Formats and modes are the traced ones (evidence/op:llk2::vec_typecast/apis_rows.json: fp32_dest_acc_en,
HiFi4, UnpackToDestFp32 on c_0 for Float32 -> Float16_b and Float16_b -> UInt8, Default for Float16_b -> Float32),
plus a few untraced forms marked "matrix".

Usage: vec_typecast_tests.py specs                    # (re)write compare/specs/vec_typecast/*.json
       vec_typecast_tests.py run OUT_DIR [CASE ...]   # every case (or the named ones); OUT_DIR/summary.txt, OUT_DIR/pt/
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "vec_typecast"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_typecast.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_typecast_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0, "uint8": 30}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SHAPE = [1, 2, 64, 256]
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm", "nan"]}

# Inputs. Weights at load (Float32 -> bf16): normal; ties: every low-half pattern 0x..80 of [1, 1.5) (the halfway
# 0x8000 with an even and an odd high half); small negatives with ties down to [-1, 0). UInt8: a wide range around
# [0, 256) (wraps, negatives, fractions), pixels in [0, 256), and huge magnitudes (exponents >= 31).
NORMAL = ("normal", {"mean": 0.0, "std": 100.0})
TIES = ("arange", {"start": 1.0, "step": 2.0**-16})
TIES_NEG = ("arange", {"start": -1.0, "step": 2.0**-15})
WIDE = ("uniform", {"lo": -600.0, "hi": 600.0})
PIXELS = ("uniform", {"lo": 0.0, "hi": 256.0})
HUGE = ("normal", {"mean": 0.0, "std": 1.0e10})

GOLDEN = {
    "bfloat16": "x0.to(torch.bfloat16)",
    "float32": "x0",
    "uint8": (
        "(torch.where(torch.isfinite(x0) & (x0.abs() < 2.0**31), x0, torch.zeros_like(x0)).trunc().to(torch.int64)"
        " & 255).to(torch.uint8)"
    ),
}

BF16_IN_FP32 = "x0.to(torch.bfloat16).float()"


def case(name, din, dout, dist, a=None, b_defines=None, special=True, to=None, golden=None):
    inp = {"shape": SHAPE, "dtype": din, "dist": dist[0], "params": dist[1]}
    if special:
        inp["special"] = SPECIALS
    return name, {
        "name": f"vec_typecast_{name}",
        "pattern": "eltwise",
        "seed": 37,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dout},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": True},
        "a": {
            "kernel": V1,
            **(a or {}),
            "named_compile_args": {"in_dtype": FMT[din], "out_dtype": FMT[to or dout]},
        },
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[din], "out_format": FMT[dout]},
            "defines": {"LLK2_DEST_FP32": "1", **({"TC_TO": str(FMT[to])} if to else {}), **(b_defines or {})},
        },
        "golden": golden or GOLDEN[dout],
        "tolerance_class": "data_movement",
    }


PACK = {"VEC_PACK": "1"}
PER_TILE = {"VEC_PER_TILE": "1"}
SRCA = {"COPY_VIA_SRCA": "1"}

CASES = dict(
    [
        # Traced. Weight conversion at load: Float32 CB unpacked straight to Dest, rounded to bf16 on the SFPU.
        case("fp32_to_bf16", "float32", "bfloat16", NORMAL, a=UTD),
        case("fp32_to_bf16_ties", "float32", "bfloat16", TIES, a=UTD, special=False),
        case("fp32_to_bf16_ties_neg", "float32", "bfloat16", TIES_NEG, a=UTD, special=False),
        # Float16_b -> Float32: no SFPU work on either side (Default unpack through SrcA).
        case("bf16_to_fp32", "bfloat16", "float32", NORMAL),
        # Float16_b -> UInt8 (UnpackToDestFp32 on c_0 as traced; a bf16 still goes through SrcA).
        case("bf16_to_uint8", "bfloat16", "uint8", WIDE, a=UTD),
        case("bf16_to_uint8_pixels", "bfloat16", "uint8", PIXELS, a=UTD),
        case("bf16_to_uint8_huge", "bfloat16", "uint8", HUGE, a=UTD),
        # Matrix (untraced forms the op accepts).
        case("fp32_to_uint8", "float32", "uint8", WIDE, a=UTD),
        case("fp32_to_bf16_srca", "float32", "bfloat16", NORMAL, b_defines=SRCA),
        case("fp32_to_bf16_pack", "float32", "bfloat16", NORMAL, a=UTD, b_defines=PACK),
        case("bf16_to_uint8_pack", "bfloat16", "uint8", WIDE, a=UTD, b_defines=PACK),
        case("fp32_to_bf16_per_tile", "float32", "bfloat16", TIES_NEG, a=UTD, b_defines=PER_TILE, special=False),
        case("bf16_to_uint8_per_tile", "bfloat16", "uint8", WIDE, a=UTD, b_defines=PER_TILE),
        # The Dest words themselves: typecast to Float16_b, then pack as Float32 (both sides), so the packer's own
        # Float32 -> Float16_b conversion cannot hide what the SFPU wrote (bf16 nearest even, low half 0).
        case("fp32_to_bf16_dest_bits", "float32", "float32", NORMAL, a=UTD, to="bfloat16", golden=BF16_IN_FP32),
        case(
            "fp32_to_bf16_dest_bits_ties",
            "float32",
            "float32",
            TIES,
            a=UTD,
            to="bfloat16",
            golden=BF16_IN_FP32,
            special=False,
        ),
        # Probe (reported, not judged): 2.0 without the SFPU rounding, the packer converting Float32 -> Float16_b.
        case("probe_fp32_to_bf16_packer_only", "float32", "bfloat16", NORMAL, a=UTD, b_defines={"NEG_SKIP": "1"}),
        # Negative controls: each must fail bit-exact.
        case(
            "neg_fp32_to_bf16_dest_bits_skipped",
            "float32",
            "float32",
            NORMAL,
            a=UTD,
            to="bfloat16",
            golden=BF16_IN_FP32,
            b_defines={"NEG_SKIP": "1"},
        ),
        case("neg_fp32_to_bf16_doubled", "float32", "bfloat16", NORMAL, a=UTD, b_defines={"NEG_DOUBLE": "1"}),
        case("neg_bf16_to_uint8_doubled", "bfloat16", "uint8", WIDE, a=UTD, b_defines={"NEG_DOUBLE": "1"}),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def golden_exact(pt: Path, expr: str) -> str:
    """Whether side A (1.0) equals the exact torch golden, bit for bit (NaN anywhere counts as equal)."""
    import torch

    d = torch.load(pt)
    a = d["a"]
    g = eval(expr, {"torch": torch}, {"x0": d["inputs"][0].float()})
    g = g.reshape(a.shape) if g.numel() == a.numel() else g[..., : a.shape[-2], : a.shape[-1]]
    if a.dtype == torch.bfloat16 or a.dtype == torch.float32:
        nan = torch.isnan(a.float()) & torch.isnan(g.float())
        same = (a.float() == g.float()) | nan
        # +0 and -0 compare equal as floats: compare signs too.
        same &= (torch.signbit(a.float()) == torch.signbit(g.float())) | nan
    else:
        same = a.to(torch.int64) == g.to(torch.int64)
    bad = int((~same).sum())
    return "yes" if bad == 0 else f"no({bad} differ)"


def run(out_dir: Path, names: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        probe = name.startswith("probe_")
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
        m, gx = {}, "-"
        try:
            r = json.loads(res.read_text())
            m = (r.get("outputs") or [{}])[0].get("metrics", {})
        except Exception:
            pass
        if not want and rc == 0:
            try:
                gx = golden_exact(out_dir / "pt" / f"vec_typecast_{name}.pt", CASES[name]["golden"])
            except Exception as e:  # noqa: BLE001
                gx = f"error({e})"
        ok = rc == want
        bad += 0 if ok or probe else 1
        line = (
            f"{'-- ' if probe else 'OK ' if ok else 'BAD'} {name} rc={rc} want={want} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} ulp={m.get('ulp_max')} bit_exact={m.get('bit_exact')} "
            f"nonfinite_mismatch={m.get('nonfinite_mismatch')} golden_exact={gx}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
