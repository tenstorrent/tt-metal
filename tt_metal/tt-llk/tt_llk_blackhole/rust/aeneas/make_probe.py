#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Writes probe/src/sfpu.rs: two kernels of ../src/sfpu (abs and fmod) and what they use of sfpu/mod.rs, with the
thread passed along instead of reached as a global.

The text is the kernels' own. What changes, and nothing else:

- `tti!(X)` becomes `tti!(thread, X)`, `push(X)` becomes `push(thread, X)`, and each function that issues an
  instruction takes `thread: &mut Thread` first;
- the SrcB format is read from the thread (`thread.srcb_format`) instead of from a static;
- `0..16` becomes `0..16u32`: an untyped range is over `i32`, and Aeneas's Lean library has statements about ranges
  over the unsigned integers only;
- the attributes that only matter to the code generator (`#[inline(..)]`) go.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFPU = HERE.parent / "src" / "sfpu"

HEADER = """// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Two SFPU kernels of ../../src/sfpu and what they use of sfpu/mod.rs and kernels/math_common.rs, written from
//! those files by ../make_probe.py: the text is theirs, with the thread passed along (`thread: &mut Thread`,
//! `tti!(thread, ..)`, `push(thread, ..)`) and the SrcB format read from it. Do not edit: run the script.
use crate::hw::{Thread, push};
use crate::isa::*;
use crate::isa_llk::*;

/// helpers/addr_mod.rs: the address modifier the SFPU's loads and stores use, which moves no counter.
pub const ADDR_MOD_HOLD: u32 = 7;

/// helpers/defs.rs `format`: the data formats abs branches on.
pub mod format {
    pub const FLOAT16_B: u32 = 5;
    pub const BFP8_B: u32 = 6;
    pub const BFP4_B: u32 = 7;
    pub const BFP2_B: u32 = 15;
}

/// The row counters of SrcA, SrcB and Dst, and the fidelity phase, to zero (kernels/math_common.rs).
pub fn reset_counters(thread: &mut Thread) {
    tti!(
        thread,
        SetRwc { flip: FLIP_NONE, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_SRCA | RWC_SRCB | RWC_DST | RWC_FIDELITY }
    );
}

"""


def between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def threaded(text: str, edits) -> str:
    text = text.replace("tti!(", "tti!(thread, ").replace("push(", "push(thread, ")
    for attribute in ("#[inline(always)]\n", "#[inline(never)]\n"):
        text = text.replace(attribute, "")
    for old, new in edits:
        if old not in text:
            raise SystemExit(f"make_probe.py: the source no longer has {old!r}")
        text = text.replace(old, new)
    return text


def module(name: str, body: str) -> str:
    lines = "".join(
        "    " + line if line.strip() else line for line in body.splitlines(True)
    )
    return f"pub mod {name} {{\n    use super::*;\n\n{lines}}}\n"


def main() -> None:
    mod = (SFPU / "mod.rs").read_text()
    constants = between(
        mod,
        "/// LReg `lreg` takes vector `index` past the row counter",
        "/// LReg `lreg` takes the FP32 value",
    )
    load = (
        between(
            mod,
            "/// LReg `lreg` takes the FP32 value of bit pattern `bits` in every lane",
            "\n}\n",
        )
        + "\n}\n"
    )
    load = threaded(
        load,
        [("pub fn load_float(lreg", "pub fn load_float(thread: &mut Thread, lreg")],
    )
    set_prgm = between(mod, "/// Programmable constant `prgm`", "\n}\n") + "\n}\n"
    set_prgm = threaded(
        set_prgm,
        [
            (
                "pub fn set_prgm_float(prgm",
                "pub fn set_prgm_float(thread: &mut Thread, prgm",
            ),
            ("load_float(0, bits)", "load_float(thread, 0, bits)"),
        ],
    )

    abs_source = (SFPU / "abs.rs").read_text()
    abs_body = threaded(
        abs_source[abs_source.index("/// Whether the SFPU reads Dst as BF16") :],
        [
            ("fn bf16_dest() -> bool", "fn bf16_dest(thread: &Thread) -> bool"),
            ("math_common::srcb_format()", "thread.srcb_format"),
            (
                "pub fn calculate(iterations",
                "pub fn calculate(thread: &mut Thread, iterations",
            ),
            ("&& bf16_dest()", "&& bf16_dest(thread)"),
            ("calculate_bf16_tile();", "calculate_bf16_tile(thread);"),
            ("fn calculate_bf16_tile()", "fn calculate_bf16_tile(thread: &mut Thread)"),
            ("for _ in 0..16 {", "for _ in 0..16u32 {"),
        ],
    )

    fmod_source = (SFPU / "fmod.rs").read_text()
    fmod_body = threaded(
        fmod_source[fmod_source.index("/// The width of an FP32 mantissa") :],
        [
            ("pub fn init(value", "pub fn init(thread: &mut Thread, value"),
            (
                "pub fn calculate(iterations",
                "pub fn calculate(thread: &mut Thread, iterations",
            ),
            ("math_common::reset_counters()", "reset_counters(thread)"),
            ("set_prgm_float(LREG_PRGM0", "set_prgm_float(thread, LREG_PRGM0"),
            ("set_prgm_float(LREG_PRGM1", "set_prgm_float(thread, LREG_PRGM1"),
        ],
    )

    text = (
        HEADER
        + constants
        + load
        + "\n"
        + set_prgm
        + "\n"
        + module("abs", abs_body)
        + "\n"
        + module("fmod", fmod_body)
    )
    (HERE / "probe" / "src" / "sfpu.rs").write_text(text)


if __name__ == "__main__":
    main()
