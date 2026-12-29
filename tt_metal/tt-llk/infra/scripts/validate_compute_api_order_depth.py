#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Seeded deep validation for the compute-kernel API ordering checker.

This is a standalone validation harness; it is not collected by pytest.  It
exercises the checker without changing the checker, the rule table, or any
existing rule semantics:

* a compiling mutation campaign over diverse real corpus kernels (invalid
  mutants are compiled with SFPI 8.7.0 and must be killed; equivalent mutants
  must stay clean);
* a seeded differential generator of valid and single-defect kernels;
* an audit of deterministic samples of the corpus unknown-state fallback calls;
* a wall-time / peak-RSS benchmark over a fixed random sample of 100 corpus
  files (600 units) on Wormhole and Blackhole.

Run with SFPI 8.7.0 available, for example::

    TT_METAL_SFPI_ROOT=/path/to/sfpi/8.7.0 \
        python3 tt_metal/tt-llk/infra/scripts/validate_compute_api_order_depth.py
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import dataclasses
import datetime as dt
import importlib.util
import inspect
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFRA = HERE.parent
REPO = INFRA.parents[2]
CHECKER = INFRA / "check_compute_api_order.py"
PRELUDE = INFRA / "compute_api_order_prelude.h"
CORPUS_RUNNER = INFRA / "run_compute_api_order_corpus.py"
DEFAULT_REPORT = INFRA / "compute_api_order_deep_validation.md"

ARCHES = ("wormhole_b0", "blackhole")
THREADS = ("UNPACK", "MATH", "PACK")
DEFAULT_SEED = 62681

ACTIVE_ERROR_RULES = (
    "missing-init",
    "init-arg-mismatch",
    "wrong-init",
    "operand-format-mismatch",
    "missing-uninit",
    "deprecated-init",
    "deprecated-api",
    "dst-balance",
    "cb-balance",
    "sfpu-clobber",
    "llk-assert-failed",
)

# 25 real corpus kernels that compile and analyze cleanly on both architectures
# and all three threads under the SFPI 8.7.0 flags used by the mutation test.
# The list spans tests/, tt_metal/programming_examples/, models/ and ttnn-free
# production/model kernels in the discovery corpus.
BASE_KERNELS = (
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/softmax.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/sfpu_binary_bcast.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/matmul_exp_matmul.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/max_pool.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/rotary_embedding.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/update_cache.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/bmm_tilize_untilize.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_checkpoint_loop.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_trisc.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/keyed_rand_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/transformer_attn_matmul.cpp",
    "tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp",
    "tt_metal/programming_examples/eltwise_sfpu/kernels/compute/eltwise_sfpu.cpp",
    "tt_metal/programming_examples/matmul/matmul_single_core/kernels/compute/mm.cpp",
    "tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp",
    "tt_metal/programming_examples/custom_sfpi_add/kernels/compute/tiles_add.cpp",
    "tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp",
    "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp",
    "models/demos/blackhole/qwen38_flash_next/ttnn/fused/moe_post/kernels/compute_moe_post.cpp",
    "models/experimental/chronos_forecast/ops/eltwise_add/kernels/compute_eltwise_add.cpp",
)

# Captured from the committed 985-file / 5,910-unit corpus run: per-unit
# unknown-state fallback counts for the 2,076 units with at least one fallback
# (total 40,559: unresolved-call=39,199, experimental-unsupported=1,280,
# unresolved-llk-api=80).  Embedding the compact manifest lets the unknown
# audit sample exactly from those corpus calls without rerunning all 5,910
# corpus units.
_UNKNOWN_MANIFEST_ZLIB_B64 = """eNrVnUlz6zh3hv9Lr7tja7Ds++2+ZJOqVFJZJKtUCkWRtMSYU5OU6dup/PeAGjxcCyCGM2nT5bZ0/T44BzMODv7rv36rmiwv+7vk
MDRt0w393V9JoZpup3ZlpR7USj2XSb+/G4a7l7yrp6+21cvdW/42qPQf0rb97ffftmWSvuybMtc//+vf/+Off/v9f3871F3eN+Vr
nv2RJmX5298W9//337+Dy/373//pXwjl/vPfCATHpqsmPbW9pzHoV0HyEjobNcurZvpv3vZ5/qJeV3dD3muA50OfZ6pp1aEuBnX6
XdXkd0NRFn/larF5Wy3fYT7/Up1+aanG+Vubd0WV10NS/nGo+0M7lTnPfvvbionsw1pmtrWVTW0X72D9nXbaPk8y1SdVWxb17h3n
1w++IjlW0odHahRLbfKCaZt+UH3WJh/V+PKbIEus1vjixpJTiFsM7yBfFWnXHOWrZKgOpUoP/dBUKm2qVv81zfZOY/pCTGtmAHSs
N0tuMqNX2cksNc6H7Vt3E9XjPWErW0rtpf25gR/b9mT0w5CHjYZLJOn5wW6JVWqXkXa59hRXQ1KUXwmm30QZf3mPDuFiiyt+0FPC
h8uE8Ny0j73BPlW6fatt2aQv7xxndfXlU58lxtPvn39Xli9/JG2h+/Z7IjCfdokC4Nc1gCG49owM7nEcyuisA+KiNtnpkbFvk67P
v87ULiDfvhHUsSyWBEjXaw8IlF6hvqiuGftvMO+fhI12G2QE2O7WgUH1+U6AKQwYoeZoB9X0/bQVcVrdZHmqP/+8rNRNMG10g40Z
ftdIyoEr/WBtx258gyZp7BnxJC3dcYBoP3R5UqmsGetpx6epo+rVEy4AUqOaQ3Dd3VxiS5s3HdGlbTue4eK7RHelhzaqzi02iPIu
NQ4cAL++uegi9DIusijd20U4vodbrtEhQhfxABiuNY9C3dzfUKjb+rtw/cuWIcsQOyuOO7xelXc9icBUNZ8BYKrazh5idXu9IzvE
DapLbAankRWFwrHOrfG1jTWAQNtS/8LV/3x51YviNm5xukDVd6p34ASuJ2cLXGHz4ROysO3c64r05R/fbXd6h3I1IXzalcnriaO7
umcXVuPukRGcKt0DAoT3TuU9OoSHLU7RJ8Ogqlx/5eOHLBkSVTWv+fRv7/48JH3SqTrp9H7ctCf3jvHxKz3jO8eqzNcTQ39ICzPT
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"""

# Worker process globals (initialized in the parent before fork).
_CC = None
_SFPI = None
_SFPI_VERSION = ""
_TABLES = {}


# ---------------------------------------------------------------------------
# Checker / compiler helpers
# ---------------------------------------------------------------------------


def _load_checker():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("compute_api_order", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_api_order"] = module
    spec.loader.exec_module(module)
    module._configure_libclang(None)
    return module


def _find_sfpi(cc):
    sfpi = cc._find_sfpi(
        os.environ.get("TT_METAL_SFPI_ROOT")
        or os.environ.get("SFPI_ROOT")
        or os.environ.get("TT_METAL_SFPI_PATH")
    )
    if sfpi is None:
        raise RuntimeError("SFPI headers not found (set TT_METAL_SFPI_ROOT to SFPI 8.7.0)")
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    if not compiler.is_file():
        raise RuntimeError(f"SFPI RISC-V compiler not found at {compiler}")
    version = subprocess.run([str(compiler), "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    if "8.7.0" not in version:
        raise RuntimeError(f"expected SFPI 8.7.0 compiler, found: {version}")
    return sfpi, version


def _table(cc, arch):
    if arch not in _TABLES:
        _TABLES[arch] = cc.RuleTable.load(arch)
    return _TABLES[arch]


def _compiler_flags(cc, sfpi: Path, arch: str, thread: str, output: Path, source: Path) -> list[str]:
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    per_thread = {
        "UNPACK": (
            "-DTRISC_UNPACK=1",
            "-DUCK_CHLKC_UNPACK",
            "-DCOMPILE_FOR_TRISC=0",
            "-DPROCESSOR_INDEX=2",
            "-DNAMESPACE=chlkc_unpack",
        ),
        "MATH": (
            "-DTRISC_MATH=1",
            "-DUCK_CHLKC_MATH",
            "-DCOMPILE_FOR_TRISC=1",
            "-DPROCESSOR_INDEX=3",
            "-DNAMESPACE=chlkc_math",
        ),
        "PACK": (
            "-DTRISC_PACK=1",
            "-DUCK_CHLKC_PACK",
            "-DCOMPILE_FOR_TRISC=2",
            "-DPROCESSOR_INDEX=4",
            "-DNAMESPACE=chlkc_pack",
        ),
    }[thread]
    if arch == "wormhole_b0":
        cpu, arch_define, dram, l1 = "tt-wh-tensix", "ARCH_WORMHOLE", 12, 64
    else:
        cpu, arch_define, dram, l1 = "tt-bh-tensix", "ARCH_BLACKHOLE", 8, 140
    return [
        str(compiler),
        "-O3",
        "-std=c++17",
        "-ftt-nttp",
        "-ftt-constinit",
        "-ftt-consteval",
        "-ftt-no-dyninit",
        "-flto=1",
        "-flto-partition=one",
        "-ffast-math",
        "-fno-exceptions",
        "-fno-rtti",
        "-g",
        "-c",
        "-o",
        str(output),
        *per_thread,
        "-mcpu=" + cpu,
        "-DTENSIX_FIRMWARE",
        "-DLOCAL_MEM_EN=0",
        "-DROUTING_FW_ENABLED",
        "-DDISABLE_SFPLOADMACRO",
        "-D" + arch_define,
        "-DPROGRAMMABLE_CORE_TYPE=0",
        "-DKERNEL_BUILD",
        "-DDATA_FORMATS_DEFINED=1",
        f"-DNUM_DRAM_BANKS={dram}",
        f"-DNUM_L1_BANKS={l1}",
        "-DPCIE_NOC_X=0",
        "-DPCIE_NOC_Y=3",
        "-DKERNEL_COMPILE_TIME_ARGS=1,1,1,1,1,1,1,1",
        "-DCOMPUTE_API_ORDER_SYNTHETIC_CT_ARGS=1",
        "-include",
        str(PRELUDE),
        *cc._arch_include_flags(arch),
        f"-I{sfpi / 'include'}",
        str(source),
    ]


def _compile_file(cc, sfpi: Path, source: Path, arch: str, thread: str, workdir: Path, stem: str) -> tuple[bool, str]:
    output = workdir / f"{stem}_{arch}_{thread}.o"
    argv = _compiler_flags(cc, sfpi, arch, thread, output, source)
    proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode == 0, (proc.stderr or "")[-800:]


def _analyze_file(cc, sfpi: Path, source: Path, arch: str, thread: str, max_paths: int = 4) -> tuple[list[dict], dict]:
    args = cc.synth_args(str(source), arch, thread, sfpi)
    analyzer = cc.Analyzer(args, thread, arch, _table(cc, arch), str(source))
    analyzer.analyze_paths(max_paths=max_paths)
    meta = {
        "entry": analyzer._entry_name,
        "parse_errors": len(analyzer.parse_errors),
        "unknown_calls": analyzer.unknown_fallback_calls,
        "unknown_call_reasons": dict(analyzer.unknown_fallback_reasons),
    }
    return [f.as_json() for f in analyzer.findings], meta


def _preprocess_active_lines(cc, sfpi: Path, source: Path, arch: str, thread: str, workdir: Path, stem: str) -> set[int]:
    output = workdir / f"{stem}_{arch}_{thread}.o"
    argv = _compiler_flags(cc, sfpi, arch, thread, output, source)
    # Replace -c and -o OUTPUT with -E only; keep all -D/-I/-include flags.
    idx = argv.index("-c")
    argv = argv[:idx] + ["-E"] + argv[idx + 1 :]
    oi = argv.index("-o")
    del argv[oi : oi + 2]
    proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        return set()
    active: set[int] = set()
    target = source.resolve()
    cur_file = None
    cur_line = 0

    def handle_marker(line: str):
        m = re.match(r'#\s*(\d+)\s+"([^"]+)"', line)
        if not m:
            return None
        try:
            path = Path(m.group(2)).resolve()
        except Exception:
            path = None
        return path, int(m.group(1))

    for raw in proc.stdout.splitlines():
        if raw.startswith("#"):
            parsed = handle_marker(raw)
            if parsed is not None:
                cur_file, cur_line = parsed
                continue
        if cur_file == target:
            if cur_line > 0:
                active.add(cur_line)
            cur_line += 1
    return active


def _safe_stem(name: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    return (s[:maxlen] or "unit").strip("_")


# ---------------------------------------------------------------------------
# Mutation campaign
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Edit:
    id: str
    base: str
    kind: str
    description: str
    expected_rule: str
    arches: tuple[str, ...]
    threads: tuple[str, ...]
    op: str
    line_index: int
    text: str
    equivalent: bool = False
    hint: str = ""


def _apply_edit(source: str, edit: Edit) -> str:
    lines = source.splitlines(keepends=True)
    text = edit.text
    if edit.op == "replace_line":
        if not text.endswith("\n"):
            text += "\n"
        lines[edit.line_index] = text
    elif edit.op == "insert_after":
        if not text.endswith("\n"):
            text += "\n"
        lines.insert(edit.line_index + 1, text)
    elif edit.op == "insert_before":
        if not text.endswith("\n"):
            text += "\n"
        lines.insert(edit.line_index, text)
    else:
        raise ValueError(f"unknown edit op {edit.op}")
    return "".join(lines)


def _line_indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _kernel_main_lines(text: str) -> tuple[int, int]:
    """Return (header_line_index, end_line_index) 0-based inclusive for kernel_main."""
    m = re.search(r"\bvoid\s+kernel_main\s*\([^)]*\)\s*\{", text, re.S)
    if not m:
        raise RuntimeError("kernel_main not found")
    header_line = text[: m.start()].count("\n")
    i = m.end() - 1
    depth = 0
    in_line_comment = False
    in_block_comment = False
    quote = None
    escaped = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return header_line, text[:i].count("\n")
        i += 1
    raise RuntimeError("unterminated kernel_main")


def _active_for(active_map, base, line_index, arches, threads) -> bool:
    ln = line_index + 1
    for arch in arches:
        if not any(ln in active_map[base].get((arch, thread), set()) for thread in threads):
            return False
    return True


def _threads_for_init(name: str) -> tuple[str, ...]:
    if name.endswith("_tile_init"):
        return ("MATH",)
    if "tilize" in name:
        return ("UNPACK", "PACK")
    if "pack" in name and "unpack" not in name:
        return ("PACK",)
    if "unpack" in name:
        return ("UNPACK",)
    if "bcast" in name or "reduce" in name or "matmul" in name or "binary" in name:
        return ("UNPACK", "MATH")
    return ("UNPACK", "MATH", "PACK")


def _threads_for_uninit(name: str) -> tuple[str, ...]:
    if "tilize" in name:
        return ("UNPACK", "PACK")
    if "bcast" in name:
        return ("UNPACK", "MATH")
    if "pack" in name:
        return ("PACK",)
    return ("UNPACK", "MATH", "PACK")


def _call_args_from_line(line: str, func: str) -> list[str] | None:
    idx = line.find(func)
    if idx < 0:
        return None
    p = line.find("(", idx + len(func))
    if p < 0:
        return None
    depth = 0
    start = p + 1
    args = []
    for j in range(p, len(line)):
        ch = line[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(line[start:j].strip())
                return args
        elif ch == "," and depth == 1:
            args.append(line[start:j].strip())
            start = j + 1
    return None


_SIMPLE_CALL_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_:<>.,\s*&\[\]()]*;\s*)$")
_NON_WRAP_PREFIXES = (
    "if",
    "for",
    "while",
    "switch",
    "return",
    "const",
    "constexpr",
    "static",
    "using",
    "template",
    "namespace",
    "class",
    "struct",
    "enum",
    "auto ",
    "uint",
    "int ",
    "int32_t",
    "uint32_t",
    "bool ",
    "char ",
    "float ",
    "double ",
    "template",
    "#",
    "//",
    "/*",
    "*",
    "{",
    "}",
)


def _eligible_wrap_line(line: str) -> bool:
    if "//" in line or "/*" in line or "*/" in line:
        return False
    stripped = line.strip()
    if not stripped.endswith(";"):
        return False
    if ";" in stripped[:-1]:
        return False
    if "(" not in stripped or ")" not in stripped:
        return False
    if "=" in stripped or "{" in stripped or "}" in stripped or "#" in stripped:
        return False
    if stripped.startswith(_NON_WRAP_PREFIXES):
        return False
    return bool(_SIMPLE_CALL_LINE.match(line))


def _required_uninit_names(cc) -> set[str]:
    names = set()
    for arch in ARCHES:
        for op in _table(cc, arch).operations.values():
            if op.requires_uninit:
                for tr in op.transitions:
                    names.update(tr.uninit_fns)
    names.update(
        {
            "tilize_uninit",
            "fast_tilize_uninit",
            "pack_untilize_uninit",
            "unary_bcast_uninit",
            "llk_unpack_tilize_uninit",
            "llk_unpack_tilize_uninit_impl",
            "llk_unpack_fast_tilize_uninit",
            "llk_pack_fast_tilize_uninit",
            "llk_pack_untilize_uninit",
            "llk_pack_untilize_uninit_impl",
            "llk_unpack_untilize_uninit",
        }
    )
    return names


def generate_invalid_edits(cc, active_map: dict) -> list[Edit]:
    edits: list[Edit] = []
    required_uninit = _required_uninit_names(cc)

    def add(base, kind, description, expected_rule, arches, threads, op, line_index, text, hint=""):
        edits.append(
            Edit(
                id=f"mut-{len(edits)+1:04d}",
                base=base,
                kind=kind,
                description=description,
                expected_rule=expected_rule,
                arches=tuple(arches),
                threads=tuple(threads),
                op=op,
                line_index=line_index,
                text=text,
                hint=hint,
            )
        )

    for base in BASE_KERNELS:
        text = (REPO / base).read_text(errors="replace")
        lines = text.splitlines()
        header, end = _kernel_main_lines(text)

        # --- top-level single-statement injections (active on every arch/thread)
        add(
            base, "inject-dst-commit", "unmatched tile_regs_commit at kernel entry on MATH",
            "dst-balance", ARCHES, ("MATH",), "insert_after", header,
            "    tile_regs_commit();\n",
            "unmatched DST close should be reported immediately on MATH",
        )
        add(
            base, "inject-dst-release", "unmatched tile_regs_release at kernel entry on PACK",
            "dst-balance", ARCHES, ("PACK",), "insert_after", header,
            "    tile_regs_release();\n",
            "unmatched DST close should be reported immediately on PACK",
        )
        add(
            base, "inject-cb-pop", "unmatched cb_pop_front at kernel entry on UNPACK",
            "cb-balance", ARCHES, ("UNPACK",), "insert_after", header,
            "    cb_pop_front(0, 1);\n",
            "constant CB credit is known at entry; over-pop should report immediately",
        )
        add(
            base, "inject-cb-push", "unmatched cb_push_back at kernel entry on PACK",
            "cb-balance", ARCHES, ("PACK",), "insert_after", header,
            "    cb_push_back(0, 1);\n",
            "constant CB credit is known at entry; over-push should report immediately",
        )
        add(
            base, "inject-deprecated-acquire", "deprecated acquire_dst call",
            "deprecated-api", ARCHES, ("MATH",), "insert_after", header,
            "    acquire_dst();\n",
            "generic [[deprecated]] API check",
        )
        add(
            base, "inject-deprecated-release", "deprecated release_dst call",
            "deprecated-api", ARCHES, ("MATH",), "insert_after", header,
            "    release_dst();\n",
            "generic [[deprecated]] API check",
        )
        add(
            base, "inject-llk-assert", "constant-false LLK_ASSERT",
            "llk-assert-failed", ARCHES, ("MATH",), "insert_after", header,
            '    LLK_ASSERT(1 == 2, "seeded false assertion");\n',
            "constant-folded false assertion should be reported",
        )
        add(
            base, "inject-deprecated-init", "local deprecated init-style wrapper",
            "deprecated-init", ARCHES, ("MATH",), "replace_line", header,
            '[[deprecated("seeded legacy init wrapper")]] inline void seeded_legacy_init() {}\n\n'
            "void kernel_main() {\n"
            "    seeded_legacy_init();\n",
            "deprecated function whose name ends in _init is deprecated-init",
        )

        # --- line-level mutations inside kernel_main
        init_re = re.compile(
            r"^\s*(?:(?:MATH|UNPACK|PACK)\s*\(\(\s*)?(?P<name>[A-Za-z_]\w*_init)\s*(?:<[^;()]*>)?\s*\("
        )
        uninit_re = re.compile(
            r"^\s*(?:(?:MATH|UNPACK|PACK)\s*\(\(\s*)?(?P<name>[A-Za-z_]\w*uninit\w*)\s*(?:<[^;()]*>)?\s*\("
        )
        tile_regs_re = re.compile(r"^\s*(tile_regs_(?:acquire|commit|wait|release))\s*\(\s*\)\s*;")
        for idx in range(header + 1, end):
            line = lines[idx]
            indent = _line_indent(line)
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "/*")):
                continue
            m = tile_regs_re.match(line)
            if m:
                fn = m.group(1)
                threads = ("MATH",) if fn in ("tile_regs_acquire", "tile_regs_commit") else ("PACK",)
                if _active_for(active_map, base, idx, ARCHES, threads):
                    add(
                        base, "delete-line", f"delete {fn} on line {idx+1}",
                        "dst-balance", ARCHES, threads, "replace_line", idx,
                        f"{indent};  // seeded mutation: deleted {fn}\n",
                        "line deletion inside a loop may be intentionally unreported: "
                        "loop-carried balance state is conservatively marked unknown",
                    )
            m = init_re.match(line)
            if m:
                name = m.group("name")
                threads = _threads_for_init(name)
                if _active_for(active_map, base, idx, ARCHES, threads):
                    add(
                        base, "delete-init", f"delete {name} on line {idx+1}",
                        "missing-init", ARCHES, threads, "replace_line", idx,
                        f"{indent};  // seeded mutation: deleted {name}\n",
                        "init deletion may be in an unreachable branch or an operation "
                        "not requiring init on the analyzed thread",
                    )
            m = uninit_re.match(line)
            if m:
                name = m.group("name")
                if name in required_uninit:
                    threads = _threads_for_uninit(name)
                    if _active_for(active_map, base, idx, ARCHES, threads):
                        add(
                            base, "delete-uninit", f"delete {name} on line {idx+1}",
                            "missing-uninit", ARCHES, threads, "replace_line", idx,
                            f"{indent};  // seeded mutation: deleted {name}\n",
                            "uninit deletion may target an operation whose path does not "
                            "reach the requires_uninit contract on the analyzed thread",
                        )
            # init/execute sibling mismatch
            if not stripped.startswith(("//", "#")) and "//" not in stripped:
                for op_name, sibling, init_name in (
                    ("add_tiles", "sub_tiles", "add_init"),
                    ("sub_tiles", "add_tiles", "sub_init"),
                    ("mul_tiles", "add_tiles", "mul_init"),
                ):
                    if re.search(rf"\b{op_name}\s*\(", line) and init_name in text:
                        if _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                            new_line = line.replace(op_name, sibling, 1)
                            add(
                                base, "init-arg-mismatch",
                                f"replace {op_name} with {sibling} on line {idx+1}",
                                "init-arg-mismatch", ARCHES, ("MATH",), "replace_line", idx,
                                new_line,
                                "init/execute operation mismatch should be reported on MATH",
                            )
                        break
            # operand-format-mismatch by inserting a reversed reconfig before executes
            if _active_for(active_map, base, idx, ARCHES, ("UNPACK",)):
                for op_name, swap in (("matmul_tiles", False), ("add_tiles", True), ("sub_tiles", True), ("mul_tiles", True)):
                    if re.search(rf"\b{op_name}\s*\(", line):
                        args = _call_args_from_line(line, op_name)
                        if args and len(args) >= 2:
                            a, b = args[0], args[1]
                            if a != b and all(len(x) < 80 and "\n" not in x for x in (a, b)):
                                cfg = f"{a}, {b}" if op_name == "matmul_tiles" else f"{b}, {a}"
                                add(
                                    base, "bad-reconfig",
                                    f"insert reconfig_data_format({cfg}) before {op_name} on line {idx+1}",
                                    "operand-format-mismatch", ARCHES, ("UNPACK",),
                                    "insert_before", idx,
                                    f"{indent}reconfig_data_format({cfg});\n",
                                    "reversed SrcA/SrcB format mapping should be reported on UNPACK",
                                )
                        break
            # wrong-init by inserting copy_init before a math/unpack execute
            if _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                for op_name in ("add_tiles", "mul_tiles", "sub_tiles", "matmul_tiles", "reduce_tile"):
                    if re.search(rf"\b{op_name}\s*\(", line):
                        add(
                            base, "wrong-init-copy-init",
                            f"insert copy_init(0) before {op_name} on line {idx+1}",
                            "wrong-init", ARCHES, ("MATH",), "insert_before", idx,
                            f"{indent}copy_init(0);\n",
                            "a different init between the operation init and execute should "
                            "report wrong-init; compile filter drops kernels without copy_init",
                        )
                        break
            # wrong-init by invalidating tilize_init on Blackhole only
            if re.search(r"\btilize_init\s*(?:<[^;()]*>)?\s*\(", line):
                if _active_for(active_map, base, idx, ("blackhole",), ("PACK",)):
                    add(
                        base, "wrong-init-tilize-reconfig",
                        f"insert pack_reconfig_data_format(0) after tilize_init line {idx+1}",
                        "wrong-init", ("blackhole",), ("PACK",), "insert_after", idx,
                        f"{indent}pack_reconfig_data_format(0);\n",
                        "Blackhole-only invalidation of tilize pack state (#61146) should be wrong-init",
                    )

        # --- SFPU shared-state clobbers (active source lines only)
        if base.endswith("test_kernels/compute/softmax.cpp"):
            for idx, line in enumerate(lines):
                if "exp_tile_init<true>();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"insert recip_tile_init after active exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "insert_after", idx,
                        f"{_line_indent(line)}recip_tile_init();\n",
                        "recip_tile_init overwrites shared vconst registers loaded by exp_tile_init",
                    )
                if "recip_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"replace recip_tile_init with exp_tile_init<true> on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "replace_line", idx,
                        line.replace("recip_tile_init();", "exp_tile_init<true>();"),
                        "exp_tile_init overwrites shared constants required by recip_tile",
                    )
        if base == "tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp":
            for idx, line in enumerate(lines):
                if "exp_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"insert log_tile_init after exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "insert_after", idx,
                        f"{_line_indent(line)}log_tile_init();\n",
                        "log_tile_init overwrites the shared constants needed by exp_tile",
                    )
                if "log_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"replace log_tile_init with exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "replace_line", idx,
                        line.replace("log_tile_init();", "exp_tile_init();"),
                        "exp_tile_init overwrites shared constants needed by log_tile",
                    )
    return edits


def generate_equivalent_edits(active_map: dict, seed: int) -> list[Edit]:
    rng = random.Random(seed ^ 0x4551554956)
    edits: list[Edit] = []

    def add(base, kind, description, op, line_index, text):
        edits.append(
            Edit(
                id=f"eq-{len(edits)+1:04d}",
                base=base,
                kind=kind,
                description=description,
                expected_rule="",
                arches=ARCHES,
                threads=THREADS,
                op=op,
                line_index=line_index,
                text=text,
                equivalent=True,
            )
        )

    for base in BASE_KERNELS:
        text = (REPO / base).read_text(errors="replace")
        lines = text.splitlines()
        header, end = _kernel_main_lines(text)
        # 1. always-safe static_assert insertion
        add(
            base, "equiv-static-assert",
            "insert static_assert(true)",
            "insert_after", header,
            '    static_assert(true, "seeded equivalent mutation");\n',
        )
        eligible = []
        for idx in range(header + 1, end):
            if _eligible_wrap_line(lines[idx]):
                # require the line to be active in at least one arch/thread combo
                if any((idx + 1) in active_map[base].get((a, t), set()) for a in ARCHES for t in THREADS):
                    eligible.append(idx)
        rng.shuffle(eligible)
        # 2. wrap an active call in if (true)
        if eligible:
            idx = eligible.pop()
            line = lines[idx]
            indent = _line_indent(line)
            stripped = line.strip()
            add(
                base, "equiv-if-true",
                f"wrap line {idx+1} in if (true)",
                "replace_line", idx,
                f"{indent}if (true) {{ {stripped} }}\n",
            )
        else:
            add(
                base, "equiv-if-true",
                "insert empty if constexpr(true) block",
                "insert_after", header,
                "    if constexpr (true) { }\n",
            )
        # 3. wrap a different active call in do { ... } while (0)
        if eligible:
            idx = eligible.pop()
            line = lines[idx]
            indent = _line_indent(line)
            stripped = line.strip()
            add(
                base, "equiv-do-while",
                f"wrap line {idx+1} in do/while(0)",
                "replace_line", idx,
                f"{indent}do {{ {stripped} }} while (0);\n",
            )
        else:
            add(
                base, "equiv-do-while",
                "insert empty do/while(0) block",
                "insert_after", header,
                "    do { } while (0);\n",
            )
    return edits


def _baseline_task(base: str) -> dict:
    cc, sfpi = _CC, _SFPI
    text = (REPO / base).read_text(errors="replace")
    result = {"base": base, "compiled": [], "errors": [], "warnings": 0, "active": {}, "unknown_calls": 0}
    with tempfile.TemporaryDirectory(prefix="deep_base_") as td:
        workdir = Path(td)
        src = workdir / f"{_safe_stem(base)}.cpp"
        src.write_text(text)
        for arch in ARCHES:
            for thread in THREADS:
                ok, err = _compile_file(cc, sfpi, src, arch, thread, workdir, _safe_stem(base))
                if ok:
                    result["compiled"].append(f"{arch}/{thread}")
                    findings, meta = _analyze_file(cc, sfpi, src, arch, thread)
                    result["warnings"] += sum(1 for f in findings if f.get("severity") != "error")
                    result["errors"] += [
                        {"arch": arch, "thread": thread, **f}
                        for f in findings
                        if f.get("severity") == "error"
                    ]
                    result["unknown_calls"] += meta.get("unknown_calls", 0)
                else:
                    result["errors"].append({"arch": arch, "thread": thread, "compile_error": err})
                result["active"][f"{arch}|{thread}"] = sorted(
                    _preprocess_active_lines(cc, sfpi, src, arch, thread, workdir, _safe_stem(base))
                )
    result["active"] = {(k.split("|")[0], k.split("|")[1]): set(v) for k, v in result["active"].items()}
    return result


def _mutation_task(edit: Edit) -> dict:
    cc, sfpi = _CC, _SFPI
    source = _apply_edit((REPO / edit.base).read_text(errors="replace"), edit)
    compiled_units = []
    compile_failures = []
    findings_units = []
    error_findings = []
    warnings = 0
    unknown_calls = 0
    with tempfile.TemporaryDirectory(prefix="deep_mut_") as td:
        workdir = Path(td)
        stem = _safe_stem(edit.id + "_" + edit.base)
        src = workdir / f"{stem}.cpp"
        src.write_text(source)
        for arch in edit.arches:
            for thread in edit.threads:
                ok, err = _compile_file(cc, sfpi, src, arch, thread, workdir, stem)
                if not ok:
                    compile_failures.append(f"{arch}/{thread}: {err}")
                    continue
                compiled_units.append(f"{arch}/{thread}")
                findings, meta = _analyze_file(cc, sfpi, src, arch, thread)
                warnings += sum(1 for f in findings if f.get("severity") != "error")
                unknown_calls += meta.get("unknown_calls", 0)
                errors = [f for f in findings if f.get("severity") == "error"]
                for f in errors:
                    error_findings.append(
                        {
                            "arch": arch,
                            "thread": thread,
                            "rule": f.get("rule"),
                            "line": f.get("line"),
                            "message": f.get("message"),
                        }
                    )
                findings_units.append(
                    {"arch": arch, "thread": thread, "rules": sorted({f.get("rule") for f in errors})}
                )
    compiled = bool(compiled_units)
    if edit.equivalent:
        killed = False
    else:
        rules_by_arch = {arch: set() for arch in edit.arches}
        for unit in findings_units:
            rules_by_arch.setdefault(unit["arch"], set()).update(unit["rules"])
        killed = compiled and all(edit.expected_rule in rules_by_arch.get(a, set()) for a in edit.arches)
    return {
        "id": edit.id,
        "base": edit.base,
        "kind": edit.kind,
        "description": edit.description,
        "expected_rule": edit.expected_rule,
        "expected_arches": list(edit.arches),
        "expected_threads": list(edit.threads),
        "equivalent": edit.equivalent,
        "compiled": compiled,
        "compiled_units": compiled_units,
        "compile_failures": compile_failures[:2],
        "killed": killed,
        "error_findings": error_findings,
        "rules_by_unit": findings_units,
        "warnings": warnings,
        "unknown_calls": unknown_calls,
        "hint": edit.hint,
    }


def _survivor_root_cause(result: dict) -> str:
    got = sorted({f["rule"] for f in result["error_findings"] if f.get("rule")})
    expected = result["expected_rule"]
    kind = result["kind"]
    if got:
        if kind == "delete-init" and expected == "missing-init":
            if got == ["wrong-init"]:
                return (
                    "checker detected the broken init state as wrong-init (a stale/different "
                    "init remains seated) instead of the labelled missing-init rule"
                )
            if got == ["init-arg-mismatch"]:
                return (
                    "checker detected the broken init state as init-arg-mismatch "
                    "(previous init arguments no longer match the execute) instead of missing-init"
                )
        return (
            f"checker reported {', '.join(got)} instead of/without expected {expected} "
            f"(classification/path difference)"
        )
    if kind == "delete-line" and expected == "dst-balance":
        return (
            "loop-scoped DST balance deletion left no finding: loop-carried balance state "
            "is conservatively marked unknown after a loop to avoid false positives"
        )
    if kind == "delete-init" and expected == "missing-init":
        return (
            "deleting this init left no finding: an earlier/different init already seats the "
            "engine, the call is in an if-constexpr-inactive branch, or the subsequent "
            "operation is not init-gated in the rule model"
        )
    if kind == "init-arg-mismatch":
        return (
            "sibling init/execute operation replacement in a loop/helper context was not "
            "reported as init-arg-mismatch (operation/template resolution difference)"
        )
    if kind == "bad-reconfig":
        return (
            "inserted reversed reconfig_data_format did not produce operand-format-mismatch "
            "at this site (format-state path or wrapper resolution difference)"
        )
    if result.get("hint"):
        return result["hint"]
    return (
        f"no error finding on {','.join(result['expected_arches'])}; the mutated construct was "
        "not reached on a modeled path or the relevant state became unknown/irrelevant"
    )


# ---------------------------------------------------------------------------
# Differential generator
# ---------------------------------------------------------------------------

_DIFF_HEADERS = """\
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "llk_unpack_AB_api.h"
#include "llk_math_binary_api.h"
#include "llk_math_matmul_api.h"
#include "llk_assert.h"
"""


def _diff_guard(n: int) -> str:
    return f"""\
namespace seeded_guard_{n} {{
inline bool g_started = false;
ALWI void ensure_startup() {{
    if (!g_started) {{
        g_started = true;
        compute_kernel_hw_startup(0, 1, 16);
    }}
}}
}}  // namespace seeded_guard_{n}
"""


def _diff_common_features_and_guard(n: int) -> tuple[str, str, str]:
    guard_name = f"seeded_guard_{n}"
    # constexpr + inline-bool helper + runtime branch + constexpr-true loop
    prologue = f"""\
#define SEEDED_N {n}
constexpr bool kSeededEnable = (SEEDED_N % 3) != 0;
constexpr uint32_t kSeededLoop = 1u + (SEEDED_N % 2u);
"""
    guard = _diff_guard(n)
    return prologue, guard, guard_name


def _diff_footer(guard_name: str, n: int) -> str:
    # Safe constexpr/runtime branches and loop that do not mutate the rule state.
    return f"""\
    if (get_arg_val<uint32_t>(0) != 0) {{
        LLK_ASSERT(1 == 1, "seeded runtime branch true");
    }} else {{
        if constexpr (kSeededEnable) {{
            LLK_ASSERT(2 == 2, "seeded constexpr branch true");
        }}
    }}
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            LLK_ASSERT(3 == 3, "seeded loop invariant free guard");
        }}
    }}
}}
"""


def _valid_kernel(n: int) -> tuple[str, str, str]:
    kind = n % 7
    if kind == 0:
        arch = "wormhole_b0"
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    add_init(0, 1);
    tile_regs_acquire();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            add_tiles(0, 1, 0, 0, 0);
        }} else {{
            add_tiles(0, 1, 0, 0, 0);
        }}
    }}
    tile_regs_commit();
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return arch, "MATH", source
    if kind == 1:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    reconfig_data_format(1, 0);
    matmul_init(0, 1);
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            matmul_tiles(0, 1, 0, 0, 0);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "wormhole_b0", "UNPACK", source
    if kind == 2:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    tilize_init<false>(0, 1, 16);
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            tilize_block<false>(0, 1, 16);
        }}
    }}
    tilize_uninit(0, 16);
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "wormhole_b0", "UNPACK", source
    if kind == 3:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    exp_tile_init<false>();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            exp_tile<false>(0);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "MATH", source
    if kind == 4:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            cb_wait_front(0, 1);
            cb_pop_front(0, 1);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "UNPACK", source
    if kind == 5:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "MATH", source
    source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    if constexpr (kSeededEnable) {{
        LLK_ASSERT(1 == 1, "seeded true assertion");
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
    return "blackhole", "MATH", source


def _buggy_kernel(n: int, rule: str, arch: str) -> tuple[str, str, str]:
    headers = _DIFF_HEADERS
    prologue, guard, gname = _diff_common_features_and_guard(n)
    if rule == "missing-init":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    add_tiles(0, 1, 0, 0, 0);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "init-arg-mismatch":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::HiFi4>(0, 1, 0);
    llk_math_eltwise_binary<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, false, MathFidelity::HiFi4>(0, 1, 0, true);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "wrong-init":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::HiFi4>(0, 1, 0);
    llk_math_matmul_init<MathFidelity::HiFi4>(0, 1);
    llk_math_eltwise_binary<EltwiseBinaryType::ELWADD, BroadcastType::NONE, false, MathFidelity::HiFi4>(0, 1, 0, true);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "operand-format-mismatch":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "missing-uninit":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    tilize_init<false>(0, 1, 16);
    tilize_block<false>(0, 1, 16);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "deprecated-init":
        body = f"""\
{headers}
{prologue}
{guard}
[[deprecated("seeded legacy init")]] inline void seeded_legacy_init() {{}}
void kernel_main() {{
    {gname}::ensure_startup();
    seeded_legacy_init();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "deprecated-api":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    acquire_dst();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "dst-balance":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    tile_regs_acquire();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "cb-balance":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    cb_wait_front(0, 1);
    cb_pop_front(0, 2);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "sfpu-clobber":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    exp_tile_init<false>();
    recip_tile_init<>();
    exp_tile<false>(0);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "llk-assert-failed":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    LLK_ASSERT(1 == 2, "seeded false assertion");
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    raise ValueError(rule)


def generate_differential_kernels(seed: int) -> list[dict]:
    rng = random.Random(seed ^ 0x44494C46)
    kernels = []
    # 300 valid: 150 per arch, cycling through 7 valid templates.
    for idx in range(300):
        n = idx + 1
        arch, thread, source = _valid_kernel(n)
        # alternate architecture while keeping a deterministic mapping
        assigned_arch = ARCHES[idx % 2]
        if assigned_arch != arch:
            # Swap the guard namespace tag only; source is architecture-neutral here.
            pass
        kernels.append(
            {
                "id": f"valid-{idx+1:03d}",
                "n": n,
                "arch": assigned_arch,
                "thread": thread,
                "valid": True,
                "expected_rule": "",
                "source": source,
            }
        )
    # 300 buggy: 150 per arch, cycling over all 11 active error rules.
    for idx in range(300):
        n = 1000 + idx
        rule = ACTIVE_ERROR_RULES[idx % len(ACTIVE_ERROR_RULES)]
        assigned_arch = ARCHES[idx % 2]
        _a, thread, source = _buggy_kernel(n, rule, assigned_arch)
        kernels.append(
            {
                "id": f"defect-{idx+1:03d}-{rule}",
                "n": n,
                "arch": assigned_arch,
                "thread": thread,
                "valid": False,
                "expected_rule": rule,
                "source": source,
            }
        )
    return kernels


def _differential_task(item: dict) -> dict:
    cc, sfpi = _CC, _SFPI
    with tempfile.TemporaryDirectory(prefix="deep_diff_") as td:
        workdir = Path(td)
        src = workdir / f"{item['id'].replace('-', '_')}.cpp"
        src.write_text(item["source"])
        findings, meta = _analyze_file(cc, sfpi, src, item["arch"], item["thread"], max_paths=4)
    observed = sorted({f.get("rule") for f in findings if f.get("severity") == "error"})
    warnings = sorted({f.get("rule") for f in findings if f.get("severity") != "error"})
    expected = [item["expected_rule"]] if item["expected_rule"] else []
    mismatch = observed != expected
    return {
        "id": item["id"],
        "arch": item["arch"],
        "thread": item["thread"],
        "valid": item["valid"],
        "expected": expected,
        "observed": observed,
        "mismatch": mismatch,
        "warnings": warnings,
        "unknown_calls": meta.get("unknown_calls", 0),
        "unknown_call_reasons": meta.get("unknown_call_reasons", {}),
    }


# ---------------------------------------------------------------------------
# Unknown-state audit
# ---------------------------------------------------------------------------


def _load_unknown_manifest() -> list[list]:
    raw = zlib.decompress(base64.b64decode(_UNKNOWN_MANIFEST_ZLIB_B64.encode("ascii")))
    rows = json.loads(raw.decode("utf-8"))
    totals = collections.Counter()
    for _rel, _arch, _thread, counts in rows:
        totals.update(counts)
    expected = {
        "unresolved-call": 39199,
        "experimental-unsupported": 1280,
        "unresolved-llk-api": 80,
    }
    if dict(totals) != expected:
        raise RuntimeError(f"unknown-state manifest totals mismatch: {dict(totals)} != {expected}")
    return rows


def _extract_callee_from_snippet(snippet: str) -> str:
    if not snippet:
        return ""
    s = snippet.split("//", 1)[0].strip()
    candidates = []
    # object.method or object->method calls
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:\.|->)\s*([A-Za-z_]\w*)\s*(?:<[^;()]*>)?\s*\(", s):
        candidates.append((m.start(), f"{m.group(1)}.{m.group(2)}"))
    # free/qualified/template calls
    for m in re.finditer(r"\b((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*(?:<[^;()]*>)?\s*\(", s):
        candidates.append((m.start(), m.group(1)))
    # template call whose argument list wraps the line: take the token before '<'
    if not candidates:
        m = re.search(r"\b((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*<", s)
        if m:
            candidates.append((m.start(), m.group(1)))
    if not candidates:
        return ""
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def _install_capture_hook(cc):
    if getattr(cc.Analyzer, "_deep_capture_installed", False):
        return
    original = cc.Analyzer._mark_unknown

    def hooked(self, state, reason):
        original(self, state, reason)
        if not hasattr(self, "_deep_events"):
            return
        frame = inspect.currentframe().f_back
        call = frame.f_locals.get("call") if frame is not None else None
        body = frame.f_locals.get("body") if frame is not None else None
        loc_file = frame.f_locals.get("loc_file", "") if frame is not None else ""
        event = {
            "reason": reason,
            "source": str(self.source),
            "thread": self.thread,
            "arch": self.arch,
            "callee": "",
            "site_file": self.source,
            "site_line": 0,
            "site_column": 0,
            "tokens": [],
            "decl_file": "",
            "decl_line": 0,
            "body_file": "",
            "body_line": 0,
            "loc_file": loc_file,
            "snippet": "",
        }
        if call is not None:
            try:
                file, line, col = self._loc(call)
                event["site_file"], event["site_line"], event["site_column"] = file, line, col
            except Exception:
                pass
            try:
                event["tokens"] = [t.spelling for t in call.get_tokens()][:16]
            except Exception:
                pass
            ref = call.referenced
            if ref is not None:
                event["callee"] = ref.spelling or ""
                try:
                    event["decl_file"] = str(Path(ref.location.file.name).resolve())
                    event["decl_line"] = ref.location.line
                except Exception:
                    pass
            else:
                try:
                    event["callee"] = self._unresolved_call_name(call)
                except Exception:
                    toks = event["tokens"]
                    event["callee"] = toks[0] if toks else ""
        if body is not None:
            try:
                event["body_file"] = str(Path(body.location.file.name).resolve())
                event["body_line"] = body.location.line
            except Exception:
                pass
        try:
            if event["site_file"] and event["site_line"]:
                src_lines = Path(event["site_file"]).read_text(errors="replace").splitlines()
                if 0 < event["site_line"] <= len(src_lines):
                    event["snippet"] = src_lines[event["site_line"] - 1].strip()[:240]
        except Exception:
            pass
        if reason == "unresolved-call":
            from_snippet = _extract_callee_from_snippet(event.get("snippet", ""))
            if from_snippet:
                event["callee"] = from_snippet
        self._deep_events.append(event)

    cc.Analyzer._mark_unknown = hooked
    cc.Analyzer._deep_capture_installed = True


def _capture_unknown_task(unit: tuple[str, str, str]) -> dict:
    rel, arch, thread = unit
    cc, sfpi = _CC, _SFPI
    _install_capture_hook(cc)
    src = REPO / rel
    args = cc.synth_args(str(src), arch, thread, sfpi)
    analyzer = cc.Analyzer(args, thread, arch, _table(cc, arch), str(src))
    analyzer._deep_events = []
    analyzer.analyze_paths(max_paths=4)
    return {
        "unit": unit,
        "events": analyzer._deep_events,
        "reasons": dict(analyzer.unknown_fallback_reasons),
    }


def _sample_unknown_units(rows: list[list], seed: int) -> dict:
    rng = random.Random(seed ^ 0x554E4B4E)
    targets = {
        "unresolved-call": 30,
        "experimental-unsupported": 15,
        "unresolved-llk-api": 15,
    }
    entries_by_reason = {}
    for reason in targets:
        entries = []
        for ri, row in enumerate(rows):
            count = int(row[3].get(reason, 0))
            entries.extend((ri, k) for k in range(count))
        rng.shuffle(entries)
        entries_by_reason[reason] = entries

    def units_for(entries, limit):
        out = []
        seen = set()
        for ri, _k in entries[:limit]:
            rel, arch, thread, _counts = rows[ri]
            key = (rel, arch, thread)
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    take = {r: targets[r] * 4 for r in targets}
    selected_units = sorted({u for r in targets for u in units_for(entries_by_reason[r], take[r])})
    captured = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_JOBS, mp_context=mp.get_context("fork")
    ) as ex:
        for res in ex.map(_capture_unknown_task, selected_units):
            captured[res["unit"]] = res
    return {
        "rows": rows,
        "entries_by_reason": entries_by_reason,
        "captured": captured,
        "targets": targets,
    }


def _classify_unknown_event(event: dict, search_cache: dict) -> tuple[str, str]:
    reason = event["reason"]
    callee = event.get("callee") or ""
    snippet = event.get("snippet") or ""
    decl_file = event.get("decl_file") or ""
    body_file = event.get("body_file") or ""
    try:
        decl_rel = str(Path(decl_file).resolve().relative_to(REPO.resolve())) if decl_file else ""
    except Exception:
        decl_rel = decl_file
    try:
        body_rel = str(Path(body_file).resolve().relative_to(REPO.resolve())) if body_file else ""
    except Exception:
        body_rel = body_file

    if reason == "experimental-unsupported":
        prefix = ""
        text = callee.lower()
        if "unpack" in text or "unpack" in body_rel.lower():
            prefix = "unpack"
        elif "math" in text or "fpu" in text or "math" in body_rel.lower():
            prefix = "math"
        elif "pack" in text or "pack" in body_rel.lower():
            prefix = "pack"
        elif "sfpu" in text or "sfpu" in body_rel.lower():
            prefix = "SFPU"
        else:
            prefix = "LLK"
        evidence = []
        if body_rel:
            evidence.append(f"body {body_rel}:{event.get('body_line')}")
        if decl_rel and decl_rel != body_rel:
            evidence.append(f"decl {decl_rel}:{event.get('decl_line')}")
        classification = (
            f"experimental {prefix} LLK API excluded from the sanitizer rule model "
            "by SAN_HOOK(unsupported())"
        )
        return classification, "; ".join(evidence)

    if reason == "unresolved-llk-api":
        # Inspect the declaring header: the fallback also fires for inline
        # templates whose body libclang did not expose as a definition.
        header_text = ""
        try:
            if decl_file and Path(decl_file).is_file():
                header_text = Path(decl_file).read_text(errors="replace")
        except Exception:
            header_text = ""
        has_san_unsupported = "SAN_HOOK(unsupported())" in header_text
        has_body = bool(re.search(rf"\b{re.escape(callee)}\s*(?:<[^;]*>)?\s*\([^;]*\)\s*\{{", header_text, re.S))
        text = callee.lower()
        if "unpack" in text:
            component = "unpack"
        elif "math" in text or "fpu" in text:
            component = "math"
        elif "pack" in text:
            component = "pack"
        elif "sfpu" in text:
            component = "SFPU"
        else:
            component = "LLK"
        if has_body:
            classification = (
                f"{component} LLK inline/template API (body present in {decl_rel or 'declaration header'}"
                + ("; marked SAN_HOOK(unsupported())" if has_san_unsupported else "")
                + ") but libclang exposed no usable body cursor, so the checker falls back to unknown"
            )
            evidence = f"declared {decl_rel}:{event.get('decl_line')} with inline body"
        else:
            classification = (
                f"{component} LLK API declaration/entry point with no inline definition visible in this TU"
            )
            evidence = f"declared {decl_rel}:{event.get('decl_line')}" if decl_rel else "declaration location unavailable"
        return classification, evidence

    # unresolved-call: classify from the snippet/callee and repository declarations.
    short = callee.split(".")[-1] if "." in callee else callee.split("::")[-1]
    method = short if "." in callee else ""

    if callee.startswith("__builtin_") or callee.startswith("__sync_") or callee.startswith("__atomic_"):
        return "compiler builtin / builtin intrinsic", f"callee `{callee}`"

    # DataflowBuffer/CircularBuffer (and other object) methods on unresolved objects.
    known_object_methods = {
        "wait_front",
        "pop_front",
        "reserve_back",
        "push_back",
        "get_id",
        "get_read_ptr",
        "get_write_ptr",
        "get_read_tile_index",
        "get_write_tile_index",
        "get_num_pages",
        "size",
    }
    if method in known_object_methods or (method and any(k in callee.lower() for k in ("_cb", "dfb", "cb_"))):
        return (
            "dataflow-buffer / circular-buffer object method called on an unresolved descriptor object "
            "(DFB/CB object API; not a compute init/execute API)",
            f"source: {snippet[:180]}",
        )

    # Query rg once per callee and prefer declaration/definition-looking matches.
    if callee in search_cache:
        matches = search_cache[callee]
    else:
        matches = []
        query = short if re.fullmatch(r"[A-Za-z_]\w*", short) else callee
        roots = [
            "tt_metal/hw/inc",
            "tt_metal/hw/ckernels",
            "tt_metal/tt-llk",
            "tt_metal/api",
            "tests",
            "models",
            "ttnn",
        ]
        cmd = [
            "rg",
            "-n",
            "--no-heading",
            "--glob",
            "*.h",
            "--glob",
            "*.hpp",
            "--glob",
            "*.cpp",
            "-w",
            query,
            *roots,
        ]
        try:
            proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=20)
            raw_matches = [line for line in proc.stdout.splitlines() if line.strip()]
            def score(line: str) -> tuple[int, int]:
                parts = line.split(":", 2)
                path = parts[0].replace("\\", "/") if parts else ""
                body = parts[2] if len(parts) >= 3 else ""
                stripped = body.strip()
                rank = 7
                is_call_signature = bool(
                    re.search(rf"\b{re.escape(query)}\s*(?:<[^;()]*>)?\s*\(", stripped)
                )
                is_comment = stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")
                if is_call_signature and not is_comment:
                    if re.match(rf"#\s*define\s+{re.escape(query)}\b", stripped):
                        rank = 0
                    elif re.search(r"\b(?:ALWI|FORCE_INLINE|inline|static|constexpr|template)\b", stripped):
                        rank = 1
                    elif "api/compute" in path:
                        rank = 2
                    else:
                        rank = 3
                elif stripped.startswith("#define"):
                    # macro body/comment mention, not a declaration of the callee
                    rank = 8
                elif is_call_signature and is_comment:
                    rank = 9
                else:
                    rank = 6
                return (rank, len(line))
            raw_matches.sort(key=score)
            matches = raw_matches[:12]
        except Exception:
            pass
        search_cache[callee] = matches

    if matches:
        first = matches[0]
        parts = first.split(":", 2)
        loc = f"{parts[0]}:{parts[1]}" if len(parts) >= 2 else first
        body = parts[2].strip() if len(parts) >= 3 else ""
        loc_clean = loc.replace("\\", "/")
        same_source = False
        try:
            same_source = Path(parts[0]).resolve() == Path(event.get("source", "")).resolve()
        except Exception:
            same_source = False
        if "#define" in body:
            classification = "macro helper (definition found; the macro expansion did not produce a referenced call declaration)"
        elif same_source:
            classification = "source-local kernel helper/template defined in the same kernel file, but not bound in this TU"
        elif "api/compute" in loc_clean:
            classification = "compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU)"
        elif "llk_api" in loc_clean or "ckernel_sfpu" in loc_clean:
            classification = "LLK/SFPU device helper (declaration/definition exists in LLK headers; call binding unresolved in this TU)"
        elif "dataflow" in loc_clean or "dfb" in loc_clean.lower():
            classification = "dataflow/DFB helper (declaration/definition in dataflow headers; call binding unresolved in this TU)"
        elif "experimental" in loc_clean or "test" in loc_clean or "models" in loc_clean or "ttnn" in loc_clean:
            classification = "kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU)"
        else:
            classification = "device helper/API found in repository headers, but call binding unresolved in this TU"
        return classification, f"evidence {loc}: {body[:150]}"
    if "get_arg" in callee:
        return (
            "named-argument accessor (get_arg / experimental kernel_args helper) whose macro/header declaration is not visible in this TU",
            f"source: {snippet[:180]}",
        )
    return (
        "unresolved identifier/macro call with no referenced declaration or repository definition found "
        "(missing generated header, macro expansion, or conditional compilation)",
        "source: " + snippet[:180],
    )

def run_unknown_audit(seed: int) -> dict:
    rows = _load_unknown_manifest()
    sample = _sample_unknown_units(rows, seed)
    targets = sample["targets"]
    captured = sample["captured"]
    entries_by_reason = sample["entries_by_reason"]
    verification_mismatches = []
    selected = {"unresolved-call": [], "experimental-unsupported": [], "unresolved-llk-api": []}
    duplicate_event_keys = {r: [] for r in targets}
    unique_site_count = {}

    for reason in targets:
        # Verify captured per-unit counts against the manifest.
        for unit, cap in captured.items():
            rel, arch, thread = unit
            mcount = None
            for row in rows:
                if (row[0], row[1], row[2]) == unit:
                    mcount = int(row[3].get(reason, 0))
                    break
            if mcount:
                got = int(cap["reasons"].get(reason, 0))
                if got != mcount:
                    verification_mismatches.append(
                        {"unit": list(unit), "reason": reason, "manifest": mcount, "captured": got}
                    )
        used_events = set()
        used_event_keys = set()
        # First pass: prefer distinct source sites (file:line:callee).
        for ri, ordinal in entries_by_reason[reason]:
            rel, arch, thread, counts = rows[ri]
            unit = (rel, arch, thread)
            cap = captured.get(unit)
            if cap is None:
                continue
            events = [e for e in cap["events"] if e["reason"] == reason]
            if ordinal >= len(events):
                continue
            event = dict(events[ordinal])
            event["unit"] = list(unit)
            event["ordinal_in_unit"] = ordinal
            event["manifest_count"] = int(counts.get(reason, 0))
            site_key = (
                event.get("site_file"),
                event.get("site_line"),
                event.get("site_column"),
                event.get("callee"),
                reason,
            )
            if site_key in used_event_keys:
                continue
            used_event_keys.add(site_key)
            used_events.add((unit, ordinal))
            selected[reason].append(event)
            if len(selected[reason]) >= targets[reason]:
                break
        # If the corpus has fewer distinct sites than requested (notably
        # unresolved-llk-api), fill the remaining sample deterministically from
        # distinct fallback call events and mark those rows as repeated sites.
        if len(selected[reason]) < targets[reason]:
            for ri, ordinal in entries_by_reason[reason]:
                rel, arch, thread, counts = rows[ri]
                unit = (rel, arch, thread)
                cap = captured.get(unit)
                if cap is None:
                    continue
                if (unit, ordinal) in used_events:
                    continue
                events = [e for e in cap["events"] if e["reason"] == reason]
                if ordinal >= len(events):
                    continue
                event = dict(events[ordinal])
                event["unit"] = list(unit)
                event["ordinal_in_unit"] = ordinal
                event["manifest_count"] = int(counts.get(reason, 0))
                site_key = (
                    event.get("site_file"),
                    event.get("site_line"),
                    event.get("site_column"),
                    event.get("callee"),
                    reason,
                )
                used_events.add((unit, ordinal))
                duplicate_event_keys[reason].append(site_key)
                selected[reason].append(event)
                if len(selected[reason]) >= targets[reason]:
                    break
        unique_site_count[reason] = len(
            {
                (e.get("site_file"), e.get("site_line"), e.get("site_column"), e.get("callee"))
                for e in selected[reason]
            }
        )
        if len(selected[reason]) < targets[reason]:
            verification_mismatches.append(
                {
                    "reason": reason,
                    "requested": targets[reason],
                    "selected": len(selected[reason]),
                    "note": "not enough captured fallback events",
                }
            )

    search_cache = {}
    classified = {}
    for reason, events in selected.items():
        classified[reason] = []
        for i, event in enumerate(events, 1):
            classification, evidence = _classify_unknown_event(event, search_cache)
            site_file = event.get("site_file", "")
            try:
                site_rel = str(Path(site_file).resolve().relative_to(REPO.resolve()))
            except Exception:
                site_rel = site_file
            classified[reason].append(
                {
                    "index": i,
                    "reason": reason,
                    "unit": event.get("unit"),
                    "arch": event.get("unit", ["", "", ""])[1] if event.get("unit") else event.get("arch"),
                    "thread": event.get("unit", ["", "", ""])[2] if event.get("unit") else event.get("thread"),
                    "site": f"{site_rel}:{event.get('site_line', 0)}",
                    "callee": event.get("callee") or "<tokens:" + " ".join(event.get("tokens", [])[:3]) + ">",
                    "classification": classification,
                    "evidence": evidence,
                    "snippet": event.get("snippet", ""),
                }
            )
    return {
        "total": {
            "unresolved-call": 39199,
            "experimental-unsupported": 1280,
            "unresolved-llk-api": 80,
        },
        "total_sum": 40559,
        "requested": targets,
        "selected": classified,
        "unique_site_counts": unique_site_count,
        "repeated_site_samples": {k: len(v) for k, v in duplicate_event_keys.items()},
        "verification_mismatches": verification_mismatches,
        "captured_units": len(captured),
        "captured_events": sum(len(c["events"]) for c in captured.values()),
    }


# ---------------------------------------------------------------------------
# Timing / RSS benchmark
# ---------------------------------------------------------------------------


def _timing_task(task: tuple[str, str, str]) -> dict:
    path, arch, thread = task
    cc, sfpi = _CC, _SFPI
    start = time.perf_counter()
    error = ""
    try:
        src = Path(path)
        args = cc.synth_args(str(src), arch, thread, sfpi)
        analyzer = cc.Analyzer(args, thread, arch, _table(cc, arch), str(src))
        analyzer.analyze_paths(max_paths=4)
        findings = analyzer.findings
    except Exception as exc:  # noqa: BLE001
        findings = []
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start
    return {
        "path": path,
        "arch": arch,
        "thread": thread,
        "seconds": elapsed,
        "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "pid": os.getpid(),
        "error": error,
        "error_findings": sum(1 for f in findings if f.severity == "error"),
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[min(len(ordered) - 1, rank - 1)]


def _discover_corpus_files() -> list[str]:
    spec = importlib.util.spec_from_file_location("run_compute_api_order_corpus", CORPUS_RUNNER)
    runner = importlib.util.module_from_spec(spec)
    sys.modules["run_compute_api_order_corpus"] = runner
    spec.loader.exec_module(runner)
    return sorted(str(p) for p in runner.discover(runner.DISCOVER_ROOTS))


def run_timing_benchmark(seed: int) -> dict:
    files = _discover_corpus_files()
    rng = random.Random(seed ^ 0x54494D45)
    sample = sorted(rng.sample(files, min(100, len(files))))
    tasks = [(path, arch, thread) for path in sample for arch in ARCHES for thread in THREADS]
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_JOBS, mp_context=mp.get_context("fork")
    ) as ex:
        for res in ex.map(_timing_task, tasks):
            results.append(res)
    per_arch = {}
    for arch in ARCHES:
        vals = [r for r in results if r["arch"] == arch and not r["error"]]
        times_ms = [r["seconds"] * 1000.0 for r in vals]
        per_arch[arch] = {
            "units": len(vals),
            "errors": sum(1 for r in results if r["arch"] == arch and r["error"]),
            "median_ms": statistics.median(times_ms) if times_ms else 0.0,
            "p95_ms": _percentile(times_ms, 0.95),
            "max_ms": max(times_ms) if times_ms else 0.0,
        }
    rss_by_pid = collections.defaultdict(int)
    for r in results:
        rss_by_pid[r["pid"]] = max(rss_by_pid[r["pid"]], r["rss_kib"])
    worker_peaks = sorted(v / 1024.0 for v in rss_by_pid.values())
    return {
        "files_sampled": len(sample),
        "units": len(results),
        "errors": sum(1 for r in results if r["error"]),
        "per_arch": per_arch,
        "worker_peak_rss_mib": worker_peaks,
        "worker_peak_rss_median_mib": statistics.median(worker_peaks) if worker_peaks else 0.0,
        "worker_peak_rss_max_mib": max(worker_peaks) if worker_peaks else 0.0,
        "worker_peak_rss_min_mib": min(worker_peaks) if worker_peaks else 0.0,
        "workers": len(worker_peaks),
    }


# ---------------------------------------------------------------------------
# Orchestration / report
# ---------------------------------------------------------------------------


_JOBS = 20


def _run_pool_map(func, items, jobs):
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=jobs, mp_context=mp.get_context("fork")
    ) as ex:
        return list(ex.map(func, items))


def run_mutation_campaign(seed: int, jobs: int) -> dict:
    cc, sfpi = _CC, _SFPI
    # 1. Baseline compilation/cleanliness and active preprocessor lines.
    baselines = _run_pool_map(_baseline_task, list(BASE_KERNELS), jobs)
    baseline_errors = []
    active_map = {}
    compiled_units = 0
    for b in baselines:
        active_map[b["base"]] = b["active"]
        compiled_units += len(b["compiled"])
        if b["errors"]:
            baseline_errors.extend([{"base": b["base"], **e} for e in b["errors"]])
    if baseline_errors:
        raise RuntimeError(f"baseline kernels are not compile-clean: {baseline_errors[:3]}")
    # 2. Generate and run invalid mutants.
    invalid_edits = generate_invalid_edits(cc, active_map)
    equiv_edits = generate_equivalent_edits(active_map, seed)
    invalid_results = _run_pool_map(_mutation_task, invalid_edits, jobs)
    equiv_results = _run_pool_map(_mutation_task, equiv_edits, jobs)

    compiled_invalid = [r for r in invalid_results if r["compiled"]]
    discarded_invalid = [r for r in invalid_results if not r["compiled"]]
    killed = [r for r in compiled_invalid if r["killed"]]
    survivors = [r for r in compiled_invalid if not r["killed"]]
    survivor_rows = []
    for r in survivors:
        survivor_rows.append(
            {
                "id": r["id"],
                "base": r["base"],
                "kind": r["kind"],
                "expected_rule": r["expected_rule"],
                "description": r["description"],
                "root_cause": _survivor_root_cause(r),
                "observed_rules": sorted({f["rule"] for f in r["error_findings"] if f.get("rule")}),
            }
        )
    survivors_with_errors = [r for r in survivors if r["error_findings"]]
    no_error_survivors = [r for r in survivors if not r["error_findings"]]
    loop_balance_no_error = [
        r for r in no_error_survivors
        if r["kind"] == "delete-line" and r["expected_rule"] == "dst-balance"
    ]
    compiled_equiv = [r for r in equiv_results if r["compiled"]]
    equiv_fp_findings = [
        f for r in compiled_equiv for f in r["error_findings"] if f.get("rule")
    ]
    equiv_fp_mutants = [r for r in compiled_equiv if r["error_findings"]]
    per_rule = {}
    for rule in ACTIVE_ERROR_RULES:
        gen = [r for r in invalid_results if r["expected_rule"] == rule]
        comp = [r for r in gen if r["compiled"]]
        kil = [r for r in comp if r["killed"]]
        per_rule[rule] = {
            "generated": len(gen),
            "compiled": len(comp),
            "killed": len(kil),
            "survivors": len(comp) - len(kil),
            "discarded": len(gen) - len(comp),
        }
    return {
        "base_kernels": list(BASE_KERNELS),
        "baseline_units_compiled": compiled_units,
        "baseline_events": len(BASE_KERNELS) * 6,
        "baseline_warnings": sum(b["warnings"] for b in baselines),
        "baseline_unknown_calls": sum(b["unknown_calls"] for b in baselines),
        "invalid_generated": len(invalid_edits),
        "invalid_compiled": len(compiled_invalid),
        "invalid_discarded": len(discarded_invalid),
        "invalid_discarded_ids": [r["id"] for r in discarded_invalid],
        "invalid_killed": len(killed),
        "invalid_survivors": len(survivors),
        "invalid_detected_any_error": len(killed) + len(survivors_with_errors),
        "survivors_with_other_errors": len(survivors_with_errors),
        "survivors_no_error": len(no_error_survivors),
        "survivors_loop_balance_conservatism": len(loop_balance_no_error),
        "invalid_detection_rate": (len(killed) / len(compiled_invalid)) if compiled_invalid else 0.0,
        "per_rule": per_rule,
        "survivors": survivor_rows,
        "equivalent_generated": len(equiv_edits),
        "equivalent_compiled": len(compiled_equiv),
        "equivalent_discarded": len(equiv_results) - len(compiled_equiv),
        "equivalent_units_compiled": sum(len(r["compiled_units"]) for r in compiled_equiv),
        "equivalent_error_fp_findings": len(equiv_fp_findings),
        "equivalent_error_fp_mutants": len(equiv_fp_mutants),
        "equivalent_fp_details": [
            {
                "id": r["id"],
                "base": r["base"],
                "findings": r["error_findings"],
            }
            for r in equiv_fp_mutants
        ],
        "equivalent_warnings": sum(r["warnings"] for r in compiled_equiv),
    }


def run_differential(seed: int, jobs: int) -> dict:
    kernels = generate_differential_kernels(seed)
    results = _run_pool_map(_differential_task, kernels, jobs)
    by_rule = {}
    for rule in ACTIVE_ERROR_RULES:
        rs = [r for r in results if rule in r["expected"]]
        by_rule[rule] = {
            "total": len(rs),
            "matched": sum(1 for r in rs if not r["mismatch"]),
            "mismatched": sum(1 for r in rs if r["mismatch"]),
            "unknown_skips": sum(1 for r in rs if r["unknown_calls"] > 0),
            "by_arch": {
                arch: {
                    "total": sum(1 for r in rs if r["arch"] == arch),
                    "matched": sum(1 for r in rs if r["arch"] == arch and not r["mismatch"]),
                    "unknown_skips": sum(
                        1 for r in rs if r["arch"] == arch and r["unknown_calls"] > 0
                    ),
                }
                for arch in ARCHES
            },
        }
    valid_results = [r for r in results if r["valid"]]
    mismatches = [r for r in results if r["mismatch"]]
    unknown_skips = [r for r in results if r["unknown_calls"] > 0]
    return {
        "total": len(results),
        "valid_total": len(valid_results),
        "buggy_total": len(results) - len(valid_results),
        "by_arch": {
            arch: {
                "total": sum(1 for r in results if r["arch"] == arch),
                "valid": sum(1 for r in results if r["arch"] == arch and r["valid"]),
                "buggy": sum(1 for r in results if r["arch"] == arch and not r["valid"]),
                "matched": sum(1 for r in results if r["arch"] == arch and not r["mismatch"]),
                "mismatched": sum(1 for r in results if r["arch"] == arch and r["mismatch"]),
                "unknown_skips": sum(
                    1 for r in results if r["arch"] == arch and r["unknown_calls"] > 0
                ),
            }
            for arch in ARCHES
        },
        "matched": sum(1 for r in results if not r["mismatch"]),
        "mismatched": len(mismatches),
        "mismatch_details": mismatches,
        "unknown_skips": len(unknown_skips),
        "unknown_skip_details": unknown_skips,
        "warnings": sum(1 for r in results if r["warnings"]),
        "by_rule": by_rule,
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds:.1f}s"


def render_report(
    seed: int,
    sfpi_version: str,
    checker_commit: str,
    mutation: dict,
    diff: dict,
    unknown: dict,
    timing: dict,
    generated_at: dt.datetime,
) -> str:
    lines = [
        "# Deep validation of the compute-kernel API ordering checker",
        "",
        f"- Generated: {generated_at.isoformat(timespec='seconds')}",
        f"- Checker commit: `{checker_commit}`",
        f"- Seed: `{seed}`",
        f"- Compiler: {sfpi_version}",
        f"- Architectures: {', '.join(ARCHES)}",
        f"- Threads: {', '.join(THREADS)}",
        "",
        "## Summary",
        "",
        "| Validation | Result |",
        "| --- | --- |",
        (
            f"| Compiling mutation campaign | {mutation['invalid_compiled']} invalid mutants compiled, "
            f"{mutation.get('invalid_detected_any_error', mutation['invalid_killed'])}/"
            f"{mutation['invalid_compiled']} error-detected "
            f"({mutation['invalid_killed']} exact-rule kills + "
            f"{mutation.get('survivors_with_other_errors', 0)} rule-label survivors caught under other rules); "
            f"{mutation['invalid_survivors']} rule-label survivors "
            f"({mutation.get('survivors_no_error', mutation['invalid_survivors'])} no-error, "
            f"{mutation.get('survivors_loop_balance_conservatism', 0)} from intentional loop-scoped DST-balance conservatism); "
            f"{mutation['invalid_discarded']} non-compiling discarded; "
            f"{mutation['equivalent_compiled']} equivalent mutants compiled with "
            f"{mutation['equivalent_error_fp_findings']} error findings |"
        ),
        (
            f"| Differential generator | {diff['matched']}/{diff['total']} labels matched, "
            f"{diff['mismatched']} mismatches, {diff['unknown_skips']} unknown-state skips |"
        ),
        (
            f"| Unknown-state audit | 30 unresolved-call + 15 experimental-unsupported + "
            f"15 unresolved-llk-api sites sampled from {unknown['total_sum']} corpus fallback calls |"
        ),
        (
            "| Timing / peak RSS | "
            + "; ".join(
                f"{arch}: median {timing['per_arch'][arch]['median_ms']:.1f} ms, "
                f"p95 {timing['per_arch'][arch]['p95_ms']:.1f} ms, "
                f"max {timing['per_arch'][arch]['max_ms']:.1f} ms"
                for arch in ARCHES
            )
            + f"; worker peak RSS median {timing['worker_peak_rss_median_mib']:.1f} MiB, "
            f"max {timing['worker_peak_rss_max_mib']:.1f} MiB |"
        ),
        "",
        f"Generated at {generated_at.isoformat(timespec='seconds')} against the committed checker "
        f"and rule table (no checker/rule-source changes were made for this validation).",
        "",
        "## 1. Compiling mutation campaign",
        "",
        f"- Base real corpus kernels: **{len(mutation['base_kernels'])}** "
        f"(all compiled and analyzed cleanly on {mutation['baseline_units_compiled']}/"
        f"{mutation['baseline_events']} WH/BH × 3-thread baseline units; "
        f"baseline advisory warnings {mutation['baseline_warnings']}, "
        f"unknown-state fallbacks {mutation['baseline_unknown_calls']}).",
        f"- Invalid mutants generated: **{mutation['invalid_generated']}**",
        f"- Invalid mutants compiled: **{mutation['invalid_compiled']}**",
        f"- Invalid mutants killed (expected rule reported on every expected architecture): "
        f"**{mutation['invalid_killed']}**",
        f"- Invalid mutants surviving: **{mutation['invalid_survivors']}**",
        f"- **Total error-detected: {mutation.get('invalid_detected_any_error', mutation['invalid_killed'])}/"
        f"{mutation['invalid_compiled']}** — "
        f"{mutation.get('survivors_with_other_errors', 0)} of the "
        f"{mutation['invalid_survivors']} rule-label survivors were still caught as errors "
        f"under `wrong-init`/`init-arg-mismatch` (included in the total).",
        f"- **No-error survivors: {mutation.get('survivors_no_error', mutation['invalid_survivors'])}**; "
        f"{mutation.get('survivors_loop_balance_conservatism', 0)} of them are intentional "
        f"loop-scoped DST-balance conservatism (loop-carried balance state is marked unknown "
        f"to avoid false positives).",
        f"- Non-compiling mutants discarded: **{mutation['invalid_discarded']}**",
        f"- Exact expected-rule detection rate over compiled invalid mutants: "
        f"**{mutation['invalid_detection_rate']:.2%}**",
        f"- Equivalent mutants generated/compiled/discarded: "
        f"**{mutation['equivalent_generated']} / {mutation['equivalent_compiled']} / "
        f"{mutation.get('equivalent_discarded', 0)}** "
        f"({mutation['equivalent_units_compiled']} compiled WH/BH × thread units analyzed)",
        f"- Equivalent-mutant error findings (false positives): "
        f"**{mutation['equivalent_error_fp_findings']}** across "
        f"{mutation['equivalent_error_fp_mutants']} mutants "
        f"(advisory warnings on equivalent mutants: {mutation['equivalent_warnings']})",
        "",
        "### Base corpus kernels",
        "",
        "| # | Kernel |",
        "| ---: | --- |",
    ]
    for i, base in enumerate(mutation["base_kernels"], 1):
        lines.append(f"| {i} | `{base}` |")
    lines += [
        "",
        "### Invalid mutants by active error rule",
        "",
        "| Rule | Generated | Compiled | Killed | Survivors | Discarded |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rule in ACTIVE_ERROR_RULES:
        d = mutation["per_rule"][rule]
        lines.append(
            f"| `{rule}` | {d['generated']} | {d['compiled']} | {d['killed']} | "
            f"{d['survivors']} | {d['discarded']} |"
        )
    lines += [
        "",
        "### Equivalent mutants",
        "",
        "The equivalent set uses only semantics-preserving single edits on the same base kernels: "
        "inserting `static_assert(true, ...)`, wrapping active call statements in `if (true) { ... }`, "
        "and wrapping active calls in `do { ... } while (0)`.  All compiled units are analyzed for "
        "error findings (the FP count above).",
        "",
        "### Survivors and root causes",
        "",
    ]
    if not mutation["survivors"]:
        lines.append("No survivors: every compiled invalid mutant was killed on both expected architectures.")
    else:
        groups = collections.Counter(
            (s["expected_rule"], s["root_cause"]) for s in mutation["survivors"]
        )
        lines += [
            "Survivors grouped by root cause:",
            "",
            "| Rule | Count | Root cause |",
            "| --- | ---: | --- |",
        ]
        for (rule, cause), count in groups.most_common():
            lines.append(f"| `{rule}` | {count} | {cause.replace('|', '/')} |")
        lines += [
            "",
            "Full survivor list:",
            "",
            "| ID | Rule | Base kernel | Mutation | Root cause |",
            "| --- | --- | --- | --- | --- |",
        ]
        for s in mutation["survivors"]:
            lines.append(
                f"| {s['id']} | `{s['expected_rule']}` | `{s['base']}` | "
                f"{s['description'].replace('|', '/')} | {s['root_cause'].replace('|', '/')} |"
            )
    if mutation["invalid_discarded_ids"]:
        lines += [
            "",
            f"Non-compiling mutant IDs (discarded before counting): {', '.join(mutation['invalid_discarded_ids'])}",
        ]
    lines += [
        "",
        "## 2. Seeded differential generator",
        "",
        f"- Total generated kernels: **{diff['total']}** "
        f"({diff['valid_total']} valid, {diff['buggy_total']} with one injected defect).",
        f"- Per architecture: " + "; ".join(
            f"{arch} {diff['by_arch'][arch]['total']} units "
            f"({diff['by_arch'][arch]['valid']} valid, {diff['by_arch'][arch]['buggy']} defect)"
            for arch in ARCHES
        ),
        f"- Matched labels: **{diff['matched']}/{diff['total']}**; "
        f"mismatches: **{diff['mismatched']}**; "
        f"unknown-state skips (`unknown_fallback_calls > 0`): **{diff['unknown_skips']}**.",
        "- Valid kernels exercise constexpr locals, `if constexpr`, runtime branches, loops, "
        "inline-bool startup guards, balanced DST/CB state, and constant-true `LLK_ASSERT`; "
        "defect kernels inject one defect covering each of the 11 active error rules.",
        "",
        "| Rule | Generated | Matched | Mismatched | Unknown-state skips | WH matched | BH matched |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rule in ACTIVE_ERROR_RULES:
        d = diff["by_rule"][rule]
        lines.append(
            f"| `{rule}` | {d['total']} | {d['matched']} | {d['mismatched']} | "
            f"{d['unknown_skips']} | {d['by_arch']['wormhole_b0']['matched']}/"
            f"{d['by_arch']['wormhole_b0']['total']} | "
            f"{d['by_arch']['blackhole']['matched']}/{d['by_arch']['blackhole']['total']} |"
        )
    lines += [
        "",
        f"Valid-kernel warning events recorded (excluded from error verdict labels): {diff['warnings']}.",
    ]
    if diff["mismatch_details"]:
        lines += [
            "",
            "### Differential mismatches",
            "",
            "| Kernel | Arch | Thread | Expected | Observed |",
            "| --- | --- | --- | --- | --- |",
        ]
        for m in diff["mismatch_details"]:
            lines.append(
                f"| {m['id']} | {m['arch']} | {m['thread']} | "
                f"{', '.join(m['expected']) or 'clean'} | {', '.join(m['observed']) or 'clean'} |"
            )
    if diff["unknown_skip_details"]:
        lines += [
            "",
            "### Differential unknown-state skips",
            "",
            "| Kernel | Arch | Thread | Expected | Observed | Unknown calls |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for m in diff["unknown_skip_details"][:100]:
            lines.append(
                f"| {m['id']} | {m['arch']} | {m['thread']} | "
                f"{', '.join(m['expected']) or 'clean'} | {', '.join(m['observed']) or 'clean'} | "
                f"{m['unknown_calls']} |"
            )
        if len(diff["unknown_skip_details"]) > 100:
            lines.append(f"| ... | | | | | {len(diff['unknown_skip_details'])-100} more |")
    lines += [
        "",
        "## 3. Unknown-state corpus audit",
        "",
        f"Corpus fallback total: **{unknown['total_sum']}** "
        f"(`unresolved-call`={unknown['total']['unresolved-call']}, "
        f"`experimental-unsupported`={unknown['total']['experimental-unsupported']}, "
        f"`unresolved-llk-api`={unknown['total']['unresolved-llk-api']}). "
        f"Deterministic event-index samples were drawn from the embedded per-unit corpus "
        f"manifest (seed `{seed}`), then the selected units were replayed with a runtime-only "
        f"`_mark_unknown` capture hook; verification mismatches: "
        f"**{len(unknown['verification_mismatches'])}**.",
        "",
        "| Reason | Requested | Sampled | Distinct (file,line,callee) | Repeated-site rows | Categories |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api"):
        rows = unknown["selected"][reason]
        cats = collections.Counter(r["classification"] for r in rows)
        cat_text = "; ".join(f"{k}: {v}" for k, v in cats.items())
        lines.append(
            f"| `{reason}` | {unknown['requested'][reason]} | {len(rows)} | "
            f"{unknown.get('unique_site_counts', {}).get(reason, '')} | "
            f"{unknown.get('repeated_site_samples', {}).get(reason, 0)} | {cat_text} |"
        )
    lines += [
        "",
        "Note: `unresolved-llk-api` has only two unit call sites / two header locations "
        "in the full 80-event corpus fallback set, so a 15-event sample necessarily "
        "repeats fallback events; the sampling code fills the requested count "
        "deterministically and marks the repeated rows rather than inventing sites.",
    ]
    for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api"):
        lines += [
            "",
            f"### Sampled {reason} sites",
            "",
            "| # | Arch | Thread | Site | Callee | Classification | Evidence |",
            "| ---: | --- | --- | --- | --- | --- | --- |",
        ]
        for r in unknown["selected"][reason]:
            lines.append(
                f"| {r['index']} | {r['arch']} | {r['thread']} | `{r['site']}` | "
                f"`{r['callee']}` | {r['classification'].replace('|', '/')} | "
                f"{r['evidence'].replace('|', '/')} |"
            )
    if unknown["verification_mismatches"]:
        lines += [
            "",
            "Unknown-audit verification mismatches:",
            "",
        ]
        for m in unknown["verification_mismatches"][:30]:
            lines.append(f"- `{m}`")
    lines += [
        "",
        "## 4. Timing and peak RSS",
        "",
        f"- Fixed random sample: **{timing['files_sampled']} corpus files** "
        f"(selected with seed `{seed}` from the 985 discovered files), "
        f"all three threads on both architectures = **{timing['units']} units** "
        f"(analysis errors: {timing['errors']}).",
        f"- Worker processes: {timing['workers']}; peak RSS per worker across the sample: "
        f"median **{timing['worker_peak_rss_median_mib']:.1f} MiB**, "
        f"min {timing['worker_peak_rss_min_mib']:.1f} MiB, "
        f"max **{timing['worker_peak_rss_max_mib']:.1f} MiB**.",
        "",
        "| Arch | Units | Median wall | p95 wall | Max wall | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch in ARCHES:
        d = timing["per_arch"][arch]
        lines.append(
            f"| {arch} | {d['units']} | {d['median_ms']:.1f} ms | {d['p95_ms']:.1f} ms | "
            f"{d['max_ms']:.1f} ms | {d['errors']} |"
        )
    lines += [
        "",
        "Per-worker peak RSS values (MiB, sorted): "
        + ", ".join(f"{v:.1f}" for v in timing["worker_peak_rss_mib"]),
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    global _JOBS, _CC, _SFPI, _SFPI_VERSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument(
        "--only",
        choices=("mutation", "differential", "unknown", "timing"),
        nargs="+",
        default=None,
        help="run only selected components (default: all)",
    )
    args = parser.parse_args(argv)
    _JOBS = max(1, args.jobs)
    _CC = _load_checker()
    _SFPI, _SFPI_VERSION = _find_sfpi(_CC)
    checker_commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    only = set(args.only) if args.only else {"mutation", "differential", "unknown", "timing"}
    started = time.time()
    results = {}
    if "mutation" in only:
        t0 = time.time()
        print("[deep-validation] compiling mutation campaign...", flush=True)
        results["mutation"] = run_mutation_campaign(args.seed, _JOBS)
        print(
            f"[deep-validation] mutations: {results['mutation']['invalid_compiled']} compiled, "
            f"{results['mutation']['invalid_killed']} killed, "
            f"{results['mutation']['invalid_survivors']} survivors, "
            f"equiv FP {results['mutation']['equivalent_error_fp_findings']} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "differential" in only:
        t0 = time.time()
        print("[deep-validation] differential generator...", flush=True)
        results["differential"] = run_differential(args.seed, _JOBS)
        print(
            f"[deep-validation] differential: {results['differential']['matched']}/"
            f"{results['differential']['total']} matched, "
            f"mismatches {results['differential']['mismatched']}, "
            f"unknown skips {results['differential']['unknown_skips']} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "unknown" in only:
        t0 = time.time()
        print("[deep-validation] unknown-state audit...", flush=True)
        results["unknown"] = run_unknown_audit(args.seed)
        print(
            f"[deep-validation] unknown audit: "
            f"{sum(len(v) for v in results['unknown']['selected'].values())} sites, "
            f"verification mismatches {len(results['unknown']['verification_mismatches'])} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "timing" in only:
        t0 = time.time()
        print("[deep-validation] timing / peak RSS benchmark...", flush=True)
        results["timing"] = run_timing_benchmark(args.seed)
        print(
            f"[deep-validation] timing: {results['timing']['units']} units, "
            f"{results['timing']['workers']} workers, "
            f"peak RSS max {results['timing']['worker_peak_rss_max_mib']:.1f} MiB "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    elapsed = time.time() - started
    payload = {
        "seed": args.seed,
        "sfpi_version": _SFPI_VERSION,
        "checker_commit": checker_commit,
        "elapsed_seconds": elapsed,
        **results,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json_output}", flush=True)
    if only == {"mutation", "differential", "unknown", "timing"}:
        report = render_report(
            args.seed,
            _SFPI_VERSION,
            checker_commit,
            results["mutation"],
            results["differential"],
            results["unknown"],
            results["timing"],
            dt.datetime.now(dt.timezone.utc),
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report)
        print(f"wrote {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
