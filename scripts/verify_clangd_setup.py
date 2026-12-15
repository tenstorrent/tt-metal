#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deterministically verify the generated clangd compile_commands.json.

Checks:
  1. compile_commands.json exists and parses as a non-empty JSON array.
  2. All expected index families are present (host C++, compute kernels,
     dataflow kernels, tt-llk WH/BH/QSR, hw/ckernels WH/BH/QSR).
  3. Every -I / -isystem include path in sampled entries from each family
     exists on disk.
  4. The configured compiler parses representative TUs with -fsyntax-only:
     - Strict zero-error checks on host C++ and all three tt-llk architectures.
     - Zero fatal errors and zero errors in the target TU / fake_kernels_target
       preludes on compute, dataflow, and hw/ckernels TUs (ignoring known
       upstream SFPI 8.5.0 sfpi_*.h and GCC-only endpoints.h diagnostics).
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ERROR_LINE_RE = re.compile(r"^(?P<path>[^:\n]+):\d+:\d+:\s*(?P<kind>fatal error|error):\s*(?P<msg>.*)$")

# Known upstream / GCC-only header diagnostics outside the clangd setup itself.
ALLOWED_EXTERNAL_ERROR_PATTERNS = (
    "/sfpi/include/sfpi_",
    "/tt_metal/hw/inc/api/dataflow/endpoints.h:",
)

ALLOWED_COMPILERS = ("clang++-20", "clang++-21", "clang++-23", "clang++")


def find_compiler():
    for name in ALLOWED_COMPILERS:
        path = shutil.which(name)
        if path:
            return path
    return None


def entry_argv(entry):
    if entry.get("arguments"):
        return list(entry["arguments"])
    if entry.get("command"):
        return shlex.split(entry["command"])
    return []


def extract_include_dirs(argv):
    dirs = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-I", "-isystem") and i + 1 < len(argv):
            dirs.append(argv[i + 1])
            i += 2
            continue
        if a.startswith("-I") and len(a) > 2:
            dirs.append(a[2:])
        elif a.startswith("-isystem") and len(a) > 8:
            dirs.append(a[8:])
        i += 1
    return dirs


def build_syntax_only_flags(argv):
    if not argv:
        return None
    # Strip compiler launcher (e.g. ccache) and compiler executable.
    i = 2 if os.path.basename(argv[0]) == "ccache" and len(argv) > 1 else 1
    out = []
    skip_next = {"-o", "-MF", "-MT", "-MQ"}
    drop_exact = {"-c", "-MD", "-MMD", "-MP"}
    while i < len(argv):
        a = argv[i]
        if a in skip_next:
            i += 2
            continue
        if a in drop_exact:
            i += 1
            continue
        out.append(a)
        i += 1
    out.append("-fsyntax-only")
    return out


def find_entry(entries, predicate):
    for entry in entries:
        if predicate(entry):
            return entry
    return None


def main():
    parser = argparse.ArgumentParser(description="Verify clangd compile_commands.json")
    parser.add_argument("--repo-root", required=True, help="Repository root directory")
    parser.add_argument("--compile-commands", required=True, help="Path to compile_commands.json")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    cdb_path = Path(args.compile_commands)

    if not cdb_path.exists():
        print(f"ERROR: compile_commands.json does not exist: {cdb_path}", file=sys.stderr)
        return 1

    with open(cdb_path, encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list) or not entries:
        print(f"ERROR: compile_commands.json is empty or not a JSON list: {cdb_path}", file=sys.stderr)
        return 1

    def rel_file(entry):
        try:
            return str(Path(entry["file"]).resolve().relative_to(repo_root))
        except ValueError:
            return entry["file"]

    by_rel = {rel_file(e): e for e in entries}

    # Required index families to verify presence + include path validity.
    families = [
        ("host C++", lambda e: rel_file(e).startswith("tt_metal/common/") and rel_file(e).endswith(".cpp")),
        ("compute kernel", lambda e: "-DCOMPILE_FOR_TRISC=1" in entry_argv(e) and rel_file(e).endswith(".cpp")),
        ("dataflow kernel", lambda e: "-DCOMPILE_FOR_BRISC=1" in entry_argv(e) and rel_file(e).endswith(".cpp")),
        ("tt-llk wormhole", lambda e: rel_file(e).startswith("tt_metal/tt-llk/tt_llk_wormhole_b0/")),
        ("tt-llk blackhole", lambda e: rel_file(e).startswith("tt_metal/tt-llk/tt_llk_blackhole/")),
        ("tt-llk quasar", lambda e: rel_file(e).startswith("tt_metal/tt-llk/tt_llk_quasar/")),
        ("hw/ckernels wormhole", lambda e: rel_file(e).startswith("tt_metal/hw/ckernels/wormhole_b0/")),
        ("hw/ckernels blackhole", lambda e: rel_file(e).startswith("tt_metal/hw/ckernels/blackhole/")),
        ("hw/ckernels quasar", lambda e: rel_file(e).startswith("tt_metal/hw/ckernels/quasar/")),
    ]

    errors = []
    sampled = {}
    for name, pred in families:
        entry = find_entry(entries, pred)
        if entry is None:
            errors.append(f"Missing compile_commands.json entries for family '{name}'")
            continue
        sampled[name] = entry
        cwd = Path(entry["directory"])
        for inc in extract_include_dirs(entry_argv(entry)):
            inc_path = Path(inc) if os.path.isabs(inc) else (cwd / inc)
            if not inc_path.is_dir():
                errors.append(f"[{name}] include dir does not exist: {inc_path} (from {rel_file(entry)})")

    # (label, entry, strict_zero_errors)
    smoke_targets = [
        ("host C++", sampled.get("host C++"), True),
        ("tt-llk wormhole", by_rel.get("tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_defs.h"), True),
        ("tt-llk blackhole", by_rel.get("tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel_defs.h"), True),
        ("tt-llk quasar", by_rel.get("tt_metal/tt-llk/tt_llk_quasar/common/inc/ckernel_defs.h"), True),
        ("dataflow kernel", by_rel.get("tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp"), False),
        ("compute kernel", by_rel.get("tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp"), False),
        (
            "hw/ckernels wormhole",
            by_rel.get("tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_math_common_api.h"),
            False,
        ),
    ]

    compiler_bin = find_compiler()
    if compiler_bin is None:
        print(f"ERROR: none of {ALLOWED_COMPILERS} found on PATH", file=sys.stderr)
        return 1

    for label, entry, strict in smoke_targets:
        if entry is None:
            errors.append(f"Smoke-test target not found in compile_commands.json: {label}")
            continue
        flags = build_syntax_only_flags(entry_argv(entry))
        work_dir = Path(entry["directory"]).resolve()
        if not work_dir.is_relative_to(repo_root):
            errors.append(f"Entry directory outside repo root for [{label}]: {work_dir}")
            continue
        proc = subprocess.run(
            [compiler_bin, *flags],
            cwd=str(work_dir),
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            continue
        output = proc.stderr or proc.stdout
        if strict:
            err_lines = [l for l in output.splitlines() if ERROR_LINE_RE.match(l)] or output.splitlines()[:15]
            errors.append(
                f"Syntax check failed for [{label}] ({rel_file(entry)}), exit {proc.returncode}:\n"
                + "\n".join(err_lines[:15])
            )
            continue
        unexpected = []
        for line in output.splitlines():
            m = ERROR_LINE_RE.match(line)
            if not m:
                continue
            if m.group("kind") == "fatal error":
                unexpected.append(line)
            elif not any(pat in line for pat in ALLOWED_EXTERNAL_ERROR_PATTERNS):
                unexpected.append(line)
        if unexpected:
            errors.append(f"Unexpected errors for [{label}] ({rel_file(entry)}):\n" + "\n".join(unexpected[:15]))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"[clangd_verify] PASSED: {len(entries)} compile commands, "
        f"{len(families)} families validated, {len(smoke_targets)} syntax checks OK."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
