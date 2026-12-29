#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compiling mutation tests for the compute API ordering checker.

Valid Wormhole and Blackhole compute kernels are mutated with the mistake
classes the checker is meant to catch.  Every mutant is first compiled with the
real SFPI RISC-V compiler; non-compiling mutants are discarded instead of being
counted as detections.  Semantics-preserving equivalent mutants must stay
clean (zero false positives).

Run directly:
    TT_METAL_SFPI_ROOT=... python3 tt_metal/tt-llk/infra/tests/test_compute_api_order_mutations.py
Or through pytest:
    python3 -m pytest --noconftest tt_metal/tt-llk/infra/tests/test_compute_api_order_mutations.py -q
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFRA = HERE.parent
REPO = HERE.parents[3]
CHECKER = INFRA / "check_compute_api_order.py"
PRELUDE = INFRA / "compute_api_order_prelude.h"
ARCHES = ("wormhole_b0", "blackhole")
THREADS = ("UNPACK", "MATH", "PACK")

BASE_KERNEL = """\
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "llk_unpack_AB_api.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    add_init(0, 1);
    add_tiles(0, 1, 0, 0, 0);
    llk_unpack_AB_init<BroadcastType::COL>(0, 1);
    llk_unpack_AB<BroadcastType::COL>(0, 1, 0, 0);
    reconfig_data_format(1, 0);
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
    tilize_init<false>(0, 1, 16);
    tilize_block<false>(0, 1, 16);
    tilize_uninit(0, 16);
    tile_regs_acquire();
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
"""


@dataclasses.dataclass(frozen=True)
class Mutation:
    name: str
    old: str
    new: str
    expected_rule: str = ""
    expected_threads: tuple[str, ...] = ()
    equivalent: bool = False
    expect_noncompiling: bool = False
    description: str = ""

    def apply(self, source: str) -> str:
        if source.count(self.old) != 1:
            raise AssertionError(f"mutation {self.name} old text matched {source.count(self.old)} times")
        return source.replace(self.old, self.new, 1)


BUG_MUTATIONS = (
    Mutation(
        name="omit-add-init",
        old="    add_init(0, 1);\n",
        new="",
        expected_rule="missing-init",
        expected_threads=("MATH", "UNPACK"),
        description="omit the eltwise binary init before add_tiles",
    ),
    Mutation(
        name="swap-reconfig-order",
        old="    reconfig_data_format(1, 0);",
        new="    reconfig_data_format(0, 1);",
        expected_rule="operand-format-mismatch",
        expected_threads=("UNPACK",),
        description="swap matmul reconfiguration into natural order (#39199)",
    ),
    Mutation(
        name="drop-tilize-uninit",
        old="    tilize_uninit(0, 16);\n",
        new="",
        expected_rule="missing-uninit",
        expected_threads=("UNPACK", "PACK"),
        description="drop the tilize uninit",
    ),
    Mutation(
        name="mismatch-unpack-arg",
        old="    llk_unpack_AB_init<BroadcastType::COL>(0, 1);",
        new="    llk_unpack_AB_init<BroadcastType::ROW>(0, 1);",
        expected_rule="init-arg-mismatch",
        expected_threads=("UNPACK",),
        description="initialize BroadcastType::ROW but execute BroadcastType::COL",
    ),
    Mutation(
        name="drop-tile-regs-commit",
        old="    tile_regs_commit();\n",
        new="",
        expected_rule="dst-balance",
        expected_threads=("MATH",),
        description="drop tile_regs_commit on MATH",
    ),
    Mutation(
        name="drop-tile-regs-release",
        old="    tile_regs_release();\n",
        new="",
        expected_rule="dst-balance",
        expected_threads=("PACK",),
        description="drop tile_regs_release on PACK",
    ),
)

EQUIVALENT_MUTATIONS = (
    Mutation(
        name="constexpr-reconfig-args",
        old="    reconfig_data_format(1, 0);",
        new=(
            "    constexpr uint32_t mutation_src0 = 1;\n"
            "    constexpr uint32_t mutation_src1 = 0;\n"
            "    reconfig_data_format(mutation_src0, mutation_src1);"
        ),
        equivalent=True,
        description="pass the same reconfig operands through constexpr locals",
    ),
    Mutation(
        name="helper-wrapped-dst-pair",
        old=(
            "void kernel_main() {\n"
            "    compute_kernel_hw_startup(0, 1, 16);\n"
            "    add_init(0, 1);\n"
            "    add_tiles(0, 1, 0, 0, 0);\n"
            "    llk_unpack_AB_init<BroadcastType::COL>(0, 1);\n"
            "    llk_unpack_AB<BroadcastType::COL>(0, 1, 0, 0);\n"
            "    reconfig_data_format(1, 0);\n"
            "    matmul_init(0, 1);\n"
            "    matmul_tiles(0, 1, 0, 0, 0);\n"
            "    tilize_init<false>(0, 1, 16);\n"
            "    tilize_block<false>(0, 1, 16);\n"
            "    tilize_uninit(0, 16);\n"
            "    tile_regs_acquire();\n"
            "    tile_regs_commit();\n"
            "    tile_regs_wait();\n"
            "    tile_regs_release();\n"
            "}\n"
        ),
        new=(
            "ALWI void mutation_dst_pair() {\n"
            "    tile_regs_acquire();\n"
            "    tile_regs_commit();\n"
            "    tile_regs_wait();\n"
            "    tile_regs_release();\n"
            "}\n\n"
            "void kernel_main() {\n"
            "    compute_kernel_hw_startup(0, 1, 16);\n"
            "    add_init(0, 1);\n"
            "    add_tiles(0, 1, 0, 0, 0);\n"
            "    llk_unpack_AB_init<BroadcastType::COL>(0, 1);\n"
            "    llk_unpack_AB<BroadcastType::COL>(0, 1, 0, 0);\n"
            "    reconfig_data_format(1, 0);\n"
            "    matmul_init(0, 1);\n"
            "    matmul_tiles(0, 1, 0, 0, 0);\n"
            "    tilize_init<false>(0, 1, 16);\n"
            "    tilize_block<false>(0, 1, 16);\n"
            "    tilize_uninit(0, 16);\n"
            "    mutation_dst_pair();\n"
            "}\n"
        ),
        equivalent=True,
        description="move the balanced DST pair into a helper function",
    ),
)

NONCOMPILING_MUTATIONS = (
    Mutation(
        name="noncompiling-sentinel",
        old="    tile_regs_commit();\n",
        new="    tile_regs_commit(;\n",
        expect_noncompiling=True,
        description="syntactically broken; must be discarded by the compile filter",
    ),
)


def _checker():
    spec = importlib.util.spec_from_file_location("compute_api_order", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_api_order"] = module
    spec.loader.exec_module(module)
    module._configure_libclang(None)
    return module


def _find_sfpi():
    cc = _checker()
    return cc._find_sfpi(os.environ.get("TT_METAL_SFPI_ROOT") or os.environ.get("SFPI_ROOT"))


def compile_source(
    cc, sfpi: Path, source_text: str, arch: str, thread: str, workdir: Path, stem: str
) -> tuple[bool, str]:
    sfpi = Path(sfpi).resolve()
    workdir = Path(workdir).resolve()
    arch = str(arch)
    thread = str(thread)
    if arch not in frozenset(ARCHES):
        return False, f"unsupported architecture: {arch!r}"
    if thread not in frozenset(THREADS):
        return False, f"unsupported thread: {thread!r}"
    if not sfpi.is_dir():
        return False, "SFPI root is not a directory"
    compiler = (sfpi / "compiler" / "bin" / "riscv-tt-elf-g++").resolve()
    if not compiler.is_file():
        return False, "riscv-tt-elf-g++ not present"
    src = (workdir / f"{stem}_{arch}_{thread}.cpp").resolve()
    obj = (workdir / f"{stem}_{arch}_{thread}.o").resolve()
    if src.parent != workdir or obj.parent != workdir:
        return False, "source/output path escapes workdir"
    # Allowlisted architecture/thread select only fixed constants; all paths
    # crossing into subprocess.run are resolved Path objects above.
    if arch == "wormhole_b0":
        cpu, arch_define, dram, l1 = "tt-wh-tensix", "ARCH_WORMHOLE", 12, 64
    else:
        cpu, arch_define, dram, l1 = "tt-bh-tensix", "ARCH_BLACKHOLE", 8, 140
    if thread == "UNPACK":
        thread_flags = (
            "-DTRISC_UNPACK=1",
            "-DUCK_CHLKC_UNPACK",
            "-DCOMPILE_FOR_TRISC=0",
            "-DPROCESSOR_INDEX=2",
            "-DNAMESPACE=chlkc_unpack",
        )
    elif thread == "MATH":
        thread_flags = (
            "-DTRISC_MATH=1",
            "-DUCK_CHLKC_MATH",
            "-DCOMPILE_FOR_TRISC=1",
            "-DPROCESSOR_INDEX=3",
            "-DNAMESPACE=chlkc_math",
        )
    else:
        thread_flags = (
            "-DTRISC_PACK=1",
            "-DUCK_CHLKC_PACK",
            "-DCOMPILE_FOR_TRISC=2",
            "-DPROCESSOR_INDEX=4",
            "-DNAMESPACE=chlkc_pack",
        )
    src.write_text(source_text)
    proc = subprocess.run(
        [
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
            str(obj),
            *thread_flags,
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
            str(PRELUDE.resolve()),
            *cc._arch_include_flags(arch),
            f"-I{sfpi / 'include'}",
            str(src),
        ],
        shell=False,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.returncode == 0, (proc.stderr or "")[-800:]

def analyze_source(cc, sfpi: Path, source_text: str, arch: str, thread: str, workdir: Path, stem: str) -> list[dict]:
    src = workdir / f"{stem}_{arch}_{thread}.cpp"
    if not src.exists():
        src.write_text(source_text)
    args = cc.synth_args(str(src), arch, thread, sfpi)
    analyzer = cc.Analyzer(args, thread, arch, cc.RuleTable.load(arch), str(src))
    analyzer.analyze_paths(max_paths=4)
    return [f.as_json() for f in analyzer.findings]


def run_mutation_testing(verbose: bool = True) -> dict:
    cc = _checker()
    sfpi = _find_sfpi()
    if sfpi is None:
        raise RuntimeError("SFPI headers not found (set TT_METAL_SFPI_ROOT)")
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    if not compiler.is_file():
        raise RuntimeError(f"SFPI RISC-V compiler not found at {compiler}")
    summary = {
        "baseline_compiled": {},
        "bug_mutants": [],
        "equivalent_mutants": [],
        "noncompiling_mutants": [],
        "compiled_bug_mutants": 0,
        "discarded_bug_mutants": 0,
        "detected_bug_mutants": 0,
        "detection_rate": 0.0,
        "equivalent_checked": 0,
        "equivalent_false_positives": 0,
    }
    with tempfile.TemporaryDirectory(prefix="compute_api_order_mutations_") as td:
        workdir = Path(td)
        baseline_ok = True
        for arch in ARCHES:
            for thread in THREADS:
                ok, err = compile_source(cc, sfpi, BASE_KERNEL, arch, thread, workdir, "baseline")
                summary["baseline_compiled"][f"{arch}/{thread}"] = ok
                if not ok:
                    baseline_ok = False
                    if verbose:
                        print(f"BASELINE COMPILE FAILED {arch}/{thread}: {err}", file=sys.stderr)
                findings = analyze_source(cc, sfpi, BASE_KERNEL, arch, thread, workdir, "baseline")
                errors = [f for f in findings if f.get("severity") == "error"]
                if errors and verbose:
                    print(f"BASELINE FINDINGS {arch}/{thread}: {errors}", file=sys.stderr)
        if not baseline_ok:
            raise RuntimeError("valid base kernel did not compile for WH/BH; mutation test invalid")

        for mut in BUG_MUTATIONS:
            source = mut.apply(BASE_KERNEL)
            compiled_arch_threads = []
            for arch in ARCHES:
                for thread in THREADS:
                    ok, err = compile_source(cc, sfpi, source, arch, thread, workdir, mut.name)
                    if ok:
                        compiled_arch_threads.append((arch, thread))
            if not compiled_arch_threads:
                summary["discarded_bug_mutants"] += 1
                summary["bug_mutants"].append({"name": mut.name, "compiled": [], "detected": False, "discarded": True})
                continue
            summary["compiled_bug_mutants"] += 1
            detected_by_arch = {}
            for arch in ARCHES:
                arch_detected = False
                for thread in mut.expected_threads:
                    if (arch, thread) not in compiled_arch_threads:
                        continue
                    findings = analyze_source(cc, sfpi, source, arch, thread, workdir, mut.name)
                    if any(f.get("rule") == mut.expected_rule for f in findings):
                        arch_detected = True
                        if verbose:
                            print(f"DETECTED {mut.name} on {arch}/{thread}: {mut.expected_rule}")
                        break
                detected_by_arch[arch] = arch_detected
            detected = all(detected_by_arch.values())
            if detected:
                summary["detected_bug_mutants"] += 1
            summary["bug_mutants"].append(
                {
                    "name": mut.name,
                    "expected_rule": mut.expected_rule,
                    "description": mut.description,
                    "compiled": [f"{a}/{t}" for a, t in compiled_arch_threads],
                    "detected_by_arch": detected_by_arch,
                    "detected": detected,
                    "discarded": False,
                }
            )
            if verbose:
                print(f"{'PASS' if detected else 'FAIL'} bug mutant {mut.name} ({mut.expected_rule})")

        if summary["compiled_bug_mutants"]:
            summary["detection_rate"] = summary["detected_bug_mutants"] / summary["compiled_bug_mutants"]

        for mut in EQUIVALENT_MUTATIONS:
            source = mut.apply(BASE_KERNEL)
            summary["equivalent_checked"] += 1
            compiled = []
            false_positives = []
            for arch in ARCHES:
                for thread in THREADS:
                    ok, _err = compile_source(cc, sfpi, source, arch, thread, workdir, mut.name)
                    if not ok:
                        continue
                    compiled.append(f"{arch}/{thread}")
                    findings = analyze_source(cc, sfpi, source, arch, thread, workdir, mut.name)
                    errors = [f for f in findings if f.get("severity") == "error"]
                    if errors:
                        false_positives.append({"arch": arch, "thread": thread, "errors": errors})
            summary["equivalent_false_positives"] += len(false_positives)
            summary["equivalent_mutants"].append(
                {
                    "name": mut.name,
                    "description": mut.description,
                    "compiled": compiled,
                    "false_positives": false_positives,
                }
            )
            if verbose:
                print(
                    f"{'PASS' if not false_positives and compiled else 'FAIL'} equivalent mutant "
                    f"{mut.name}: {len(compiled)} compiled, {len(false_positives)} FP units"
                )

        for mut in NONCOMPILING_MUTATIONS:
            source = mut.apply(BASE_KERNEL)
            compiled_any = False
            for arch in ARCHES:
                for thread in THREADS:
                    ok, _err = compile_source(cc, sfpi, source, arch, thread, workdir, mut.name)
                    compiled_any = compiled_any or ok
            summary["noncompiling_mutants"].append(
                {"name": mut.name, "description": mut.description, "discarded": not compiled_any}
            )
            if verbose:
                print(f"{'PASS' if not compiled_any else 'FAIL'} non-compiling sentinel discarded")

    return summary


def _validate(summary: dict):
    assert summary["baseline_compiled"] and all(summary["baseline_compiled"].values())
    assert summary["discarded_bug_mutants"] == 0
    assert summary["compiled_bug_mutants"] == len(BUG_MUTATIONS)
    assert summary["detected_bug_mutants"] == summary["compiled_bug_mutants"]
    assert summary["detection_rate"] == 1.0
    assert summary["equivalent_checked"] == len(EQUIVALENT_MUTATIONS)
    assert summary["equivalent_false_positives"] == 0
    assert all(not m["false_positives"] and m["compiled"] for m in summary["equivalent_mutants"])
    assert all(m["discarded"] for m in summary["noncompiling_mutants"])


def test_mutation_testing_detects_buggy_and_keeps_equivalents_clean():
    try:
        summary = run_mutation_testing(verbose=False)
    except RuntimeError as exc:
        import pytest

        pytest.skip(str(exc))
    _validate(summary)
    assert summary["detection_rate"] == 1.0
    assert summary["equivalent_false_positives"] == 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the summary JSON")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    summary = run_mutation_testing(verbose=not args.quiet and not args.json)
    try:
        _validate(summary)
    except AssertionError as exc:
        print(f"mutation test validation failed: {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps(summary, indent=2))
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    elif not args.quiet:
        print(
            f"Mutation tests passed: {summary['detected_bug_mutants']}/{summary['compiled_bug_mutants']} "
            f"compiled bug mutants detected ({summary['detection_rate']:.0%}); "
            f"{summary['equivalent_checked']} equivalent mutants clean; "
            f"{len(summary['noncompiling_mutants'])} non-compiling mutant discarded"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
