#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the compute-kernel API ordering checker.

Run with:
    python3 -m pytest tt_metal/tt-llk/infra/tests/test_check_compute_api_order.py
or directly:
    python3 tt_metal/tt-llk/infra/tests/test_check_compute_api_order.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import clang.cindex as ci
import pytest
import yaml

HERE = Path(__file__).resolve().parent
INFRA = HERE.parent
REPO = HERE.parents[3]
CHECKER = INFRA / "check_compute_api_order.py"
RULES = INFRA / "compute_api_order_rules.yaml"
SFPU_RULES = INFRA / "compute_api_order_sfpu.yaml"
FIXTURES = HERE / "compute_api_order_fixtures"
SFPI_CANDIDATES = [
    REPO / "runtime" / "sfpi",
    Path("/opt/tenstorrent/sfpi"),
    Path("/opt/sfpi"),
]


def _load_checker():
    spec = importlib.util.spec_from_file_location("compute_api_order", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_api_order"] = module
    spec.loader.exec_module(module)
    module._configure_libclang(None)
    return module


def _sfpi():
    for env in ("TT_METAL_SFPI_ROOT", "SFPI_ROOT", "TT_METAL_SFPI_PATH"):
        value = os.environ.get(env)
        if value and (Path(value) / "include" / "sfpi.h").is_file():
            return Path(value)
    for p in SFPI_CANDIDATES:
        if (p / "include" / "sfpi.h").is_file():
            return p
    pytest.skip("SFPI headers not installed; set TT_METAL_SFPI_ROOT")


@pytest.fixture(scope="session")
def checker():
    return _load_checker()


@pytest.fixture(scope="session")
def tables(checker):
    return {arch: checker.RuleTable.load(arch) for arch in ("wormhole_b0", "blackhole")}


def analyze(checker, fixture: Path, arch: str, thread: str) -> list:
    table = checker.RuleTable.load(arch)
    args = checker.synth_args(str(fixture), arch, thread, _sfpi())
    analyzer = checker.Analyzer(args, thread, arch, table, str(fixture))
    analyzer.analyze_paths(max_paths=4)
    return analyzer.findings


def _captured_sfpi_entry(checker, sfpi: Path, fixture: Path, arch: str, thread: str) -> dict:
    """Build a captured SFPI g++ compile command for one fixture."""
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    if not compiler.is_file():
        pytest.skip("SFPI g++ not present")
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
    argv = [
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
        str(fixture) + ".o",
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
    ]
    argv += checker._arch_include_flags(arch)
    argv += [f"-I{sfpi / 'include'}", str(fixture)]
    return {"directory": str(REPO), "file": str(fixture), "arguments": argv}


CASES = [
    # (fixture, arch, thread, expected rule counts)
    ("ok_binary.cpp", "wormhole_b0", "MATH", {}),
    ("ok_binary.cpp", "wormhole_b0", "UNPACK", {}),
    ("missing_binary_init.cpp", "wormhole_b0", "MATH", {"missing-init": 1}),
    ("missing_binary_init.cpp", "wormhole_b0", "UNPACK", {"missing-init": 1}),
    ("mismatch_math_init.cpp", "wormhole_b0", "MATH", {"init-arg-mismatch": 1}),
    ("wrong_init_math.cpp", "wormhole_b0", "MATH", {"wrong-init": 1}),
    ("unknown_args.cpp", "wormhole_b0", "MATH", {}),
    ("if_constexpr.cpp", "wormhole_b0", "MATH", {}),
    ("ok_sfpu.cpp", "wormhole_b0", "MATH", {}),
    ("missing_sfpu_init.cpp", "wormhole_b0", "MATH", {"missing-init": 1}),
    ("missing_sfpu_init.cpp", "wormhole_b0", "UNPACK", {}),
    ("ok_tilize.cpp", "wormhole_b0", "UNPACK", {}),
    ("missing_tilize_uninit.cpp", "wormhole_b0", "UNPACK", {"missing-uninit": 1}),
    ("missing_tilize_uninit.cpp", "wormhole_b0", "PACK", {"missing-uninit": 1}),
    # #61146 is Blackhole-only: Wormhole's stride setup has no pack mode.
    ("reconfig_after_tilize_init.cpp", "wormhole_b0", "PACK", {}),
    ("history_59276_transpose_init.cpp", "wormhole_b0", "UNPACK", {}),
    ("history_59276_transpose_init.cpp", "wormhole_b0", "MATH", {}),
    ("history_59276_unpack_a_mismatch.cpp", "wormhole_b0", "UNPACK", {"init-arg-mismatch": 1}),
    ("history_39199_reconfig_order_mismatch.cpp", "wormhole_b0", "UNPACK", {"operand-format-mismatch": 1}),
    ("history_39199_reconfig_order_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("operand_format_binary_mismatch.cpp", "wormhole_b0", "UNPACK", {"operand-format-mismatch": 1}),
    ("operand_format_binary_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("operand_format_conditional_lambda_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("macro_local_const.cpp", "wormhole_b0", "UNPACK", {}),
    ("compile_time_args.cpp", "wormhole_b0", "UNPACK", {}),
    ("loop_conditional_init.cpp", "wormhole_b0", "UNPACK", {}),
    ("loop_conditional_init.cpp", "wormhole_b0", "MATH", {}),
    ("global_bool_startup.cpp", "wormhole_b0", "PACK", {}),
    ("ok_bcast.cpp", "wormhole_b0", "UNPACK", {}),
    ("ok_bcast.cpp", "wormhole_b0", "MATH", {}),
    ("missing_bcast_uninit.cpp", "wormhole_b0", "UNPACK", {"missing-uninit": 1}),
    ("missing_bcast_uninit.cpp", "wormhole_b0", "MATH", {"missing-uninit": 1}),
    ("missing_pack_untilize_uninit.cpp", "wormhole_b0", "PACK", {"missing-uninit": 1}),
    ("deprecated_copy_dest_values.cpp", "wormhole_b0", "MATH", {"deprecated-api": 1}),
    ("deprecated_local_init.cpp", "wormhole_b0", "MATH", {"deprecated-init": 1}),
    ("legacy_reg_api.cpp", "wormhole_b0", "MATH", {"deprecated-api": 2}),
    ("unpack_config_mismatch.cpp", "wormhole_b0", "UNPACK", {"init-arg-mismatch": 1}),
    ("loop_invariant_init.cpp", "wormhole_b0", "MATH", {"loop-invariant-init": 1}),
    # DST/CB window balance.
    ("dst_balance_ok.cpp", "wormhole_b0", "MATH", {}),
    ("dst_balance_ok.cpp", "wormhole_b0", "PACK", {}),
    ("dst_balance_missing_commit.cpp", "wormhole_b0", "MATH", {"dst-balance": 1}),
    ("dst_balance_unmatched_commit.cpp", "wormhole_b0", "MATH", {"dst-balance": 1}),
    ("dst_balance_missing_release.cpp", "wormhole_b0", "PACK", {"dst-balance": 1}),
    ("cb_balance_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("cb_balance_ok.cpp", "wormhole_b0", "PACK", {}),
    ("cb_balance_overpop.cpp", "wormhole_b0", "UNPACK", {"cb-balance": 1}),
    ("cb_balance_overpush.cpp", "wormhole_b0", "PACK", {"cb-balance": 1}),
    ("cb_balance_unknown_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("loop_balance_ok.cpp", "wormhole_b0", "UNPACK", {}),
    ("loop_balance_ok.cpp", "wormhole_b0", "MATH", {}),
    ("loop_balance_ok.cpp", "wormhole_b0", "PACK", {}),
    # Constant-folded LLK_ASSERT.
    ("llk_assert_true.cpp", "wormhole_b0", "MATH", {}),
    ("llk_assert_false.cpp", "wormhole_b0", "MATH", {"llk-assert-failed": 1}),
    ("llk_assert_runtime_ok.cpp", "wormhole_b0", "MATH", {}),
    # SFPU shared-register / address-mode clobber tracking.
    ("sfpu_clobber_exp_recip.cpp", "wormhole_b0", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_clobber_ok.cpp", "wormhole_b0", "MATH", {}),
    ("sfpu_bcast_col_clobber.cpp", "wormhole_b0", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_bcast_scalar_clobber.cpp", "wormhole_b0", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_topk_rand_clobber.cpp", "wormhole_b0", "MATH", {"sfpu-clobber": 1}),
    # Blackhole uses the *_impl LLK entry points; run the same contract there.
    ("ok_binary.cpp", "blackhole", "MATH", {}),
    ("ok_binary.cpp", "blackhole", "UNPACK", {}),
    ("missing_binary_init.cpp", "blackhole", "MATH", {"missing-init": 1}),
    ("mismatch_math_init.cpp", "blackhole", "MATH", {"init-arg-mismatch": 1}),
    ("wrong_init_math.cpp", "blackhole", "MATH", {"wrong-init": 1}),
    ("ok_tilize.cpp", "blackhole", "UNPACK", {}),
    ("missing_tilize_uninit.cpp", "blackhole", "UNPACK", {"missing-uninit": 1}),
    ("missing_tilize_uninit.cpp", "blackhole", "PACK", {"missing-uninit": 1}),
    ("reconfig_after_tilize_init.cpp", "blackhole", "PACK", {"wrong-init": 1}),
    ("history_59276_transpose_init.cpp", "blackhole", "UNPACK", {}),
    ("history_59276_transpose_init.cpp", "blackhole", "MATH", {}),
    ("history_59276_unpack_a_mismatch.cpp", "blackhole", "UNPACK", {"init-arg-mismatch": 1}),
    ("history_39199_reconfig_order_mismatch.cpp", "blackhole", "UNPACK", {"operand-format-mismatch": 1}),
    ("history_39199_reconfig_order_ok.cpp", "blackhole", "UNPACK", {}),
    ("operand_format_binary_mismatch.cpp", "blackhole", "UNPACK", {"operand-format-mismatch": 1}),
    ("operand_format_binary_ok.cpp", "blackhole", "UNPACK", {}),
    ("operand_format_conditional_lambda_ok.cpp", "blackhole", "UNPACK", {}),
    ("macro_local_const.cpp", "blackhole", "UNPACK", {}),
    ("compile_time_args.cpp", "blackhole", "UNPACK", {}),
    ("loop_conditional_init.cpp", "blackhole", "UNPACK", {}),
    ("loop_conditional_init.cpp", "blackhole", "MATH", {}),
    ("global_bool_startup.cpp", "blackhole", "PACK", {}),
    ("ok_bcast.cpp", "blackhole", "UNPACK", {}),
    ("missing_bcast_uninit.cpp", "blackhole", "MATH", {"missing-uninit": 1}),
    ("missing_pack_untilize_uninit.cpp", "blackhole", "PACK", {"missing-uninit": 1}),
    ("deprecated_copy_dest_values.cpp", "blackhole", "MATH", {"deprecated-api": 1}),
    ("deprecated_local_init.cpp", "blackhole", "MATH", {"deprecated-init": 1}),
    ("legacy_reg_api.cpp", "blackhole", "MATH", {"deprecated-api": 2}),
    ("unpack_config_mismatch.cpp", "blackhole", "UNPACK", {"init-arg-mismatch": 1}),
    ("loop_invariant_init.cpp", "blackhole", "MATH", {"loop-invariant-init": 1}),
    ("dst_balance_ok.cpp", "blackhole", "MATH", {}),
    ("dst_balance_ok.cpp", "blackhole", "PACK", {}),
    ("dst_balance_missing_commit.cpp", "blackhole", "MATH", {"dst-balance": 1}),
    ("dst_balance_missing_release.cpp", "blackhole", "PACK", {"dst-balance": 1}),
    ("cb_balance_ok.cpp", "blackhole", "UNPACK", {}),
    ("cb_balance_ok.cpp", "blackhole", "PACK", {}),
    ("cb_balance_overpop.cpp", "blackhole", "UNPACK", {"cb-balance": 1}),
    ("cb_balance_overpush.cpp", "blackhole", "PACK", {"cb-balance": 1}),
    ("cb_balance_unknown_ok.cpp", "blackhole", "UNPACK", {}),
    ("loop_balance_ok.cpp", "blackhole", "UNPACK", {}),
    ("loop_balance_ok.cpp", "blackhole", "MATH", {}),
    ("loop_balance_ok.cpp", "blackhole", "PACK", {}),
    ("llk_assert_false.cpp", "blackhole", "MATH", {"llk-assert-failed": 1}),
    ("llk_assert_true.cpp", "blackhole", "MATH", {}),
    ("sfpu_clobber_exp_recip.cpp", "blackhole", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_clobber_ok.cpp", "blackhole", "MATH", {}),
    ("sfpu_bcast_col_clobber.cpp", "blackhole", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_bcast_scalar_clobber.cpp", "blackhole", "MATH", {"sfpu-clobber": 1}),
    ("sfpu_topk_rand_clobber.cpp", "blackhole", "MATH", {"sfpu-clobber": 1}),
]


@pytest.mark.parametrize("fixture,arch,thread,expected", CASES)
def test_fixture(checker, fixture, arch, thread, expected):
    findings = analyze(checker, FIXTURES / fixture, arch, thread)
    got = {}
    for f in findings:
        got[f.rule] = got.get(f.rule, 0) + 1
    assert got == expected, "\n".join(str(f) for f in findings)


def test_blackhole_fast_tilize_fallback_has_no_false_positives(checker):
    """BH fast_tilize_init/uninit route through tilize_init/uninit in a runtime branch."""
    kernel = (
        REPO
        / "models/demos/deepseek_v3/tests/fused_op_unit_tests/moe/tilize_16x32/kernels/tilize_16x32_kernel.cpp"
    )
    if not kernel.is_file():
        pytest.skip("tilize_16x32 test kernel is not present")
    for thread in ("UNPACK", "MATH", "PACK"):
        findings = analyze(checker, kernel, "blackhole", thread)
        assert not findings, "\n".join(str(f) for f in findings)


def test_legacy_deprecated_calls_are_reported(checker):
    """A real kernel calling the deprecated copy_dest_values overload is reported."""
    kernel = (
        REPO
        / "ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/compute.cpp"
    )
    if not kernel.is_file():
        pytest.skip("moe_gate_mm kernel is not present")
    findings = analyze(checker, kernel, "wormhole_b0", "MATH")
    deprecated = [f for f in findings if f.rule == "deprecated-api"]
    assert any(f.op == "copy_dest_values" for f in deprecated), "\n".join(
        str(f) for f in findings
    )


def _find_call(cursor, name):
    if cursor.kind == ci.CursorKind.CALL_EXPR and cursor.referenced is not None:
        if cursor.referenced.spelling == name:
            return cursor
    for child in cursor.get_children():
        found = _find_call(child, name)
        if found is not None:
            return found
    return None


def test_sequence_rule_reports_unseated_packer(checker):
    """A tilize_init that does not freshly init the packer is a wrong-init (#52175)."""
    kernel = FIXTURES / "ok_tilize.cpp"
    table = checker.RuleTable.load("wormhole_b0")
    args = checker.synth_args(str(kernel), "wormhole_b0", "PACK", _sfpi())
    analyzer = checker.Analyzer(args, "PACK", "wormhole_b0", table, str(kernel))
    call = _find_call(analyzer.tu.cursor, "tilize_init")
    assert call is not None, "fixture does not call tilize_init"
    analyzer._check_sequence_rules(table.sequence_rules["tilize_init"], call, checker.State(), 0)
    assert any(f.rule == "wrong-init" for f in analyzer.findings)


def test_helper_local_constexpr_reduce_path_has_no_false_positive(checker):
    """groupnorm_sharded_v2 selects the FPU reduce through a helper-local constexpr."""
    kernel = (
        REPO
        / "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm_sharded_v2.cpp"
    )
    if not kernel.is_file():
        pytest.skip("groupnorm kernel is not present")
    for arch in ("wormhole_b0", "blackhole"):
        findings = analyze(checker, kernel, arch, "MATH")
        wrong = [f for f in findings if f.rule == "wrong-init"]
        assert not wrong, "\n".join(str(f) for f in wrong)


def test_61146_is_blackhole_only(checker):
    """Wormhole has no Tilize stride mode, so pack_reconfig after tilize_init is safe."""
    for arch, expected in (("wormhole_b0", 0), ("blackhole", 1)):
        findings = analyze(checker, FIXTURES / "reconfig_after_tilize_init.cpp", arch, "PACK")
        wrong = [f for f in findings if f.rule == "wrong-init"]
        assert len(wrong) == expected, (arch, [str(f) for f in findings])


def test_operand_format_mismatch_pair(checker):
    """#39199 / llk_asserts.rst: reconfig_data_format order must match matmul sources."""
    for arch in ("wormhole_b0", "blackhole"):
        bad = analyze(checker, FIXTURES / "history_39199_reconfig_order_mismatch.cpp", arch, "UNPACK")
        assert [f.rule for f in bad].count("operand-format-mismatch") == 1, [str(f) for f in bad]
        ok = analyze(checker, FIXTURES / "history_39199_reconfig_order_ok.cpp", arch, "UNPACK")
        assert not ok, [str(f) for f in ok]


def test_unresolved_call_and_experimental_init_are_conservative(checker):
    """Unresolved calls and experimental SAN-unsupported inits do not create false findings."""
    cases = [
        (
            "models/demos/gpt_oss/tt/fused_decode/kernels/lm_rescore_compute.cpp",
            "wormhole_b0",
            "PACK",
        ),
        (
            "tests/tt_metal/tt_metal/test_kernels/compute/sdpa_tail_reconciliation.cpp",
            "blackhole",
            "UNPACK",
        ),
    ]
    for rel, arch, thread in cases:
        kernel = REPO / rel
        if not kernel.is_file():
            pytest.skip(f"{rel} is not present")
        findings = [f for f in analyze(checker, kernel, arch, thread) if f.severity == "error"]
        assert not findings, (rel, arch, thread, [str(f) for f in findings])


def test_prelude_exposes_compile_time_args(checker):
    """Compute-only kernels see get_compile_time_arg_val and high arg indices resolve."""
    kernel = FIXTURES / "compile_time_args.cpp"
    for arch in ("wormhole_b0", "blackhole"):
        table = checker.RuleTable.load(arch)
        args = checker.synth_args(str(kernel), arch, "UNPACK", _sfpi())
        analyzer = checker.Analyzer(args, "UNPACK", arch, table, str(kernel))
        undeclared = [
            d for d in analyzer.parse_errors if "get_compile_time_arg_val" in str(getattr(d, "spelling", d))
        ]
        assert not undeclared, (arch, [str(d) for d in undeclared])
        analyzer.analyze_paths(max_paths=4)
        assert not analyzer.findings, (arch, [str(f) for f in analyzer.findings])


def test_tt_kernel_entry_across_arches_and_threads(checker):
    """A dedicated TT_KERNEL entry is found on WH/BH and all three threads."""
    kernel = FIXTURES / "tt_kernel_entry.cpp"
    for arch in ("wormhole_b0", "blackhole"):
        table = checker.RuleTable.load(arch)
        for thread in ("UNPACK", "MATH", "PACK"):
            args = checker.synth_args(str(kernel), arch, thread, _sfpi())
            analyzer = checker.Analyzer(args, thread, arch, table, str(kernel))
            analyzer.analyze_paths(max_paths=4)
            assert analyzer._entry_name == "compute", (arch, thread, analyzer._entry_name)
            assert not analyzer.findings, (arch, thread, [str(f) for f in analyzer.findings])


def test_every_finding_names_the_earlier_call(checker):
    for f in analyze(checker, FIXTURES / "mismatch_math_init.cpp", "wormhole_b0", "MATH"):
        assert f.earlier or f.rule in (
            "missing-init",
            "deprecated-init",
            "deprecated-api",
            "loop-invariant-init",
        )
        assert f.line > 0 and f.file


def test_all_rules_have_thread_and_citation(checker):
    raw = yaml.safe_load(RULES.read_text())
    valid_threads = {"UNPACK", "MATH", "PACK"}
    for entry in raw["operations"]:
        assert entry["thread"] in valid_threads, entry["id"]
        assert entry.get("citation"), entry["id"]
        assert entry.get("exu") in {"Unpack", "Fpu", "Sfpu", "Pack"}, entry["id"]
    for entry in raw.get("sfpu_extra_groups", []):
        assert entry.get("citation"), entry["id"]
    for entry in raw.get("sequence_rules", []):
        assert entry["thread"] in valid_threads, entry["id"]
        assert entry.get("citation"), entry["id"]
        assert entry["require_init"] in {op["id"] for op in raw["operations"]}, entry["id"]
    for entry in raw.get("assertion_rules", []):
        assert entry.get("citation"), entry["id"]
        assert entry.get("severity", "error") == "error", entry["id"]
    for entry in raw.get("balance_rules", []):
        assert entry["thread"] in valid_threads, entry["id"]
        assert entry.get("citation"), entry["id"]
    sfpu_state = raw.get("sfpu_state_rules", {})
    assert sfpu_state.get("resources"), "sfpu_state_rules must declare resources"
    for resource in ("vconst0", "vconst1", "vconst2", "sfpu_ctrl", "bcast_col"):
        assert resource in sfpu_state["resources"], resource
    for entry in sfpu_state.get("requirements", []):
        assert entry.get("citation") or entry["function"] in {
            "expm1_tile", "exp2_tile", "log_tile", "log1p_tile", "xielu_tile",
            "cbrt_tile", "erf_tile", "erfc_tile", "gelu_tile", "tanh_tile",
            "sqrt_tile", "rsqrt_tile", "snake_beta_tile",
        }, entry["function"]


def test_sfpu_yaml_is_current():
    spec = importlib.util.spec_from_file_location(
        "gen_compute_api_order_sfpu", INFRA / "gen_compute_api_order_sfpu.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_compute_api_order_sfpu"] = module
    spec.loader.exec_module(module)
    assert SFPU_RULES.read_text() == module.build_yaml(), (
        "compute_api_order_sfpu.yaml is stale; run "
        "python3 tt_metal/tt-llk/infra/gen_compute_api_order_sfpu.py"
    )


def _hook_model(arch: str) -> dict[str, dict[str, set[str]]]:
    """Parse SAN_HOOKs: operation -> {kind: {function names}, fields: ...}."""
    root = REPO / "tt_metal" / "hw" / "ckernels" / arch / "metal" / "llk_api"
    model: dict[str, dict[str, set[str]]] = {}
    hook_re = re.compile(r"SAN_HOOK\(\s*(init|execute|uninit|configure|reconfigure)\s*<\s*([A-Za-z0-9_]+)\s*>")
    for path in root.rglob("*.h"):
        text = path.read_text(errors="replace")
        for m in hook_re.finditer(text):
            kind, op = m.groups()
            # Walk back to the enclosing function name.
            head = text[: m.start()]
            idx = head.rfind("inline")
            seg = head[idx:] if idx >= 0 else head[-3000:]
            fm = re.search(r"inline\s+[^\n{;]*?\b([A-Za-z_]\w*)\s*\(", seg)
            fn = fm.group(1) if fm else ""
            entry = model.setdefault(op, {"init": set(), "execute": set(), "uninit": set(), "fields": set()})
            if kind in ("init", "execute", "uninit"):
                entry[kind].add(fn)
            body = text[m.start() : text.find(";", m.start())]
            entry["fields"].update(re.findall(r"StateVal<\s*(?:[A-Za-z0-9_]+::)*([A-Za-z0-9_]+)\s*>", body))
    return model


def test_sanitizer_operation_model_agrees(checker):
    """The table and the LLK Sanitizer must cover the same operations/functions."""
    raw = yaml.safe_load(RULES.read_text())
    by_id = {e["id"]: e for e in raw["operations"]}
    for arch in ("wormhole_b0", "blackhole"):
        model = _hook_model(arch)
        table = checker.RuleTable.load(arch)
        covered = set()
        for op in table.operations.values():
            entry = by_id.get(op.id)
            if entry is None:
                continue
            sanitizer_op = op.sanitizer_operation
            if not sanitizer_op:
                continue
            assert sanitizer_op in model, f"{arch}/{op.id}: {sanitizer_op} missing from SAN_HOOKs"
            hook = model[sanitizer_op]
            seen = {"init": set(), "execute": set(), "uninit": set()}
            for tr in op.transitions:
                seen["init"].add(tr.init_fn)
                seen["execute"].update(tr.execute_fns)
                seen["uninit"].update(tr.uninit_fns)
            for fn, evs in table.extra_events.items():
                for ev in evs:
                    if ev.op_id == op.id:
                        seen[ev.kind].add(fn)
            for kind in ("init", "execute", "uninit"):
                missing = hook[kind] - seen[kind]
                assert not missing, (
                    f"{arch}/{sanitizer_op}: table for {op.id} does not cover "
                    f"{kind} hook(s) {sorted(missing)}"
                )
                extra = seen[kind] - hook[kind]
                assert not extra, (
                    f"{arch}/{sanitizer_op}: table for {op.id} names {kind} "
                    f"function(s) {sorted(extra)} that the sanitizer does not hook"
                )
            covered.add(sanitizer_op)
        # Every sanitizer operation with init+execute hooks on this arch is
        # covered by some table entry or explicitly exempt (sanitizer_operation
        # null: SFPU, unpack-untilize, transpose_dest).
        for sanitizer_op, hooks in model.items():
            if not hooks["init"] or not hooks["execute"]:
                continue
            assert sanitizer_op in covered, f"{arch}: {sanitizer_op} is hooked but not in the rule table"


def test_deprecated_ids_exist_in_deprecations_json():
    raw = yaml.safe_load(RULES.read_text())
    deprecations = json.loads((REPO / ".github" / "deprecations.json").read_text())
    known = {d["id"] for d in deprecations.get("deprecations", [])}
    for dep in raw.get("deprecated_init_apis", []):
        assert dep["id"] in known, dep["id"]


def test_cli_compile_db(checker, tmp_path):
    sfpi = _sfpi()
    fixture = FIXTURES / "missing_binary_init.cpp"
    args = checker.synth_args(str(fixture), "wormhole_b0", "MATH", sfpi)
    db = tmp_path / "compile_commands.json"
    db.write_text(
        json.dumps([{"directory": str(REPO), "file": str(fixture), "arguments": args}])
    )
    out = tmp_path / "report.json"
    # Exercise the CLI argument path in-process: no OS command is constructed
    # from the compile database or any other external input.
    rc = checker.main(
        [
            "--compile-db",
            str(db),
            "--format",
            "json",
            "--output",
            str(out),
            "--sfpi",
            str(sfpi),
        ]
    )
    assert rc == 0
    payload = json.loads(out.read_text())
    assert payload["summary"]["by_rule"] == {"missing-init": 1}
    assert payload["units"] and payload["units"][0]["thread"] == "MATH"


def test_captured_log_and_compile_db_replay_prelude(checker, tmp_path):
    """Captured SFPI commands replay with the parse prelude and real flags."""
    sfpi = _sfpi()
    fixture = FIXTURES / "history_39199_reconfig_order_mismatch.cpp"
    entry = _captured_sfpi_entry(checker, sfpi, fixture, "wormhole_b0", "UNPACK")
    log = tmp_path / "build.log"
    log.write_text("    g++ compile cmd: " + " ".join(entry["arguments"]) + " (build.cpp:883)\n")
    db = tmp_path / "compile_commands.json"
    db.write_text(json.dumps([entry]))
    assert len(checker.entries_from_log(log)) == 1
    for name, mode in (("log", ["--log", str(log)]), ("db", ["--compile-db", str(db)])):
        out = tmp_path / f"{name}.json"
        rc = checker.main([*mode, "--sfpi", str(sfpi), "--format", "json", "--output", str(out)])
        assert rc == 0
        payload = json.loads(out.read_text())
        assert not payload["holes"], payload["holes"]
        assert payload["summary"]["by_rule"] == {"operand-format-mismatch": 1}
        assert payload["units"][0]["arch"] == "wormhole_b0"
        assert payload["units"][0]["thread"] == "UNPACK"


def test_corpus_runner_replays_captured_entry_arguments(checker, tmp_path):
    """The corpus runner must analyse captured entries with their own flags."""
    spec = importlib.util.spec_from_file_location(
        "run_compute_api_order_corpus", INFRA / "run_compute_api_order_corpus.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    sfpi = _sfpi()
    fixture = FIXTURES / "missing_sfpu_init.cpp"
    entry = _captured_sfpi_entry(checker, sfpi, fixture, "blackhole", "MATH")
    path, arch, thread, fjson, meta, error = runner._run_one(
        ("entry", "blackhole", "MATH", entry), str(sfpi), max_paths=4
    )
    assert error is None, error
    assert (path, arch, thread) == (str(fixture), "blackhole", "MATH")
    assert [f["rule"] for f in fjson] == ["missing-init"]
    assert meta["entry"] == "kernel_main"


def test_cli_log_entry_translation(checker, tmp_path):
    """A captured SFPI g++ line becomes a clang analysis command."""
    sfpi = _sfpi()
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    if not compiler.is_file():
        pytest.skip("SFPI g++ not present")
    fixture = FIXTURES / "missing_sfpu_init.cpp"
    include_flags = []
    for d in checker._arch_include_flags("wormhole_b0"):
        include_flags.append(d)
    argv = [
        str(compiler),
        "-mcpu=tt-wh-tensix",
        "-std=c++17",
        "-DTENSIX_FIRMWARE",
        "-DTRISC_MATH=1",
        "-DUCK_CHLKC_MATH",
        "-DCOMPILE_FOR_TRISC=1",
        *include_flags,
        "-c",
        "-o",
        str(tmp_path / "out.o"),
        str(fixture),
    ]
    log = tmp_path / "build.log"
    log.write_text("    g++ compile cmd: " + " ".join(argv) + " (build.cpp:1)\n")
    entries = checker.entries_from_log(log)
    assert entries, "log entry was not translated"
    assert any("-include" in " ".join(e["arguments"]) for e in entries) or entries[0]["file"].endswith(
        fixture.name
    )


def test_corpus_report_separates_advisory_warnings(checker):
    """Warning-only rules must not dilute the error table's total or FP rate."""
    spec = importlib.util.spec_from_file_location(
        "run_compute_api_order_corpus", INFRA / "run_compute_api_order_corpus.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    findings = [
        checker.Finding(
            rule="missing-init",
            severity="error",
            file="/repo/kernel.cpp",
            line=1,
            column=1,
            thread="MATH",
            arch="wormhole_b0",
            message="missing init",
        ),
        checker.Finding(
            rule="loop-invariant-init",
            severity="warning",
            file="/repo/kernel.cpp",
            line=2,
            column=1,
            thread="MATH",
            arch="wormhole_b0",
            message="loop init",
        ),
    ]
    args = argparse.Namespace(
        threads=["MATH"],
        discover=True,
        roots=["ttnn"],
        kernel_files=1,
        from_json=None,
        compile_db=None,
        log=None,
    )
    triage = {
        "missing-init": {"true_positive": True},
        "loop-invariant-init": {"true_positive": False},
    }
    report = runner.render_report(
        ["wormhole_b0"],
        args,
        dt.datetime.now(dt.timezone.utc),
        findings,
        [],
        [{"file": "/repo/kernel.cpp"}],
        triage,
        1.0,
    )
    assert "## Error findings by rule" in report
    assert "| **Total** | **1** | **1** | **0** | **0** |" in report
    assert "## Advisory warnings (excluded from error totals)" in report
    assert "| `loop-invariant-init` | 1 | 0 | 1 | 0 |" in report


def test_cli_sarif_levels_and_unknown_counts(checker, tmp_path):
    """SARIF maps errors to error and loop-invariant-init to note; JSON counts unknown fallbacks."""
    sfpi = _sfpi()
    entries = []
    for fixture in ("missing_binary_init.cpp", "loop_invariant_init.cpp"):
        path = FIXTURES / fixture
        args = checker.synth_args(str(path), "wormhole_b0", "MATH", sfpi)
        entries.append({"directory": str(REPO), "file": str(path), "arguments": args})
    db = tmp_path / "compile_commands.json"
    db.write_text(json.dumps(entries))
    sarif_out = tmp_path / "report.sarif"
    rc = checker.main(
        ["--compile-db", str(db), "--format", "sarif", "--output", str(sarif_out), "--sfpi", str(sfpi)]
    )
    assert rc == 0
    payload = json.loads(sarif_out.read_text())
    assert payload["version"] == "2.1.0"
    results = payload["runs"][0]["results"]
    levels = {r["ruleId"]: r["level"] for r in results}
    assert levels["missing-init"] == "error"
    assert levels["loop-invariant-init"] == "note"
    assert all(r["locations"][0]["physicalLocation"]["region"]["startLine"] >= 1 for r in results)

    json_out = tmp_path / "report.json"
    rc = checker.main(
        ["--compile-db", str(db), "--format", "json", "--output", str(json_out), "--sfpi", str(sfpi)]
    )
    assert rc == 0
    jpayload = json.loads(json_out.read_text())
    assert "unknown_calls" in jpayload
    assert "unknown_call_reasons" in jpayload
    assert all("unknown_calls" in unit for unit in jpayload["units"])


def test_unknown_fallback_count_reaches_corpus_report(checker):
    """The corpus Markdown and JSON expose the exact unknown-state fallback count."""
    spec = importlib.util.spec_from_file_location(
        "run_compute_api_order_corpus", INFRA / "run_compute_api_order_corpus.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    units = [
        {
            "file": "/repo/kernel.cpp",
            "unknown_calls": 2,
            "unknown_call_reasons": {"unresolved-call": 2},
        },
        {
            "file": "/repo/other.cpp",
            "unknown_calls": 1,
            "unknown_call_reasons": {"experimental-unsupported": 1},
        },
    ]
    args = argparse.Namespace(
        threads=["MATH"],
        discover=True,
        roots=["ttnn"],
        kernel_files=2,
        from_json=None,
        compile_db=None,
        log=None,
    )
    report = runner.render_report(
        ["wormhole_b0"],
        args,
        dt.datetime.now(dt.timezone.utc),
        [],
        [],
        units,
        {},
        1.0,
    )
    assert "- Calls hitting unknown-state fallback: 3" in report
    assert "unresolved-call=2" in report
    assert "experimental-unsupported=1" in report


def test_balance_and_clobber_rule_details(checker):
    """New rule findings carry structured detail for triage and SARIF properties."""
    dst = analyze(checker, FIXTURES / "dst_balance_missing_commit.cpp", "wormhole_b0", "MATH")
    assert len(dst) == 1 and dst[0].rule == "dst-balance"
    assert dst[0].detail["balance"] == "dst_window"
    cb = analyze(checker, FIXTURES / "cb_balance_overpop.cpp", "wormhole_b0", "UNPACK")
    assert len(cb) == 1 and cb[0].rule == "cb-balance"
    assert cb[0].detail["cbid"] == 0 and cb[0].detail["requested"] == 2
    clobber = analyze(checker, FIXTURES / "sfpu_clobber_exp_recip.cpp", "wormhole_b0", "MATH")
    assert len(clobber) == 1 and clobber[0].rule == "sfpu-clobber"
    assert clobber[0].detail["resource"] in {"vconst0", "vconst1", "vconst2"}
    assert clobber[0].detail["owner"] == "recip_tile_init"
    assertion = analyze(checker, FIXTURES / "llk_assert_false.cpp", "wormhole_b0", "MATH")
    assert len(assertion) == 1 and assertion[0].rule == "llk-assert-failed"
    assert assertion[0].detail["assert_message"] == "false condition"


def test_do_while_zero_macro_wrapper_preserves_loop_balance(checker, tmp_path):
    """A `do { ... } while (0)` statement-macro wrapper is not a repeating loop."""
    src = tmp_path / "do_while_zero.cpp"
    src.write_text(
        """
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    add_init(0, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        do { add_tiles(0, 1, 0, 0, 0); tile_regs_commit(); } while (0);
        tile_regs_wait();
        do { tile_regs_release(); } while (0);
    }
}
"""
    )
    for arch in ("wormhole_b0", "blackhole"):
        for thread in ("MATH", "PACK"):
            findings = analyze(checker, src, arch, thread)
            assert not [f for f in findings if f.severity == "error"], findings


def test_sequential_loop_dst_balance_is_checked(checker, tmp_path):
    """A balanced earlier loop must not hide an intra-iteration DST error later."""
    src = tmp_path / "sequential_loop_dst.cpp"
    src.write_text(
        """
#include "api/compute/common.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
    }
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
    }
}
"""
    )
    findings = analyze(checker, src, "wormhole_b0", "MATH")
    assert [f.rule for f in findings if f.severity == "error"] == ["dst-balance"]


def test_clobber_after_conditional_init_is_reported(checker, tmp_path):
    """A later clobber invalidates an earlier conditional init match."""
    src = tmp_path / "conditional_clobber.cpp"
    src.write_text(
        """
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    matmul_init(0, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        if (i == 0) {
            matmul_init(0, 1);
        }
        copy_init(0);
        matmul_tiles(0, 1, 0, 0, 0);
    }
}
"""
    )
    findings = analyze(checker, src, "wormhole_b0", "MATH")
    errors = [f for f in findings if f.severity == "error"]
    assert any(f.rule == "wrong-init" for f in errors), errors


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
