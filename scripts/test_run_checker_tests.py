# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared checker-test runner."""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_checker_tests as runner  # noqa: E402

CONFIG = os.path.join(runner.REPO_ROOT, ".pre-commit-config.yaml")
BOOL_TEST = "scripts/test_check_bool_from_arithmetic.py"
HELPERS_TEST = "scripts/test_check_redefined_helpers.py"
LEGACY_TEST = "scripts/test_detect_legacy_device_op.py"
DEST_TEST = "tt_metal/tt-llk/infra/tests/test_check_dest_to_src_wait.py"


def test_one_checker_runs_only_its_suite():
    assert runner.tests_for(["scripts/check_bool_from_arithmetic.py"]) == [BOOL_TEST]
    assert runner.tests_for(["tt_metal/tt-llk/infra/check_mutex_balance.py"]) == [DEST_TEST]


def test_shared_helper_runs_each_suite_that_imports_it():
    assert runner.tests_for(["scripts/precommit_common.py"]) == [BOOL_TEST, HELPERS_TEST, LEGACY_TEST]


def test_python_import_loader_runs_each_suite_that_uses_it():
    assert runner.tests_for(["scripts/python_imports.py"]) == [
        "scripts/test_python_imports.py",
        "scripts/test_validate_no_global_torch_imports.py",
        "scripts/test_check_ttnn_test_imports.py",
        "scripts/test_check_import_layering.py",
        "scripts/test_check_unit_tests_do_not_import_models.py",
        "scripts/test_check_ttnn_tests_do_not_import_shared_helpers.py",
    ]


def test_torch_checker_runs_its_own_suite():
    assert runner.tests_for(["scripts/validate_no_global_torch_imports.py"]) == [
        "scripts/test_run_checker_tests.py",
        "scripts/test_validate_no_global_torch_imports.py",
    ]


def test_model_package_checker_runs_its_suite():
    assert runner.tests_for(["scripts/check_unit_tests_do_not_import_models.py"]) == [
        "scripts/test_python_imports.py",
        "scripts/test_check_ttnn_test_imports.py",
        "scripts/test_check_unit_tests_do_not_import_models.py",
    ]


def test_runner_change_runs_every_suite():
    assert runner.tests_for([runner.RUNNER]) == [test for test, _triggers in runner.CHECKS]


def test_no_paths_runs_every_suite():
    assert runner.tests_for([]) == [test for test, _triggers in runner.CHECKS]


def test_unrelated_path_runs_nothing():
    assert runner.tests_for(["tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel.h"]) == []


def test_pre_commit_config_runs_the_runner_and_layering_suites():
    assert runner.tests_for([".pre-commit-config.yaml"]) == [
        "scripts/test_run_checker_tests.py",
        "scripts/test_check_import_layering.py",
    ]


def test_layering_suite_runs_for_its_helper_and_tracer_notebook():
    suite = "scripts/test_check_import_layering.py"
    selected = runner.tests_for(["scripts/test_run_checker_tests.py"])
    assert "scripts/test_run_checker_tests.py" in selected
    assert suite in selected
    assert runner.tests_for(["ttnn/tutorials/ttnn_tracer_model.ipynb"]) == [suite]


def test_in_scope_symlink_runs_the_layering_suite():
    link = "models/demos/deepseek_v3_d_p/tests/didt/test_deepseek_v3_128k_matmul.py"
    assert os.path.islink(os.path.join(runner.REPO_ROOT, link))
    assert runner.tests_for([link]) == ["scripts/test_check_import_layering.py"]
    assert runner.tests_for(["models/demos/example.py"]) == []
    assert runner.tests_for(["ttnn/ttnn/device.py"]) == []
    pattern = _files_regex()
    assert pattern.search(link)
    assert pattern.search(".pre-commit-config.yaml")
    assert pattern.search("ttnn/new_link.py")
    assert pattern.search("models/new_link.ipynb")
    body = _hook_body()
    assert "types: []" in body
    assert "types_or: [file, symlink]" in body


def test_absolute_path_is_repo_relative():
    path = os.path.join(runner.REPO_ROOT, "scripts/check_redefined_helpers.py")
    assert runner.tests_for([path]) == [HELPERS_TEST]


def test_main_invokes_pytest_on_the_selected_modules(monkeypatch):
    seen = {}

    def fake_call(cmd):
        seen["cmd"] = cmd
        return 0

    monkeypatch.setattr(runner.subprocess, "call", fake_call)
    assert runner.main(["scripts/precommit_common.py"]) == 0
    assert seen["cmd"] == [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--noconftest",
        BOOL_TEST,
        HELPERS_TEST,
        LEGACY_TEST,
    ]


def test_main_skips_pytest_when_nothing_matches(monkeypatch):
    def fake_call(cmd):
        raise AssertionError(cmd)

    monkeypatch.setattr(runner.subprocess, "call", fake_call)
    assert runner.main(["README.md"]) == 0


def _hook_body(hook_id="checker-tests"):
    lines = open(CONFIG).read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"- id: {hook_id}")
    body = []
    for line in lines[start + 1 :]:
        if line.lstrip().startswith("- id:") or line.startswith("- repo:"):
            break
        body.append(line)
    return "\n".join(body)


def _files_regex(hook_id="checker-tests"):
    """The hook's `files` pattern, as pre-commit compiles it (block indent stripped)."""
    body = _hook_body(hook_id).splitlines()
    for idx, line in enumerate(body):
        stripped = line.strip()
        if stripped == "files: |":
            indent = len(body[idx + 1]) - len(body[idx + 1].lstrip(" "))
            parts = []
            for block_line in body[idx + 1 :]:
                if block_line.strip() and (len(block_line) - len(block_line.lstrip(" "))) < indent:
                    break
                parts.append(block_line[indent:])
            return re.compile("\n".join(parts))
        if stripped.startswith("files:"):
            return re.compile(stripped[len("files:") :].strip())
    raise AssertionError(f"hook {hook_id!r} has no files filter")


def test_hook_receives_every_trigger_path():
    """pass_filenames is on, and the filter names every path the runner dispatches on."""
    body = _hook_body()
    assert "entry: python3 scripts/run_checker_tests.py" in body
    assert "pass_filenames: true" in body
    pattern = _files_regex()
    for test, triggers in runner.CHECKS:
        assert pattern.search(test), test
        for path in triggers:
            assert pattern.search(path), path
    assert not pattern.search("tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel.h")
    assert not pattern.search("scripts/check_format_field_mask.py")


def test_forbidden_imports_job_files_run_that_suite():
    suite = "scripts/test_check_forbidden_imports_job.py"
    for path in (
        suite,
        ".github/workflows/all-static-checks.yaml",
        ".torrentci/jobs/Lint/static-checks.yaml",
        ".torrentci/jobs/Gates/shadow-merge-gate.yaml",
    ):
        assert runner.tests_for([path]) == [suite]


def test_import_hooks_leave_tt_metal_tests_to_the_count_job():
    sample = "tests/tt_metal/tt_metal/test_example.py"
    for hook_id in (
        "check-ttnn-test-imports",
        "check-torch-imports-in-ttnn",
    ):
        assert not _files_regex(hook_id).search(sample), hook_id
    # A target-only edit can live anywhere, so the layering hook still receives this path.
    assert _files_regex("check-import-layering").search(sample)


def test_import_checkers_watch_the_shared_loader():
    for hook_id in (
        "check-import-layering",
        "check-ttnn-test-imports",
        "check-torch-imports-in-ttnn",
    ):
        assert _files_regex(hook_id).search("scripts/python_imports.py"), hook_id


def test_ttnn_test_imports_use_one_hook():
    text = open(CONFIG).read()
    assert text.count("\n    - id: check-ttnn-test-imports\n") == 1
    assert "\n    - id: check-unit-tests-do-not-import-models\n" not in text
    assert "\n    - id: check-ttnn-tests-do-not-import-shared-helpers\n" not in text
    body = _hook_body("check-ttnn-test-imports")
    assert "entry: python3 scripts/check_ttnn_test_imports.py" in body
    assert "pass_filenames: true" in body
    assert "pass_filenames: false" not in body
    pattern = _files_regex("check-ttnn-test-imports")
    for path in (
        "tests/ttnn/unit_tests/foo.py",
        "tests/ttnn/integration.py",
        "scripts/check_ttnn_test_imports.py",
        "scripts/check_unit_tests_do_not_import_models.py",
        "scripts/check_ttnn_tests_do_not_import_shared_helpers.py",
        "scripts/python_imports.py",
    ):
        assert pattern.search(path), path
    assert not pattern.search("ttnn/ttnn/device.py")
    assert not pattern.search("models/demos/bert/bert.py")


def test_torch_imports_hook_matches_ttnn_python_and_checker():
    """The torch-import hook matches ttnn/ttnn/*.py, its own script, and the shared loader."""
    body = _hook_body("check-torch-imports-in-ttnn")
    assert "entry: python3 scripts/validate_no_global_torch_imports.py" in body
    assert "pass_filenames: true" in body
    assert "pass_filenames: false" not in body
    pattern = _files_regex("check-torch-imports-in-ttnn")
    for path in (
        "ttnn/ttnn/__init__.py",
        "ttnn/ttnn/device.py",
        "ttnn/ttnn/operations/unary.py",
        "scripts/validate_no_global_torch_imports.py",
        "scripts/python_imports.py",
    ):
        assert pattern.search(path), path
    for path in (
        "ttnn/cpp/ttnn/device.cpp",
        "ttnn/tutorials/basic_python/ttnn_intro.ipynb",
        "models/demos/bert/bert.py",
        "tests/ttnn/unit_tests/foo.py",
        "scripts/check_ttnn_test_imports.py",
        "scripts/check_redefined_helpers.py",
    ):
        assert not pattern.search(path), path
