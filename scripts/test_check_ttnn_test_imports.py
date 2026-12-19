# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_ttnn_test_imports.py."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_ttnn_test_imports as runner  # noqa: E402
import check_ttnn_tests_do_not_import_shared_helpers as helpers  # noqa: E402
import check_unit_tests_do_not_import_models as unit  # noqa: E402


def _setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    unit_tests = repo / "tests" / "ttnn" / "unit_tests"
    unit_tests.mkdir(parents=True)
    scripts = repo / "scripts"
    scripts.mkdir()
    unit_script = scripts / "check_unit_tests_do_not_import_models.py"
    helper_script = scripts / "check_ttnn_tests_do_not_import_shared_helpers.py"
    loader = scripts / "python_imports.py"
    combined = scripts / "check_ttnn_test_imports.py"
    for path in (unit_script, helper_script, loader, combined):
        path.write_text("# checker\n", encoding="utf-8")
    monkeypatch.setattr(unit, "_REPO_ROOT", repo)
    monkeypatch.setattr(unit, "_UNIT_TESTS", unit_tests)
    monkeypatch.setattr(unit, "_SCRIPT", unit_script.resolve())
    monkeypatch.setattr(unit, "_SHARED_LOADER", loader.resolve())
    monkeypatch.setattr(unit, "_RUNNER", combined.resolve())
    monkeypatch.setattr(helpers, "_REPO_ROOT", repo)
    monkeypatch.setattr(helpers, "_TTNN_TESTS", repo / "tests" / "ttnn")
    monkeypatch.setattr(helpers, "_SCRIPT", helper_script.resolve())
    monkeypatch.setattr(helpers, "_SHARED_LOADER", loader.resolve())
    monkeypatch.setattr(helpers, "_RUNNER", combined.resolve())

    def boom(path):
        raise AssertionError(f"parsed outside the combined runner: {path}")

    monkeypatch.setattr(unit, "read_python_bytes", boom)
    monkeypatch.setattr(helpers, "read_python_bytes", boom)
    return repo, unit_tests, unit_script, helper_script, loader, combined


def _count_reads(monkeypatch):
    reads = []
    real_read = runner.read_python_bytes

    def counting(path):
        reads.append(Path(path).resolve())
        return real_read(path)

    monkeypatch.setattr(runner, "read_python_bytes", counting)
    return reads


def test_unit_file_is_parsed_once_for_both_rules(tmp_path, monkeypatch, capsys):
    _repo, unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    both = unit_tests / "both.py"
    both.write_text(
        "from models.tt_transformers.models import Transformer\nimport models.common.utility_functions\n",
        encoding="utf-8",
    )
    reads = _count_reads(monkeypatch)

    assert runner.main([str(both)]) == 1
    assert reads == [both.resolve()]
    assert capsys.readouterr().out == (
        "tests/ttnn/unit_tests/ must not import models.demos or models.tt_transformers:\n"
        "tests/ttnn/unit_tests/both.py:1: from models.tt_transformers.models import ...\n"
        "tests/ttnn/ must not import shared helpers from models.common or models.perf:\n"
        "tests/ttnn/unit_tests/both.py:2: import models.common.utility_functions\n"
    )


def test_integration_file_keeps_the_helper_rule_only(tmp_path, monkeypatch, capsys):
    repo, _unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    integration = repo / "tests" / "ttnn" / "integration.py"
    integration.write_text("import models.demos\nimport models.perf\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(integration)]) == 1
    assert reads == [integration.resolve()]
    assert capsys.readouterr().out == (
        "tests/ttnn/ must not import shared helpers from models.common or models.perf:\n"
        "tests/ttnn/integration.py:2: import models.perf\n"
    )


def test_changed_unit_and_integration_files_are_parsed_once_each(tmp_path, monkeypatch, capsys):
    repo, unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    both = unit_tests / "both.py"
    both.write_text("import models.demos\n", encoding="utf-8")
    integration = repo / "tests" / "ttnn" / "integration.py"
    integration.write_text("import models.perf\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(integration), str(both)]) == 1
    assert reads == [integration.resolve(), both.resolve()]
    output = capsys.readouterr().out
    assert "tests/ttnn/unit_tests/both.py:1: import models.demos" in output
    assert "tests/ttnn/integration.py:1: import models.perf" in output
    assert "in the given files." not in output


def test_clean_unit_file_reports_both_rules(tmp_path, monkeypatch, capsys):
    _repo, unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    clean = unit_tests / "clean.py"
    clean.write_text("x = 1\n", encoding="utf-8")

    assert runner.main([str(clean)]) == 0
    assert capsys.readouterr().out == (
        "No models.demos or models.tt_transformers imports found in the given files.\n"
        "No shared-helper models imports found in the given files.\n"
    )


def test_unit_checker_edit_rescans_only_the_model_rule(tmp_path, monkeypatch, capsys):
    repo, unit_tests, unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    (unit_tests / "model_only.py").write_text("import models.demos\n", encoding="utf-8")
    (unit_tests / "helper_only.py").write_text("import models.perf\n", encoding="utf-8")
    integration = repo / "tests" / "ttnn" / "integration.py"
    integration.write_text("import models.perf\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(unit_script)]) == 1
    assert integration.resolve() not in reads
    assert all("unit_tests" in path.as_posix() for path in reads)
    output = capsys.readouterr().out
    assert "tests/ttnn/unit_tests/model_only.py:1: import models.demos" in output
    assert "import models.perf" not in output
    assert "under tests/ttnn/unit_tests/." not in output


def test_helper_checker_edit_rescans_only_the_helper_rule(tmp_path, monkeypatch, capsys):
    repo, unit_tests, _unit_script, helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    (unit_tests / "model_only.py").write_text("import models.demos\n", encoding="utf-8")
    (unit_tests / "helper_only.py").write_text("import models.perf\n", encoding="utf-8")
    (repo / "tests" / "ttnn" / "integration.py").write_text("import models.perf\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(helper_script)]) == 1
    assert len(reads) == 3
    output = capsys.readouterr().out
    assert "import models.demos" not in output
    assert output == (
        "tests/ttnn/ must not import shared helpers from models.common or models.perf:\n"
        "tests/ttnn/integration.py:1: import models.perf\n"
        "tests/ttnn/unit_tests/helper_only.py:1: import models.perf\n"
    )


def test_loader_or_runner_edit_applies_both_rules_once(tmp_path, monkeypatch, capsys):
    repo, unit_tests, _unit_script, _helper_script, loader, combined = _setup(tmp_path, monkeypatch)
    both = unit_tests / "both.py"
    both.write_text(
        "from models.tt_transformers.models import Transformer\nimport models.common.utility_functions\n",
        encoding="utf-8",
    )
    (repo / "tests" / "ttnn" / "integration.py").write_text("x = 1\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(loader)]) == 1
    assert reads.count(both.resolve()) == 1
    assert len(reads) == 2
    first = capsys.readouterr().out
    assert "from models.tt_transformers.models import ..." in first
    assert "import models.common.utility_functions" in first

    before = len(reads)
    assert runner.main([str(combined), str(both)]) == 1
    second = reads[before:]
    assert second.count(both.resolve()) == 1
    assert any(path.name == "integration.py" for path in second)
    again = capsys.readouterr().out
    assert "from models.tt_transformers.models import ..." in again
    assert "import models.common.utility_functions" in again


def test_parse_error_in_a_unit_file_is_reported_once(tmp_path, monkeypatch, capsys):
    _repo, unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    broken = unit_tests / "broken.py"
    broken.write_bytes(b"\xff\xfe")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(broken)]) == 1
    assert reads == [broken.resolve()]
    output = capsys.readouterr().out
    assert output.startswith("tests/ttnn/unit_tests/broken.py:1: failed to parse")
    assert output.count("failed to parse") == 1
    assert "must not import" not in output


def test_parse_error_outside_unit_tests_keeps_the_helper_header(tmp_path, monkeypatch, capsys):
    repo, _unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    broken = repo / "tests" / "ttnn" / "broken.py"
    broken.write_bytes(b"\xff\xfe")

    assert runner.main([str(broken)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("tests/ttnn/ must not import shared helpers from models.common or models.perf:\n")
    assert "tests/ttnn/broken.py:1: failed to parse" in output
    assert "models.demos" not in output


def test_full_audit_of_a_clean_tree_names_both_trees(tmp_path, monkeypatch, capsys):
    _repo, unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    (unit_tests / "clean.py").write_text("x = 1\n", encoding="utf-8")

    assert runner.main([]) == 0
    assert capsys.readouterr().out == (
        "No models.demos or models.tt_transformers imports found under tests/ttnn/unit_tests/.\n"
        "No shared-helper models imports found under tests/ttnn/.\n"
    )


def test_path_outside_tests_ttnn_scans_nothing(tmp_path, monkeypatch, capsys):
    repo, _unit_tests, _unit_script, _helper_script, _loader, _combined = _setup(tmp_path, monkeypatch)
    outside = repo / "models" / "x.py"
    outside.parent.mkdir()
    outside.write_text("import models.demos\nimport models.perf\n", encoding="utf-8")
    reads = _count_reads(monkeypatch)

    assert runner.main([str(outside)]) == 0
    assert reads == []
    assert capsys.readouterr().out == ""
