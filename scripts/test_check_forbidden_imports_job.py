# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The check-forbidden-imports CI job stays a grep/count of tests/tt_metal."""

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB = os.path.join(REPO, ".github", "workflows", "all-static-checks.yaml")
TORRENT = os.path.join(REPO, ".torrentci", "jobs", "Lint", "static-checks.yaml")
GATE = os.path.join(REPO, ".torrentci", "jobs", "Gates", "shadow-merge-gate.yaml")
NOTE = "Grep/count of ttnn, tt_lib, and tt_eager under tests/tt_metal. Separate from the AST import checkers."
COUNTS = (
    "grep -Rnw 'tests/tt_metal' -e 'ttnn' | wc -l ) > 32",
    "grep -Rnw 'tests/tt_metal' -e 'tt_lib' | wc -l ) > 0",
    "grep -Rnw 'tests/tt_metal' -e 'tt_eager' | wc -l ) > 10",
)
AST_CHECKERS = (
    "python3 scripts/",
    "check_import_layering.py",
    "check_ttnn_test_imports.py",
    "check_unit_tests_do_not_import_models.py",
    "check_ttnn_tests_do_not_import_shared_helpers.py",
    "validate_no_global_torch_imports.py",
    "python_imports.py",
    "ast.parse",
    "tests/ttnn",
)


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _block(text, header, next_header):
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line == header)
    body = []
    for line in lines[start:]:
        if body and re.match(next_header, line):
            break
        body.append(line)
    return "\n".join(body)


def _assert_count_job(body, path):
    for count in COUNTS:
        assert body.count(count) == 1, path
    for checker in AST_CHECKERS:
        assert checker not in body, path


def test_github_job_counts_tt_metal_names():
    text = _read(GITHUB)
    assert text.count("\n  # " + NOTE + "\n") == 1
    body = _block(text, "  check-forbidden-imports:", r"^  [A-Za-z0-9-]+:$")
    assert body.startswith("  check-forbidden-imports:")
    assert "check-interleaved-addr-gen-usage" not in body
    _assert_count_job(body, GITHUB)


def test_torrentci_job_counts_tt_metal_names():
    text = _read(TORRENT)
    assert text.count("\n  # " + NOTE + "\n") == 1
    body = _block(text, "  - id: check-forbidden-imports", r"^  - id:")
    assert "check-symlinks-valid" not in body
    _assert_count_job(body, TORRENT)


def test_shadow_gate_schedules_the_count_job():
    text = _read(GATE)
    assert text.count("job: check-forbidden-imports") == 1
    assert "grep -Rnw" not in text
    for checker in AST_CHECKERS:
        assert checker not in text
