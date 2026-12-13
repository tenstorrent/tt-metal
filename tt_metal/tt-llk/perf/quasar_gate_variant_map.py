# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Pytest plugin: write the variant ids of every test id that ran to $LLK_PERF_GATE_VARIANT_MAP.<pid>.json.

Use it with ``--compile-producer --check-variant-collapse``, which hashes every id and builds
nothing. Each process (xdist worker) writes {node id: [variant ids]}; quasar_gate_select.py merges them.
An ELF lives in ``<artefacts>/<test name>/<variant id>/``, so this ties each test id to its ELFs.
The llk plugin clears the hashed ids after each test's report; this wrapper runs inside it, so
it reads them first.
"""

import json
import os

import pytest

RECORDS = {}


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return
    from helpers.test_config import TestConfig

    # A compile-only run ends a test with this skip; the llk plugin reports it as a pass.
    compiled = report.skipped and TestConfig.SKIP_JUST_FOR_COMPILE_MARKER in str(
        report.longrepr
    )
    if report.passed or compiled:
        RECORDS[item.nodeid] = list(TestConfig.HASHED_VARIANT_IDS)


def pytest_sessionfinish(session):
    if RECORDS:
        with open(
            f"{os.environ['LLK_PERF_GATE_VARIANT_MAP']}.{os.getpid()}.json", "w"
        ) as f:
            json.dump(RECORDS, f)
