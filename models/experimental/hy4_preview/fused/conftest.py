# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Without the plugin the tests of the serving loop are SKIPPED, not collection errors.

The serving loop is the plugin's (tenstorrent/vllm-tt-plugin-hy4, package ``vllm_tt_plugin.hy4``); the modules that
held it here are shims (``serve/_plugin.py``), and a shim's import raises where the plugin is not found. A test
module that imports one, directly or through another module (``kv_store/manager.py``, ``serve/tests/
test_board_engine.py``), then fails at import: that one failure, and no other, is reported here as the module's
skip, with where the plugin was looked for. The decision is ``_plugin.find()``'s own (the module is skipped exactly
when the shim cannot be imported), so there is no second search to keep in step and no list of modules.
"""

import pytest

# (the fixed part of the ImportError serve/_plugin.py find() raises)
PLUGIN_NOT_FOUND = "(package vllm_tt_plugin.hy4) and was not found"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.outcome != "failed" or not isinstance(collector, pytest.Module):
        return
    text = str(report.longrepr)
    if PLUGIN_NOT_FOUND not in text:
        return
    looked = text.split("Looked in:", 1)[1].splitlines()[0].strip() if "Looked in:" in text else "nowhere"
    report.outcome = "skipped"
    report.longrepr = (
        str(collector.path),
        0,
        "Skipped: needs the serving loop of the plugin tenstorrent/vllm-tt-plugin-hy4 (vllm_tt_plugin.hy4), which "
        f"was not found: set HY4_PLUGIN to a checkout of it (looked in: {looked})",
    )
