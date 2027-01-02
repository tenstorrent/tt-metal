# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import copy
import json
import dataclasses
import pprint
import shutil
import subprocess
import sys
import textwrap

from loguru import logger
import pytest

import ttnn
from tt_py_test_utils_common.metal_env_provider import shared_provider
from tt_py_test_utils_common.utils_for_testing import format_parametrize_id


@pytest.fixture(scope="session")
def metal_env_provider():
    """Device fixtures of the TTNN tests open devices in a MetalEnv, never in the process-default context."""
    provider = shared_provider()
    yield provider
    provider.release()


@pytest.fixture(scope="module")
def metal_env_released(metal_env_provider):
    """Releases the MetalEnv of this process, for a module whose tests run their device work in a new process, which
    would otherwise wait for the devices this process holds. Use it as pytestmark = pytest.mark.usefixtures(...) in a
    module none of whose tests opens a device itself; a test that also holds a device calls
    metal_env_provider.release() before it starts the process instead."""
    metal_env_provider.release()


@pytest.fixture
def default_context_process(metal_env_provider):
    """Runs Python code in a new process and returns its stdout, for tests of the API that has no MetalEnv.

    That API uses the process-default context, which in this process would keep the devices from the MetalEnv of every
    later test. The MetalEnv of this process is released first, so the test must not hold a device itself; otherwise
    the new process waits for the devices.
    """
    metal_env_provider.release()

    def run(code):
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, f"exit code {result.returncode}\n{result.stdout}\n{result.stderr}"
        return result.stdout

    return run


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked as slow")


def pytest_make_parametrize_id(config, val, argname):
    return format_parametrize_id(argname, val)


_TTNN_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))


def _is_in_ttnn_tests(item):
    try:
        return os.path.commonpath([_TTNN_TESTS_DIR, os.path.abspath(str(item.path))]) == _TTNN_TESTS_DIR
    except ValueError:
        return False


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if not config.option.collectonly:
        has_ttnn = any(_is_in_ttnn_tests(item) for item in items)
        has_other = any(not _is_in_ttnn_tests(item) for item in items)
        if has_ttnn and has_other:
            raise pytest.UsageError(
                "Cannot mix collected test files from tests/ttnn/ (which open devices in an explicit MetalEnv) "
                "with test files outside tests/ttnn/ (which use the process-default MetalContext) in the same "
                "pytest execution. This check applies to all collected files before -k/-m deselection because "
                "importing non-tests/ttnn/ modules can already initialize the process-default context and claim "
                "devices. Run them in separate pytest invocations."
            )

    yield

    if not ttnn.CONFIG.enable_fast_runtime_mode:
        return

    runslow = config.getoption("--runslow")
    skip_slow = pytest.mark.skip(reason="need --runslow option to run")

    logger.warning("Fast Runtime Mode is ON. Skipping tests tagged with @pytest.mark.requires_fast_runtime_mode_off")
    skip_unmarked = pytest.mark.skip(reason="Skipping test with requires_fast_runtime_mode_off")
    for item in items:
        if "requires_fast_runtime_mode_off" in item.keywords:
            logger.warning(f"Skipping {item}")
            item.add_marker(skip_unmarked)
        if "slow" in item.keywords:
            if not runslow:
                logger.warning(f"Skipping slow test {item}")
                item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def pre_and_post(request):
    original_config = ttnn.Config(ttnn.CONFIG)
    if ttnn.CONFIG_PATH is not None:
        ttnn.load_config_from_json_file(ttnn.CONFIG_PATH)
    if ttnn.CONFIG_OVERRIDES is not None:
        ttnn.load_config_from_dictionary(json.loads(ttnn.CONFIG_OVERRIDES))

    ttnn.graph.reset_comparison_records_data()

    # Every test gets a report_name so that report_path is defined: comparison mode records its global golden
    # comparison only then (ttnn/ttnn/decorators.py). A report requested without a name already carries this exact
    # name from the root ttnn_graph_report fixture, since derive_report_name is a pure function of the test id, so a
    # config reload above that spelled report_name as null resolves to the same directory.
    report_name = ttnn.CONFIG.report_name or ttnn.graph_report.derive_report_name(request.node.nodeid)
    with ttnn.manage_config("report_name", report_name):
        if ttnn.CONFIG.enable_logging:
            logger.debug(f"ttnn.CONFIG:\n{ttnn.CONFIG}")
            report_path = ttnn.CONFIG.report_path
            if report_path.exists():
                logger.warning(f"Removing existing log directory: {report_path}")
                shutil.rmtree(report_path)
        yield

    ttnn.tracer.disable_tracing()
    # Restore the live config IN PLACE. `ttnn.CONFIG` is a reference to the C++ `ttnn::CONFIG` global that device
    # operations and the tensor serializer read; rebinding the module attribute to the snapshot would leave every
    # later test (and `ttnn.manage_config`) mutating a detached Python-owned copy that the C++ side never sees.
    for key in ttnn.Config.keys():
        value = getattr(original_config, key)
        if getattr(ttnn.CONFIG, key) != value:
            setattr(ttnn.CONFIG, key, value)
