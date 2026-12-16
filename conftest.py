# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import json
import os
import random
from datetime import datetime
from functools import partial
from operator import contains, eq, getitem

import numpy as np
import pytest
from loguru import logger

from tt_py_test_utils_common.ci_failure import DeterministicFailure, record_deterministic_failure

# The device / mesh_device fixtures, model-weight locators and fabric helpers that lived here drove devices through
# the ttnn Python API and are gone with it. What is left is generic: seeds, CI flags, device_params plumbing,
# command-line options, the silicon_arch_* parametrization and the reporting hooks.


@pytest.fixture(scope="function")
def reset_seeds():
    try:
        import torch

        torch.manual_seed(213919)
    except ImportError:
        pass
    np.random.seed(213919)
    random.seed(213919)

    yield


@pytest.fixture(scope="function")
def function_level_defaults(reset_seeds):
    yield


@pytest.fixture(scope="function")
def is_ci_env():
    if os.getenv("CI") == "true":
        return True
    return False


@pytest.fixture(scope="session")
def is_ci_v2_env():
    yield "TT_GH_CI_INFRA" in os.environ


@pytest.fixture(scope="function")
def device_params(request):
    # A copy of the indirect parametrization (@pytest.mark.parametrize("device_params", [...], indirect=True)), so a
    # consumer can pop keys without mutating the shared parametrize dict.
    return dict(getattr(request, "param", {}))


@pytest.fixture(scope="function")
def tracy_profile():
    from tracy import Profiler

    profiler = Profiler()

    profiler.enable()
    yield
    profiler.disable()


@pytest.fixture
def expect_error():
    """Use instead of pytest.raises. Adds info to the logs that these errors are expected,
    which helps automated CI log triaging. message must appear in the real device error
    text (the TT_FATAL line), since that's what the triager matches.

        with expect_error(RuntimeError, "Out of Memory"):
            ...
    """

    @contextlib.contextmanager
    def expect_error_(error, message):
        names = ", ".join(e.__name__ for e in (error if isinstance(error, tuple) else (error,)))
        logger.info(f'[EXPECTED_ERROR BEGIN] {names} message="{message}"')
        try:
            with pytest.raises(error, match=message) as exc_info:
                yield exc_info
        finally:
            logger.info(f'[EXPECTED_ERROR END] {names} message="{message}"')

    return expect_error_


###############################
# Modifying pytest hooks
###############################
ALL_ARCHS = set(
    [
        "grayskull",
        "wormhole_b0",
        "blackhole",
        "quasar",
    ]
)


def _didt_vf_sweep_freqs(value):
    """--didt-vf-sweep value: comma-separated AICLK MHz. Rejecting anything else at parse time keeps a test path written
    right after the bare flag (nargs="?") from being taken as the frequency list."""
    freqs = value.replace(" ", "").split(",")
    if not all(f.isdigit() and int(f) > 0 for f in freqs):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated AICLK MHz such as 800,1000,1350, got {value!r} "
            "(put the test path before --didt-vf-sweep, or give the flag a value)"
        )
    return value


def _vf_sweep_device_ids(value):
    """--vf-sweep-devices value: comma-separated device ids."""
    ids = value.replace(" ", "").split(",")
    if not ids or not all(d.isdigit() for d in ids):
        raise argparse.ArgumentTypeError(f"expected comma-separated device ids such as 5,17, got {value!r}")
    return value


def pytest_addoption(parser):
    # Default from ARCH_NAME (the tt-metal build/CI convention); ttnn.get_arch_name(), which asked the device, is gone.
    parser.addoption(
        "--tt-arch",
        choices=[*ALL_ARCHS],
        default=os.environ.get("ARCH_NAME"),
        help="Target arch, ex. grayskull, wormhole_b0, blackhole",
    )
    parser.addoption(
        "--pipeline-type",
        default="",
        help="Only `models_device_performance_bare_metal` should run `pytest_runtest_teardown`",
    )
    parser.addoption(
        "--device-id",
        type=int,
        default=0,
        help="Target device id",
    )
    parser.addoption(
        "--input-method",
        action="store",
        choices=["json", "cli"],
        default=None,
        help="Choose input method: 1) json or 2) cli",
    )
    parser.addoption(
        "--input-path",
        action="store",
        default="",
        help="Path to json file with inputs",
    )
    parser.addoption("--cli-input", action="store", default=None, help="Enter prompt if --input-method=cli")
    parser.addoption(
        "--didt-workload-iterations",
        action="store",
        default=None,
        help="Number of workload iterations to run for didt tests",
    )
    parser.addoption(
        "--determinism-check-interval",
        action="store",
        default=None,
        help="Check determinism every nth iteration",
    )
    parser.addoption(
        "--didt-vf-sweep",
        action="store",
        nargs="?",
        const="800,1000,1200,1350",
        default=None,
        type=_didt_vf_sweep_freqs,
        help="Run didt tests as a VF sweep: force AICLK (MHz, comma separated, run in this order; "
        "no value = 800,1000,1200,1350) for --sweep-iterations iterations each, through ARC messages",
    )
    parser.addoption(
        "--sweep-iterations",
        action="store",
        type=int,
        default=None,
        help="Iterations to run at each --didt-vf-sweep clock and VDD offset (default 1000)",
    )
    parser.addoption(
        "--enable-vdd-offsets",
        action="store_true",
        default=False,
        help="With --didt-vf-sweep: at every clock run the firmware's VCORE, then VDD forced to that VCORE +25 mV "
        "and +50 mV through ARC (without it, only the firmware's VCORE)",
    )
    parser.addoption(
        "--vf-sweep-devices",
        action="store",
        default=None,
        type=_vf_sweep_device_ids,
        help="With --didt-vf-sweep: force AICLK and VDD only on these devices (comma-separated device ids). The "
        "workload still runs on every device, the others at the firmware's clock and voltage. Default: every device",
    )
    parser.addoption(
        "--grid-size",
        action="store",
        default=None,
        help="Size of chip grid for the test to run on. Grid size is defined by number of cores in row x number of cores in column, e.g., 8x8",
    )
    parser.addoption(
        "--grid-origin",
        action="store",
        default=None,
        help="Logical core (x by y, e.g. 6x0) the --grid-size grid starts at; default 0x0. Supported by tests/didt "
        "test_deepseek_v3_128k_matmul (core-exclusion windows).",
    )


@pytest.fixture
def grid_size(request):
    """
    Fixture to set the chip grid size for the test to run on.
    If --grid-size is provided, it returns a tuple of integers (rows, columns).
    If not provided, it defaults to None.
    """
    grid_size_str = request.config.getoption("--grid-size")
    if grid_size_str:
        try:
            rows, cols = map(int, grid_size_str.split("x"))
            return (rows, cols)
        except ValueError:
            raise ValueError(f"Invalid grid size format: {grid_size_str}. Use format 'rows x cols'.")
    return None


@pytest.fixture
def grid_origin(request):
    """Logical (x, y) the --grid-size grid starts at, from --grid-origin XxY; None if not provided."""
    origin_str = request.config.getoption("--grid-origin")
    if origin_str:
        try:
            x, y = map(int, origin_str.split("x"))
            return (x, y)
        except ValueError:
            raise ValueError(f"Invalid grid origin format: {origin_str}. Use format 'XxY', e.g. 6x0.")
    return None


# Indicates the iteration interval at which determinism is verified for the op output
@pytest.fixture
def determinism_check_interval(request):
    iterations = request.config.getoption("--determinism-check-interval")
    if iterations is not None:
        # this will throw an error if bad value is passed
        return int(iterations)
    return -1


# Indicated the number of workload iterations to run within didt tests
@pytest.fixture
def didt_workload_iterations(request):
    iterations = request.config.getoption("--didt-workload-iterations")
    if iterations is not None:
        # this will throw an error if bad value is passed
        return int(iterations)
    # default is 100000
    return 100000


@pytest.fixture
def input_path(request):
    return request.config.getoption("--input-path")


def pytest_generate_tests(metafunc):
    """
    This is not a standard docstring.

    We will explain the non-standard fixtures that pytest_generate_tests is
    creating here.

    silicon_arch_name and silicon_arch_<ARCH_NAME>
    ----------------------------------------------

    This is how tests should be requesting accelerator architecture names.
    Tests which aim to run on silicon should request a silicon_arch_name
    fixture. Just that single fixture will parametrize the test to run on the
    provided architecture name from the command line through the --tt-arch
    option. The value of the fixture will be the string value of the
    architecture name. For example,

    @pytest.mark.post_commit
    def test_model_silicon(silicon_arch_name):
        # silicon_arch_name will be one of grayskull, wormhole_b0 etc.
        run_model_on_silicon(silicon_arch_name)
        ...

    If you want to restrict a test to only a specific architecture, you can
    provide an additional fixture in the form of silicon_arch_<ARCH_NAME>. This
    will limit the range of possible values for silicon_arch_name to only be
    ARCH_NAME.

    @pytest.mark.post_commit
    def test_model_silicon_grayskull_only(
        silicon_arch_name,
        silicon_arch_grayskull,
    ):
        # silicon_arch_name can only be grayskull or empty
        run_model_on_silicon(silicon_arch_name)
        ...

    If --tt-arch specifies an architecture that's not ARCH_NAME, the test will
    be skipped. We ensure skipping by providing an empty list parametrization
    for silicon_arch_name, and with the empty_parameter_set_mark config option
    for pytest, will skip any tests with an empty list parametrization.

    Note that you must provide silicon_arch_name as a fixture if you want to
    use the silicon_arch_<ARCH_NAME> fixture.

    Note that if tests want to use the ARCH value from the API, tests should
    create their own separate fixture which will convert the string value
    provided from silicon_arch_name into ARCH. We keep it as strings here
    because these fixtures will be used in tests which do not have access to
    any Python APIs.
    """

    tt_arch = metafunc.config.getoption("--tt-arch")

    silicon_arch_specific_fixture_name_to_avail_archs = {
        "silicon_arch_grayskull": set(
            [
                "grayskull",
            ]
        ),
        "silicon_arch_wormhole_b0": set(
            [
                "wormhole_b0",
            ]
        ),
        "silicon_arch_blackhole": set(
            [
                "blackhole",
            ]
        ),
    }

    check_uses_silicon_arch_specific_fixture = partial(contains, silicon_arch_specific_fixture_name_to_avail_archs)
    test_requested_silicon_arch_fixtures = tuple(
        filter(check_uses_silicon_arch_specific_fixture, metafunc.fixturenames)
    )
    is_test_requesting_specific_silicon_archs = len(test_requested_silicon_arch_fixtures) > 0
    get_archs_for_silicon_arch_specific_fixture = partial(getitem, silicon_arch_specific_fixture_name_to_avail_archs)
    test_requested_silicon_archs = ALL_ARCHS.intersection(
        *map(
            get_archs_for_silicon_arch_specific_fixture,
            test_requested_silicon_arch_fixtures,
        )
    )

    available_archs = test_requested_silicon_archs if is_test_requesting_specific_silicon_archs else ALL_ARCHS
    matches_user_requested_silicon_arch = partial(eq, tt_arch)
    available_archs = tuple(filter(matches_user_requested_silicon_arch, available_archs))

    uses_silicon_arch = "silicon_arch_name" in metafunc.fixturenames

    # sanity
    if is_test_requesting_specific_silicon_archs and not uses_silicon_arch:
        raise Exception(
            f"{metafunc.function} requesting a specific silicon target, but doesn't use silicon_arch_name fixture"
        )

    if uses_silicon_arch:
        metafunc.parametrize("silicon_arch_name", available_archs, scope="session")
        for test_requested_silicon_arch_fixture in test_requested_silicon_arch_fixtures:
            # The values of these arch-specific fixtures should not be used in
            # the test function, so use any parameters, like [True]
            metafunc.parametrize(test_requested_silicon_arch_fixture, [True], scope="session")

    input_method = metafunc.config.getoption("--input-method")
    if input_method == "json":
        json_path = metafunc.config.getoption("--input-path")
        if not json_path:
            raise ValueError("Please provide a valid JSON path using --input-path option.")
        with open(json_path, "r") as f:
            data = json.load(f)
        metafunc.parametrize("user_input", [data])
    elif input_method == "cli":
        cli_input = metafunc.config.getoption("--cli-input")
        if not cli_input:
            raise ValueError("Please provide input using --cli-input option.")
        metafunc.parametrize("user_input", [[cli_input]])


# Report stashing to get outcomes etc
phase_report_key = pytest.StashKey()


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    # execute all other hooks to obtain the report object
    outcome = yield
    rep = outcome.get_result()

    # store test results for each phase of a call, which can
    # be "setup", "call", "teardown"
    item.stash.setdefault(phase_report_key, {})[rep.when] = rep

    # Tell CI auto-retry that a re-run cannot fix this job (no-op unless CI_FAILURE_RECORDS is set)
    if rep.failed and call.excinfo is not None and call.excinfo.errisinstance(DeterministicFailure):
        record_deterministic_failure(f"{item.nodeid}: {call.excinfo.value}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    yield
    # Reset devices on test failure
    report = item.stash[phase_report_key]
    test_failed = report.get("call", None) and report["call"].failed
    if test_failed:
        # pci_ids may be set on the test item, or on its parent module node, by a device-opening fixture
        pci_ids = getattr(item, "pci_ids", None)
        if pci_ids is None and item.parent is not None:
            pci_ids = getattr(item.parent, "pci_ids", None)
        if pci_ids is not None:
            logger.info(f"In custom teardown, open device ids: {set(pci_ids)}")


@pytest.fixture(scope="function", autouse=True)
def record_test_timestamp(record_property):
    start_timestamp = datetime.strftime(datetime.now(), "%Y-%m-%dT%H:%M:%S%z")
    record_property("start_timestamp", start_timestamp)
    yield
    end_timestamp = datetime.strftime(datetime.now(), "%Y-%m-%dT%H:%M:%S%z")
    record_property("end_timestamp", end_timestamp)


def pytest_configure(config):
    xmlpath = config.option.xmlpath
    # https://github.com/tenstorrent/tt-metal/pull/18372
    # Only override the xmlpath if it's set, and we're in a CI env (GHA)
    # Problem: t3k unit tests run pytest multiple times overwriting the junit xml file each time, so the generated xml artifact only contains test case info from the last running testsuite.
    # Fix: when running in CI env, override config.option.xmlpath to rename the xml filepath to include timestamp, so that serial pytest invocations running in scripts do not clobber the junit xml test report
    if xmlpath and os.getenv("CI") == "true":
        # Get the dir and filename for the generated xml
        directory, filename = os.path.split(xmlpath)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Append timestamp to the end of the xml filename
        # This avoids clobbering the xml file when pytest is invoked multiple times during a test script
        new_filename = f"{os.path.splitext(filename)[0]}_{timestamp}{os.path.splitext(filename)[1]}"
        new_xmlpath = os.path.join(directory, new_filename)
        config.option.xmlpath = new_xmlpath
