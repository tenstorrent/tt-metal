# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reusable pytest plugin for the LLK test harness.

In-tree tests load this via ``tests/python_tests/conftest.py``.

Out-of-tree suites should **not** name this module. It is implementation, with
no stability promise; the supported entry point is the ``tt_llk_harness``
facade, which forwards here and is what
``docs/tests/getting_started.md`` §9 documents:

    sys.path.insert(0, str(llk_python_tests))
    pytest_plugins = ["tt_llk_harness.plugin"]

Test modules do not mutate ``sys.path``. ``pytest_configure`` prepends
``<rootdir>/python_tests`` when that directory exists so suite-local
packages (for example a ``goldens/`` tree) import like in-tree
``helpers``.

Set ``LLK_HOME`` to the tt-llk root if it cannot be inferred. Register extra
header ``-I`` dirs with ``TestConfig.add_include_dirs(...)`` and extra
``#include <foo.cpp>`` search dirs with ``add_src_include_dirs(...)`` (or a
``tests/helpers``-layout tree with ``add_helpers_tree``) — importing
``TestConfig`` from ``tt_llk_harness``, not from ``helpers.test_config``. They
are prepended so they win over in-tree metal/llk_api and ``helpers/src``
copies. ``TestConfig`` also accepts an absolute path as ``test_name`` for a C++
driver that lives outside ``tests/sources/``.
"""

import ast
import atexit
import collections
import contextlib
import datetime
import gc
import json
import logging
import os
import re
import signal
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import NoReturn, Optional

from helpers.chip_architecture import cli_flag_given
from helpers.harness_files import harness_files_root
from helpers.target_config import is_ttsim, simulator_path
from ttsim_error import parse_ttsim_error

# Gate on --run-simulator so a set simulator path doesn't force a ttsim init on silicon runs,
# and skip --compile-producer (it only compiles ELFs and never talks to a device). xdist workers
# inherit env vars but not the controller's argv, so trust the env var when PYTEST_XDIST_WORKER
# is set. simulator_path() reads TT_METAL_SIMULATOR, then TT_UMD_SIMULATOR_PATH.
_SIMULATOR_PATH = simulator_path() or None
_IS_XDIST_WORKER = "PYTEST_XDIST_WORKER" in os.environ
# A --forked child tears the module fixtures down after its one test: name its CSVs apart from its siblings'.
_WORKER_PID = os.getpid()
# Skips ttexalens after setup_build fills the paths, and the session-end perf combine.
_HARDWARE_FREE = os.environ.get("LLK_HARDWARE_FREE") == "1"
_SHOULD_RUN_SIMULATOR = _IS_XDIST_WORKER or (
    cli_flag_given("--run-simulator") and not cli_flag_given("--compile-producer")
)
if _SHOULD_RUN_SIMULATOR and is_ttsim(_SIMULATOR_PATH):
    from ttexalens import tt_exalens_init as _tt_exalens_init

    _tt_exalens_init.init_ttexalens(simulation_directory=_SIMULATOR_PATH)

# tt_llk_perf lives in tools/python, outside the test tree, so it goes on sys.path before the helpers import it.
# The harness's own copy, not LLK_HOME's: the two are one commit.
_TT_LLK_TOOLS_PYTHON = str(harness_files_root() / "tools" / "python")
if _TT_LLK_TOOLS_PYTHON not in sys.path:
    sys.path.insert(0, _TT_LLK_TOOLS_PYTHON)

import helpers.counters as counters
import helpers.order_processing as order_processing
import helpers.utils as utils_module
import helpers.variant_collapse_check as variant_collapse_check
import pytest
import torch
from helpers.chip_architecture import (
    ChipArchitecture,
    chip_architecture_detected,
    get_chip_architecture,
    no_simulator_architecture_error,
    pcie_architecture,
    simulator_architecture,
)
from helpers.device import LLKAssertException
from helpers.format_config import InputOutputFormat
from helpers.logger import configure_logger, logger
from helpers.perf.core import (
    CODE_SHIFTS,
    PerfConfig,
    PerfReport,
    combine_perf_reports,
)
from helpers.simulation_server import SimulationServer, pid_alive
from helpers.test_config import BuildMode, TestConfig, process_coverage_run_artefacts
from ttexalens import check_context, tt_exalens_init
from ttexalens.tt_exalens_lib import get_tensix_state

_sim_server: Optional[SimulationServer] = None
# xdist worker: PID of the controller's simulation host.
_sim_host_pid: Optional[int] = None
# xdist worker: set in pytest_configure, raised from pytest_runtest_setup.
# pytest.exit during configure looks like a worker crash, and xdist respawns
# the worker until --max-worker-restart.
_worker_fatal: Optional[str] = None
_SIM_SERVER_DIR_KEY = "llk_sim_server_dir"
_SIM_HOST_PID_KEY = "llk_sim_host_pid"


# This is a workaround for this issue: https://github.com/tenstorrent/tt-exalens/issues/958
# In a nutshell, everything except Tensix GPRs is accessible over NoC; TensixState.fetch reads GPRs
# from a BRISC-made L1 copy instead (silicon only).
# Quasar is a no-op: ttexalens has no Tensix register description yet
# (hardware/quasar/device.py raises NotImplementedError).
def override_gprs_used_by_tensix_dump():
    if get_chip_architecture() == ChipArchitecture.QUASAR:
        return
    context = check_context()
    for device_id in context.devices.keys():
        context.devices[
            device_id
        ].get_tensix_registers_description().general_purpose_registers = []


@atexit.register
def _stop_sim_server():
    """atexit handler to ensure the simulation host is stopped on process exit."""
    global _sim_server
    if _sim_server is not None:
        tt_exalens_init.cleanup_global_context()
        _sim_server.stop()
        _sim_server = None


def _fatal_signal_handler(signum, frame):
    """Convert fatal signals into KeyboardInterrupt.

    If raised during _wait_until_ready, the existing except KeyboardInterrupt
    block will wait for the server to become ready before stopping it, preventing
    orphaned emulator sessions. Outside the wait loop, it propagates like Ctrl+C
    and pytest handles teardown normally (via pytest_sessionfinish / atexit).
    """
    raise KeyboardInterrupt


# Ensure the simulation host is stopped on SIGTERM/SIGQUIT so the emulator
# session is released. Without this, `kill` or Ctrl+\ would terminate the
# process immediately, leaving the emulator slot orphaned.
signal.signal(signal.SIGTERM, _fatal_signal_handler)
signal.signal(signal.SIGQUIT, _fatal_signal_handler)


def _default_llk_home() -> Path:
    """tt-llk root: this file lives at tests/python_tests/helpers/llk_pytest_plugin.py."""
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "tests").is_dir() and any(candidate.glob("tt_llk_*")):
        return candidate
    raise RuntimeError(
        f"Cannot infer LLK_HOME from {Path(__file__).resolve()}. "
        "Set LLK_HOME to the tt-llk root (the directory that contains tests/ and tt_llk_*)."
    )


def init_llk_home():
    if "LLK_HOME" in os.environ:
        return
    os.environ["LLK_HOME"] = str(_default_llk_home())


# Default LLK_HOME environment variable
init_llk_home()


def _prepend_sys_path(path: Path) -> None:
    if not path.is_dir():
        return
    resolved = str(path.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def _ensure_suite_pythonpath(config) -> None:
    """Make ``<rootdir>/python_tests`` importable (out-of-tree goldens, …).

    In-tree runs use ``python_tests`` as the rootdir, so this is a no-op.
    Do not prepend ``rootdir`` itself: a suite-local ``helpers/`` tree
    (C++ include/src overlay) would shadow ``helpers.golden_generators``.
    """
    _prepend_sys_path(Path(config.rootpath) / "python_tests")


@pytest.fixture()
def regenerate_cpp(request):
    return not request.config.getoption("--skip-codegen")


# Default seed for deterministic stimuli. Override via LLK_TEST_SEED to reproduce
# a specific run or to sweep different random inputs.
_LLK_TEST_SEED = os.environ.get("LLK_TEST_SEED")
try:
    _DEFAULT_TORCH_SEED = int(_LLK_TEST_SEED, 0) if _LLK_TEST_SEED is not None else 42
except ValueError as e:
    raise pytest.UsageError(
        f"LLK_TEST_SEED must be an integer, got {_LLK_TEST_SEED!r}"
    ) from e


@pytest.fixture(autouse=True)
def _seed_torch_rng():
    """Lock torch's global RNG before every test to avoid flaky failures.

    Stimuli that don't set an explicit StimuliSpec.seed fall back to torch's
    global generator, so seeding here makes both generate_stimuli() and any
    direct torch.rand/randn/randint/uniform_ calls reproducible.
    """
    torch.manual_seed(_DEFAULT_TORCH_SEED)
    yield


# Define the possible custom command line options
def pytest_addoption(parser):
    parser.addoption(
        "--run-simulator", action="store_true", help="Run tests using the simulator."
    )
    parser.addoption(
        "--port",
        action="store",
        type=int,
        default=None,
        help="Deprecated and ignored: the RTL simulator is shared through a UMD "
        "simulation server, which needs no port. Will be removed.",
    )
    parser.addoption(
        "--reset-simulator-per-test",
        action="store_true",
        default=False,
        help="Restart the simulation host after each test. "
        "Only effective with --run-simulator, and not with xdist (-n).",
    )

    parser.addoption(
        "--coverage",
        action="store_true",
        help="Enables coverage *.info file generation for every test variant run",
    )

    parser.addoption(
        "--ulp-measure",
        default=None,
        metavar="PATH",
        help="Append one JSON record per recorded comparison to PATH (created and "
        "truncated at session start; one that cannot be is a usage error). Reporting "
        "only, except that the sweep's records are required: a sweep cell whose record "
        "is not written fails.",
    )
    parser.addoption(
        "--ulp-variants",
        default=None,
        metavar="PATH",
        help="Write one JSON record per SFPU ULP sweep cell built (its node, op, key and "
        "build directory) to PATH, truncated at session start; for helpers.ulp_affected.",
    )
    parser.addoption(
        "--ulp-emit",
        action="store_true",
        help="Re-measure rather than gate: the exhaustive unary sweep writes what it "
        "measured into this architecture's helpers/sfpu_accuracy_budget_*.yaml at the "
        "end of the session. "
        "Writes the table; use it deliberately.",
    )
    parser.addoption(
        "--ulp-report",
        action="store_true",
        help="Log the measured ULP distance of every comparison on a ULP-capable "
        "format, pass or fail, enrolled or not. Reporting only.",
    )

    parser.addoption(
        "--bit-exact-runs",
        action="store",
        type=int,
        default=1,
        metavar="N",
        help="Execute each test variant N times on device and assert every run "
        "produces a bit-identical result buffer. Use to check the hardware "
        "returns the same output for the same input (e.g. --bit-exact-runs=20). "
        "Default 1 (no repetition).",
    )

    parser.addoption(
        "--compile-producer",
        action="store_true",
        help="Only compile *.elf(s) for every test variant selected and store them on path specified",
    )

    parser.addoption(
        "--compile-consumer",
        action="store_true",
        help="Consume pre-compiled *.elf(s) for every test variant selected, from pre-specified path, and execute specified variants",
    )

    parser.addoption(
        "--check-variant-collapse",
        action="store_true",
        default=False,
        help="With --compile-producer: build nothing, hash every id instead of one per compile "
        "group, and fail if the ids of one group (ids that differ only in runtime() axes) "
        "hash to different variant ids, which a consumer run would not find ELFs for.",
    )

    parser.addoption(
        "--detailed-artefacts",
        action="store_true",
        help="Insert few more compilation flags to produce binary artefacts suitable for debugging",
    )

    parser.addoption(
        "--skip-codegen",
        action="store_true",
        default=False,
        help="Skip C++ code generation for fused tests and use existing files",
    )

    parser.addoption(
        "--no-debug-symbols",
        action="store_true",
        default=False,
        help="Compile without debug symbols (-g flag) to save disk space",
    )

    parser.addoption(
        "--logging-level",
        action="store",
        default=None,
        help="Set loguru log level (TRACE, DEBUG, INFO, WARNING, ERROR, CRITICAL). "
        "Overrides LOGURU_LEVEL env var. Default: INFO",
    )

    parser.addoption(
        "--speed-of-light",
        action="store_true",
        default=False,
        help="Should tests be compiled with everything runtime, converted to compile-time",
    )

    parser.addoption(
        "--record-test-order",
        action="store",
        nargs="?",
        const="_USE_DEFAULT_PATH",  # Value when flag is used without argument
        default=None,  # Value when flag is not used at all
        help="Path to where the test order, per runner should be stored to, default path is the same folder as LLK repo",
    )

    parser.addoption(
        "--node-list",
        default=None,
        help="File of test node ids, one per line; only those tests run.",
    )
    parser.addoption(
        "--perf-splits",
        type=int,
        default=None,
        help="Number of perf shards.",
    )
    parser.addoption(
        "--perf-group",
        type=int,
        default=None,
        help="1-based perf shard to run.",
    )

    parser.addoption(
        "--test-order-file",
        action="store",
        default=None,
        help="Path to file containing ordered list of tests to run",
    )

    parser.addoption(
        "--rewind-runner",
        action="store",
        default=None,
        help="Runner name to be selected from test order file",
    )

    parser.addoption(
        "--stimuli-only",
        action="store",
        nargs="?",
        const="_USE_DEFAULT_PATH",  # Value when flag is used without argument
        default=None,  # Value when flag is not used at all
        help="Path to folder where stimuli should be stored",
    )

    parser.addoption(
        "--use-stimuli",
        action="store",
        nargs="?",
        const="_USE_DEFAULT_PATH",  # Value when flag is used without argument
        default=None,  # Value when flag is not used at all
        help="Path to folder where stimuli should be loaded from",
    )

    parser.addoption(
        "--enable-perf-counters",
        action="store_true",
        default=False,
        help="Enable hardware performance counter collection during perf tests",
    )

    parser.addoption(
        "--perf-riscv-pmc",
        action="store",
        default=None,
        metavar="EV3[,EV4]",
        help="Also capture the RISC-V performance monitor of every TRISC per zone (Blackhole, Quasar): mcycle, minstret and "
        "the two programmable counters. Each event is a number or event names joined with '+' (see "
        "tools/include/perf_counters/riscv_pmc_*.h). Implies --dump-perf-counters.",
    )

    parser.addoption(
        "--perf-noc-counters",
        action="store",
        default=None,
        metavar="GROUPS",
        help="Also capture the NoC interface counters of the tile per launch (Wormhole, Blackhole): a group mask or "
        "MASTER, SLAVE, ATOMIC, ALL joined with '+'. Implies --dump-perf-counters.",
    )

    parser.addoption(
        "--perf-router-counters",
        action="store",
        default=None,
        metavar="OPTION",
        help="Also capture the NoC router counters of the tile per launch (Blackhole): an option mask (virtual channels "
        "in bits 0-15, banks from bit 16, bit 24 keeps channels apart) or ALL[+PER_VC]. Implies --dump-perf-counters.",
    )

    parser.addoption(
        "--dump-perf-counters",
        action="store_true",
        default=False,
        help="Export raw hardware counter values to a separate .counters.csv file (implies --enable-perf-counters)",
    )

    parser.addoption(
        "--disable-sfploadmacro",
        action="store_true",
        default=False,
        help="Compile kernels with -DDISABLE_SFPLOADMACRO so SFPLOADMACRO-based SFPU "
        "kernels fall back to their plain sfpi/TTI calculate path (equivalent to "
        "setting TT_METAL_DISABLE_SFPLOADMACRO=1).",
    )

    parser.addoption(
        "--op",
        action="append",
        default=[],
        metavar="OP",
        help="Run only tests for the given SFPU op(s), by MathOperation name "
        "(case-insensitive, exact). Repeatable: --op=exp --op=log.",
    )

    parser.addoption(
        "--mode",
        action="store",
        default="accuracy",
        choices=["accuracy", "perf", "both"],
        help="SFPU sweep selector (accuracy | perf | both): keeps only that sweep "
        "test and deselects the other two. Defaults to 'accuracy'. "
        "Exact-match shorthand for -k.",
    )


_RECORD_TEST_ORDER: bool = False
_UNIFIED_ORDER_FILE: str = "DEFAULT"


def _verify_chip_architecture() -> None:
    """Refuse a session whose architecture is not the one the hardware in front of it reports.

    The architecture is resolved at import, from ``CHIP_ARCH`` or by probing, before pytest has
    parsed ``--run-simulator`` (a flag that comes from the ini file's ``addopts`` is invisible
    that early). Checking it here, against the target pytest settled on, is what keeps a stale
    ``CHIP_ARCH`` or a missed flag from compiling for one architecture and running on another.
    """
    if TestConfig.TEST_TARGET.run_simulator:
        present, where = simulator_architecture(), "the simulator's soc_descriptor.yaml"
        # The descriptor is the only thing that can disagree here, so a session that detected its
        # architecture without one took it from the card and would run those kernels on the
        # simulator. No simulator at all is a plainer mistake, reported further down.
        if present is None and simulator_path() and chip_architecture_detected():
            raise pytest.UsageError(no_simulator_architecture_error())
    else:
        present, where = pcie_architecture(), "the card this harness runs on"
    if present is None or present == TestConfig.CHIP_ARCH:
        return

    raise pytest.UsageError(
        f"This session targets {TestConfig.CHIP_ARCH.value}, but {where} is {present.value}. "
        f"Set CHIP_ARCH={present.value}, or unset CHIP_ARCH to take the detected one."
    )


def pytest_configure(config):
    _ensure_suite_pythonpath(config)
    config.addinivalue_line(
        "markers",
        "llk_sweep: study sweep, left out of default and perf runs; LLK_SWEEP_ALL=1 runs all of it, LLK_SWEEP_STRIDE=n one id in n, "
        "and a test id named on the command line or in --node-list runs",
    )
    config.stash[_SWEEP_STRIDE] = _sweep_stride()

    # Configure loguru log level from CLI option or environment variable.
    log_level = config.getoption("--logging-level", default=None)
    configure_logger(level=log_level)

    # Enable pytest's live logging when --logging-level is set.
    # Loguru propagates to stdlib logging, and pytest's log_cli displays
    # those messages in the terminal - integrating cleanly with pytest-sugar.
    if log_level is not None:
        config.option.log_cli_level = log_level
        config.option.log_cli = True

    # Let the CLI flag drive the compile define; test_config reads the env var
    # when assembling per-variant compile options.
    if config.getoption("--disable-sfploadmacro", default=False):
        os.environ["TT_METAL_DISABLE_SFPLOADMACRO"] = "1"

    # Fix this run's perf report directory here, on the controller, before xdist
    # spawns workers: they inherit the environment, so every process resolves the
    # same perf_data/runs/<tag>. Left to first use, each worker would mint its own
    # timestamp and scatter one run across several directories.
    #
    # Unconditional on purpose. It only mints a string into the environment — no
    # directory is created until a perf report is actually written — and at
    # configure time there is no reliable way to know whether a perf test will be
    # selected (a node id selects one without ever naming the marker).
    TestConfig.perf_run_tag()

    config.coverage_enabled = config.getoption("--coverage", default=False)

    bit_exact_runs = config.getoption("--bit-exact-runs", default=1)
    if bit_exact_runs < 1:
        raise pytest.UsageError(f"--bit-exact-runs must be >= 1, got {bit_exact_runs}")
    TestConfig.BIT_EXACT_RUNS = bit_exact_runs

    family_options = {
        name: config.getoption(name, default=None)
        for name in (
            "--perf-riscv-pmc",
            "--perf-noc-counters",
            "--perf-router-counters",
        )
    }
    try:
        if family_options["--perf-riscv-pmc"] is not None:
            TestConfig.PERF_RISCV_EVENTS = counters.parse_riscv_events(
                family_options["--perf-riscv-pmc"]
            )
        if family_options["--perf-noc-counters"] is not None:
            TestConfig.PERF_NOC_GROUPS = counters.parse_noc_groups(
                family_options["--perf-noc-counters"]
            )
        if family_options["--perf-router-counters"] is not None:
            TestConfig.PERF_ROUTER_OPTION = counters.parse_router_option(
                family_options["--perf-router-counters"]
            )
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    for message in counters.family_warnings(
        TestConfig.PERF_RISCV_EVENTS,
        TestConfig.PERF_NOC_GROUPS,
        TestConfig.PERF_ROUTER_OPTION,
    ):
        logger.warning(message)
    # The families ride on the counter machinery and report through the raw counters CSV.
    TestConfig.DUMP_PERF_COUNTERS = config.getoption(
        "--dump-perf-counters", default=False
    ) or any(value is not None for value in family_options.values())
    # --dump-perf-counters implies --enable-perf-counters
    TestConfig.ENABLE_PERF_COUNTERS = (
        config.getoption("--enable-perf-counters", default=False)
        or TestConfig.DUMP_PERF_COUNTERS
    )

    # Device print is enabled on debug or trace.
    resolved_log_level = (
        config.getoption("--logging-level", default=None)
        or os.getenv("LOGURU_LEVEL", "INFO")
    ).upper()
    TestConfig.DEVICE_PRINT_ENABLED = (
        resolved_log_level in ("DEBUG", "TRACE") and not config.coverage_enabled
    )

    TestConfig.setup_build(
        Path(os.environ["LLK_HOME"]),
        config.getoption("--coverage", default=False),
        config.getoption("--detailed-artefacts", default=False),
        config.getoption("--no-debug-symbols", default=False),
        config.getoption("--speed-of-light", default=False),
    )

    worker_id = getattr(config, "workerinput", {}).get("workerid", "master")

    if worker_id != "master":
        import torch

        torch.set_num_threads(1)

    TestConfig.setup_mode(
        worker_id,
        config.getoption("--compile-consumer", default=False),
        config.getoption("--compile-producer", default=False),
        config.getoption("--stimuli-only"),
        config.getoption("--use-stimuli"),
        # A hash-only check builds nothing either, so it must keep the tree it inspects.
        collect_only=bool(config.option.collectonly)
        or config.getoption("--check-variant-collapse", default=False),
    )

    if config.getoption("--check-variant-collapse", default=False):
        if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
            raise pytest.UsageError("--check-variant-collapse needs --compile-producer")
        if TestConfig.SPEED_OF_LIGHT:
            raise pytest.UsageError(
                "--check-variant-collapse does not apply to --speed-of-light, "
                "which compiles every id"
            )
        if config.getoption("forked", default=False):
            # A forked test records its ids in the child, which never hands them back.
            raise pytest.UsageError(
                "--check-variant-collapse does not support --forked"
            )
        TestConfig.HASH_ONLY = True
        variant_collapse_check.ENABLED = True

    # Create directories from all processes; os.makedirs(exist_ok=True) handles the race
    TestConfig.create_build_directories()

    # The controller alone: one compiler run and one report per session, before xdist starts its workers.
    if worker_id == "master" and not config.option.collectonly:
        try:
            TestConfig.check_toolchain()
        except RuntimeError as error:
            raise pytest.UsageError(str(error)) from error
        TestConfig.check_harness_build()

    TestConfig.TEST_TARGET.update_from_pytest_config(config)

    # Nothing to check where no kernel will run: a hardware-free session picks its architecture
    # with CHIP_ARCH, and a producer or a collection only compiles (collection still reads the
    # card's architecture, it just runs nothing on it). Workers inherit the architecture the
    # controller already checked.
    if (
        worker_id == "master"
        and not _HARDWARE_FREE
        and TestConfig.BUILD_MODE is not BuildMode.PRODUCE
        and not config.option.collectonly
    ):
        _verify_chip_architecture()

    global _RECORD_TEST_ORDER, _UNIFIED_ORDER_FILE

    if _RECORD_TEST_ORDER := config.getoption("--record-test-order"):
        if _RECORD_TEST_ORDER == "_USE_DEFAULT_PATH":
            current_time = datetime.datetime.now()
            _UNIFIED_ORDER_FILE = (
                TestConfig.LLK_ROOT
                / f"../run_order_{current_time.month}_{current_time.day}_{current_time.hour}_{current_time.minute}_{current_time.second}.json"
            )
        else:
            _UNIFIED_ORDER_FILE = _RECORD_TEST_ORDER
        _RECORD_TEST_ORDER = True
        utils_module._RECORD_TEST_ORDER = True

    if config.getoption("--ulp-emit"):
        from . import ulp_sweep
        from .ulp_table import MEASURED_ARCH

        if TestConfig.CHIP_ARCH != MEASURED_ARCH:
            # finish_emit refuses this too, but only at session end: emit bypasses the
            # tolerance-cell skip, so every cell would compile and run first.
            raise pytest.UsageError(
                f"--ulp-emit measures the table's unkeyed rows, which are read as "
                f"{MEASURED_ARCH.value} measurements; this session targets "
                f"{TestConfig.CHIP_ARCH.value}"
            )
        ulp_sweep.EMIT = True
    if config.getoption("--ulp-report"):
        utils_module._ULP_REPORT = True
    if config.getoption("--ulp-measure"):
        # Set in the workers too; only the file preparation below is master-only.
        utils_module._ULP_MEASURE_PATH = config.getoption("--ulp-measure")
    if config.getoption("--ulp-variants"):
        from . import ulp_affected

        # Set in the workers too; only the truncation below is master-only.
        ulp_affected.VARIANTS_PATH = Path(config.getoption("--ulp-variants")).absolute()

    log_file = "pytest_errors.log"
    if not hasattr(config, "workerinput"):  # executed only by master pytest runner
        if config.getoption("--port") is not None:
            logger.warning(
                "--port is deprecated and ignored: the RTL simulator is now shared "
                "through a UMD simulation server, which needs no port. Drop it from "
                "your command line; it will be removed."
            )
        try:
            utils_module.prepare_ulp_measure_file()
        except OSError as exc:
            raise pytest.UsageError(
                f"--ulp-measure: cannot prepare the file: {exc}"
            ) from exc
        if config.getoption("--ulp-variants"):
            ulp_affected.VARIANTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            ulp_affected.VARIANTS_PATH.write_text("")
        # Refresh order folder with setup_files function
        order_processing.setup_files(TestConfig.ARTEFACTS_DIR / "order_records", True)
        if os.path.exists(log_file):
            os.remove(log_file)

    else:
        # Workers only need to set their local versions of ORDER_FOLDER_PATH
        order_processing.setup_files(TestConfig.ARTEFACTS_DIR / "order_records")

    logging.basicConfig(
        filename=log_file,
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if not _HARDWARE_FREE and TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        if TestConfig.TEST_TARGET.run_simulator:
            if _SIMULATOR_PATH is None:
                pytest.exit(
                    "ERROR: --run-simulator requires TT_METAL_SIMULATOR "
                    "(or TT_UMD_SIMULATOR_PATH) environment variable to be set.",
                    returncode=1,
                )

            if is_ttsim(_SIMULATOR_PATH):
                # ttsim: already initialized at module import above; runs in-process, no server.
                # --reset-simulator-per-test restarts the SimulationServer, which ttsim doesn't use,
                # so it would be a silent no-op. Fail fast to avoid confusing false-green runs.
                if TestConfig.TEST_TARGET.reset_simulator_per_test:
                    pytest.exit(
                        "ERROR: --reset-simulator-per-test is not supported with ttsim. "
                        "Re-run without it.",
                        returncode=1,
                    )
                TestConfig.resolve_worker_tensix_location()
            elif not hasattr(config, "workerinput"):
                # RTL simulator: the controller runs the host, test processes attach as clients.
                if (
                    TestConfig.TEST_TARGET.reset_simulator_per_test
                    and config.getoption("numprocesses", None)
                ):
                    pytest.exit(
                        "ERROR: --reset-simulator-per-test restarts the simulation every "
                        "xdist worker shares. Re-run without -n.",
                        returncode=1,
                    )
                global _sim_server
                _sim_server = SimulationServer(simulator_path=_SIMULATOR_PATH)
            else:
                # xdist worker: attach to the host the controller started.
                global _sim_host_pid, _worker_fatal
                server_directory = config.workerinput.get(_SIM_SERVER_DIR_KEY)
                if server_directory is None:
                    _worker_fatal = "ERROR: the controller started no simulation server to attach to."
                else:
                    _sim_host_pid = config.workerinput[_SIM_HOST_PID_KEY]
                    _attach_to_sim_server(server_directory)
        else:
            tt_exalens_init.init_ttexalens()
            TestConfig.resolve_worker_tensix_location()

        # WH/BH only: ttsim or silicon. Quasar is skipped inside the helper
        # because ttexalens has no Tensix register description yet.
        if is_ttsim(_SIMULATOR_PATH) or not TestConfig.TEST_TARGET.run_simulator:
            override_gprs_used_by_tensix_dump()


def pytest_ignore_collect(collection_path, config):
    # Skip collecting the quasar/ dir on non-quasar arch — those tests are
    # deselected there anyway, so there's no need to collect them.
    if (
        get_chip_architecture() != ChipArchitecture.QUASAR
        and "quasar" in collection_path.parts
    ):
        return True
    if (
        _skips_sweep_modules(config)
        and _is_sweep_module(collection_path)
        and not _in_node_list(config, collection_path)
    ):
        return True
    return None


_SWEEP_STRIDE = pytest.StashKey[int]()


def _sweep_stride() -> int:
    """LLK_SWEEP_STRIDE as an integer, 0 when it is unset or blank."""
    raw = os.environ.get("LLK_SWEEP_STRIDE", "").strip()
    if not raw:
        return 0
    try:
        stride = int(raw)
    except ValueError:
        stride = -1
    if stride < 0:
        raise pytest.UsageError(
            f"LLK_SWEEP_STRIDE={raw!r}: expected a non-negative integer (n runs one id in n; unset, blank or 0 thins nothing by stride)"
        )
    return stride


# A directory run (the CI jobs) leaves the study modules out; a module named on the command line or in --node-list is still collected,
# and so is every module when LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n asks for the sweeps.
def _skips_sweep_modules(config) -> bool:
    return os.environ.get("LLK_SWEEP_ALL") != "1" and not config.stash[_SWEEP_STRIDE]


def _listed_node_ids(config) -> set:
    path = config.getoption("--node-list")
    if not path:
        return set()
    return {
        line.strip() for line in Path(path).read_text().splitlines() if line.strip()
    }


def _in_node_list(config, path) -> bool:
    """Whether a node id of --node-list names this file (an id spells its file relative to the rootdir or to the collected directory)."""
    where = path.as_posix()
    return any(
        where == file or where.endswith("/" + file)
        for file in {node_id.split("::", 1)[0] for node_id in _listed_node_ids(config)}
    )


def _is_sweep_module(path) -> bool:
    """Whether the file's top-level pytestmark, as finally bound, carries llk_sweep, directly or through a name bound to it.

    The file is parsed, not imported: the sweep modules' parametrization alone costs GBs per xdist worker. A docstring or a comment
    that spells the assignment does not count, a list such as `pytestmark = [skip_for_wormhole, pytest.mark.llk_sweep]` does.
    """
    if path.suffix != ".py" or not path.is_file():
        return False
    try:
        source = path.read_text()
        if "llk_sweep" not in source:
            return False
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return False

    def carries(value, marked):
        return any(
            (isinstance(node, ast.Attribute) and node.attr == "llk_sweep")
            or (isinstance(node, ast.Name) and node.id in marked)
            for node in ast.walk(value)
        )

    # The final binding decides, as it does when pytest imports the module: a plain assignment that does not carry the mark replaces
    # (clears) what the name held, an augmented one only adds to it.
    marked = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if carries(node.value, marked):
                marked |= names
            elif not isinstance(node, ast.AugAssign):
                marked -= names
    return "pytestmark" in marked


def _statically_skipped(definition) -> bool:
    conds = []
    for m in definition.iter_markers(name="skipif"):
        conds.extend(m.args)
        conds.append(m.kwargs.get("condition"))
    return any(c for c in conds if c is not None and not isinstance(c, str))


@pytest.hookimpl(tryfirst=True)
def pytest_generate_tests(metafunc):
    if _statically_skipped(metafunc.definition):
        metafunc.definition.own_markers = [
            m for m in metafunc.definition.own_markers if m.name != "parametrize"
        ]


def _compile_group_key(item):
    """The item's compile group: test function and the compile-time subset of its params.

    Tests decorated with ``@parametrize`` that use ``runtime()`` markers carry a
    ``compile_key_fn`` on their ``runtime_axes`` pytest mark.  That function extracts
    the compile time subset of each item's params. None for an item without the mark.
    """
    from helpers.param_config import RUNTIME_AXES_MARK

    marker = item.get_closest_marker(RUNTIME_AXES_MARK)
    if marker is None or not getattr(item, "callspec", None):
        return None
    compile_key_fn = marker.kwargs["compile_key_fn"]
    return (item.nodeid.split("[")[0], repr(compile_key_fn(item.callspec.params)))


def _runtime_axes(item) -> tuple[str, ...]:
    """Names of the item's ``runtime()`` axes, empty when it has none."""
    from helpers.param_config import RUNTIME_AXES_MARK

    marker = item.get_closest_marker(RUNTIME_AXES_MARK)
    return tuple(marker.kwargs.get("runtime_axes", ())) if marker else ()


def _collapse_runtime_only_variants(config, items):
    """Keep only one test per unique compile key, dropping runtime only duplicates.

    Items that share the same compile key (``_compile_group_key``) produce identical ELFs,
    so only the first is kept for the compile-producer pass.
    """
    seen = set()
    keep = []
    deselected = []
    for item in items:
        key = _compile_group_key(item)
        if key is None:
            keep.append(item)
            continue
        if key not in seen:
            seen.add(key)
            keep.append(item)
        else:
            deselected.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = keep


def _item_op_names(item) -> set:
    """Return the op name(s) a test covers, lowercased.

    Reads the MathOperation from the test's parameters, falling back to the op name in the test id.
    """
    from helpers.llk_params import MathOperation

    names = set()
    callspec = getattr(item, "callspec", None)
    if callspec is not None:
        for val in callspec.params.values():
            if isinstance(val, MathOperation):
                names.add(val.name.lower())
    if not names:
        names.update(
            m.lower() for m in re.findall(r"MathOperation\.(\w+)", item.nodeid)
        )
    return names


def _select_tests_by_op(config, items):
    """Run only the tests for the op(s) passed with --op.

    Each op is a MathOperation name, matched case-insensitively and exactly. An
    unknown name raises an error; a valid op with no matching test selects
    nothing. Does nothing without --op.
    """
    requested = config.getoption("--op") or []
    if not requested:
        return

    from helpers.llk_params import MathOperation

    valid = {op.name.lower() for op in MathOperation}
    wanted = set()
    for raw in requested:
        key = raw.lower()
        if key not in valid:
            raise pytest.UsageError(
                f"--op {raw!r}: not a known SFPU op. Expected a MathOperation "
                f"name (case-insensitive), e.g. Exp, Reciprocal, Gelu."
            )
        wanted.add(key)

    selected, deselected = [], []
    for item in items:
        (selected if _item_op_names(item) & wanted else deselected).append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
    logger.info(
        f"--op kept {len(selected)} test(s) for op(s): {', '.join(sorted(wanted))}"
    )


def _select_node_list(config, items):
    path = config.getoption("--node-list")
    if not path:
        return
    wanted = {
        line.strip() for line in Path(path).read_text().splitlines() if line.strip()
    }
    order, module_order = {}, {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            order.setdefault(line.strip(), len(order))
            module_order.setdefault(line.strip().split("::")[0], len(module_order))
    selected = sorted(
        (item for item in items if item.nodeid in wanted),
        key=lambda item: (module_order[item.nodeid.split("::")[0]], order[item.nodeid]),
    )
    config.hook.pytest_deselected(
        items=[item for item in items if item.nodeid not in wanted]
    )
    items[:] = selected


def _thin_sweep(config, items):
    """Tests marked llk_sweep (study sweeps) run only with LLK_SWEEP_ALL=1, with LLK_SWEEP_STRIDE=n (one id in n, chosen by a hash of
    the node id), or when named: a test id on the command line or in --node-list, or a plain file argument for a module that sets
    pytestmark = pytest.mark.llk_sweep. The perf CI runner (--perf-splits) leaves them out, named or not.

    On that runner a module's perf_gate_keep(params) -> bool also turns down the ids it returns False for, marked or not (the Blackhole
    matmul perf sweeps, helpers/matmul_prod_census.py). LLK_SWEEP_ALL=1 keeps every id, the gate's included.

    Under LLK_SWEEP_STRIDE a module's LLK_SWEEP_KEEP (a collection of test names with their parameter ids, as `item.name` spells them) keeps
    those ids besides the hashed one in n: the ids that cover each swept dimension the hashed subset misses.
    """
    if os.environ.get("LLK_SWEEP_ALL") == "1":
        return
    perf_run = config.getoption("--perf-splits") is not None
    stride = config.stash[_SWEEP_STRIDE]
    listed = _listed_node_ids(config)
    named = {
        (Path(arg.split("::", 1)[0]).name, arg.split("::", 1)[1])
        for arg in config.args
        if "::" in arg
    }

    def thinned(item):
        if item.get_closest_marker("llk_sweep") is None:
            return False
        if perf_run:
            return True
        selector = item.nodeid.split("::", 1)[-1]
        if (
            item.nodeid in listed
            or (item.path.name, selector) in named
            or (item.path.name, selector.split("[", 1)[0]) in named
        ):
            return False
        module = item.getparent(pytest.Module)
        marked_module = module is not None and any(
            mark.name == "llk_sweep" for mark in module.own_markers
        )
        return not (marked_module and item.session.isinitpath(item.path))

    kept, dropped = [], []
    for item in items:
        gate = getattr(item.module, "perf_gate_keep", None) if perf_run else None
        if (
            gate is not None
            and hasattr(item, "callspec")
            and not gate(item.callspec.params)
        ):
            dropped.append(item)
        elif not thinned(item) or (
            stride
            and (
                zlib.crc32(item.nodeid.encode()) % stride == 0
                or item.name in getattr(item.module, "LLK_SWEEP_KEEP", ())
            )
        ):
            kept.append(item)
        else:
            dropped.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def _yield_slices(config, items):
    """A module's slice test yields to the study test it is part of: `LLK_SLICE_OF = {"test_x_slice": "test_x"}` drops the slice ids whose
    parameters the study test also selected, so a run that selects both (LLK_SWEEP_ALL=1, LLK_SWEEP_STRIDE=n) times each configuration once
    (a configuration timed twice in one perf report fails the duplicate key check at session end). Without a study id of the same parameters
    the slice id stays: a directory run, which leaves the study out, runs the whole slice.
    """
    studied = {}
    for item in items:
        slices = getattr(item.module, "LLK_SLICE_OF", None)
        if slices and item.originalname in slices.values() and "[" in item.nodeid:
            studied.setdefault((item.path, item.originalname), set()).add(
                item.nodeid.split("[", 1)[1]
            )
    if not studied:
        return
    kept, dropped = [], []
    for item in items:
        study = getattr(item.module, "LLK_SLICE_OF", {}).get(item.originalname)
        if (
            study is not None
            and "[" in item.nodeid
            and item.nodeid.split("[", 1)[1] in studied.get((item.path, study), ())
        ):
            dropped.append(item)
        else:
            kept.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def _split_by_cost(config, items):
    """Cut the tests, in collection order, into --perf-splits chunks of equal estimated time.

    A test weighs its measured duration from LLK_SPLIT_DURATIONS, or, without that file, its
    module's cost from the perf_split_costs table divided by the module's test count. The
    chunks are contiguous, so a module's tests, and the ELFs they share, stay in one shard
    except at a cut point. This runs before _collapse_runtime_only_variants, so the compile
    and run passes cut the same list.
    """
    splits = config.getoption("--perf-splits")
    group = config.getoption("--perf-group")
    if splits is None and group is None:
        return
    if not splits or not group or not 1 <= group <= splits:
        raise pytest.UsageError(
            "--perf-splits N and --perf-group G go together, with 1 <= G <= N"
        )

    weights = _weights_from_durations(items)
    if weights is None:
        weights = _weights_from_table(items)
    total = sum(weights)
    if total == 0:
        weights, total = [1.0] * len(items), float(len(items))

    # A test goes to the chunk that holds the midpoint of its weight.
    chunk = total / splits
    selected, deselected, before = [], [], 0.0
    for item, weight in zip(items, weights):
        shard = min(int((before + weight / 2) / chunk), splits - 1) + 1
        (selected if shard == group else deselected).append(item)
        before += weight
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def _module_costs():
    costs_file = (
        "perf_split_costs_sol.json"
        if TestConfig.SPEED_OF_LIGHT
        else "perf_split_costs.json"
    )
    table = json.loads((harness_files_root() / "tests" / costs_file).read_text())
    return costs_file, table.get(TestConfig.CHIP_ARCH.value)


def _weights_from_table(items):
    costs_file, module_cost = _module_costs()
    if module_cost is None:
        raise pytest.UsageError(
            f"{costs_file} has no costs for {TestConfig.CHIP_ARCH.value}"
        )
    modules = [item.path.stem for item in items]
    unknown = sorted(set(modules) - module_cost.keys())
    if unknown:
        logger.warning(
            f"--perf-splits: {costs_file} has no cost for {', '.join(unknown)}; "
            "each counts as 1 s"
        )
    tests_in = collections.Counter(modules)
    return [module_cost.get(m, 1.0) / tests_in[m] for m in modules]


def _weights_from_durations(items):
    path = os.environ.get("LLK_SPLIT_DURATIONS")
    if not path or not Path(path).is_file():
        return None
    try:
        durations = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        logger.warning(
            f"--perf-splits: {path} is unreadable ({error}); using the table"
        )
        return None
    if not isinstance(durations, dict):
        logger.warning(f"--perf-splits: {path} is not an object; using the table")
        return None
    known = [durations[item.nodeid] for item in items if item.nodeid in durations]
    if not known:
        return None
    mean = sum(known) / len(known)
    logger.info(
        f"--perf-splits: {path} has durations for {len(known)} of {len(items)} tests"
    )
    return [durations.get(item.nodeid, mean) for item in items]


def _store_split_durations(session):
    config = session.config
    if config.getoption("--perf-splits") is None:
        return
    workers = config.getoption("numprocesses", None)
    workers = workers if isinstance(workers, int) and workers > 0 else 1
    path = Path(".perf_split_durations")
    durations = (
        json.loads(path.read_text())
        if TestConfig.BUILD_MODE == BuildMode.CONSUME and path.is_file()
        else {}
    )
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    reports = [
        r
        for rs in reporter.stats.values()
        for r in rs
        if isinstance(r, pytest.TestReport)
    ]
    total = sum(r.duration for r in reports)
    start = getattr(config, "_llk_split_start", None)
    scale = (time.perf_counter() - start) / total if start and total else 1 / workers
    for report in reports:
        durations[report.nodeid] = (
            durations.get(report.nodeid, 0.0) + report.duration * scale
        )
    path.write_text(json.dumps(durations))


def _restore_test_order(config, items):
    test_order_file = config.getoption("--test-order-file")

    if not test_order_file:
        return

    temp_runner_name = config.getoption("--rewind-runner")
    if temp_runner_name is None:
        raise ValueError(
            "If you want to execute tests in the same order you also need to provide which exact runner you want to rewind using --rewind-runner='your_runner_name' argument to pytest"
        )

    if not os.path.exists(test_order_file):
        raise FileNotFoundError(f"Test order file not found: {test_order_file}")

    with open(test_order_file, "r") as fp:
        test_order_dict = json.load(fp)

    try:
        temp_runner_list = test_order_dict[temp_runner_name]
    except KeyError:
        raise KeyError(
            f"Test order file {test_order_file}, doesn't have a run entry for the runner name {temp_runner_name} you provided"
        )

    node_ids_to_rewind = [variant_run["test"] for variant_run in temp_runner_list]

    items_dict = {item.nodeid: item for item in items}
    items[:] = [
        items_dict[nodeid] for nodeid in node_ids_to_rewind if nodeid in items_dict
    ]

    logger.info(
        f"Executing {len(items)} variants as they were executed on runner {temp_runner_name} on run recorded to file {test_order_file}"
    )


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # Choose compile representatives only after other plugins apply selection filters.
    result = yield
    _select_tests_by_op(config, items)
    _select_node_list(config, items)
    _thin_sweep(config, items)
    _yield_slices(config, items)
    _split_by_cost(config, items)
    _restore_test_order(config, items)

    if (
        TestConfig.BUILD_MODE == BuildMode.PRODUCE
        and not TestConfig.SPEED_OF_LIGHT
        and not variant_collapse_check.ENABLED
    ):
        _collapse_runtime_only_variants(config, items)

    return result


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Suppress the short test summary info section."""

    # Override the method that writes the short test summary
    def no_summary(*args, **kwargs):
        pass

    if TestConfig.CHIP_ARCH != ChipArchitecture.QUASAR:
        terminalreporter.short_test_summary = no_summary
    terminalreporter.showfspath = False

    collapse_report = getattr(config, "_llk_variant_collapse_report", None)
    if collapse_report:
        terminalreporter.write_sep("=", "variant collapse check")
        terminalreporter.write_line(collapse_report)


def _stringify_params(params):
    parts = []
    for name, value in params.items():
        # todo: handle FormatConfig?
        if name == "test_name":
            continue
        elif isinstance(value, InputOutputFormat):
            parts.append(f"{name}.input={value.input}")
            parts.append(f"{name}.output={value.output}")
        elif isinstance(value, str):
            parts.append(f'{name}="{value}"')
        elif hasattr(value, "repr"):
            parts.append(f"{name}={value.repr()}")
        else:
            parts.append(f"{name}={str(value)}")

    return f"[{' | '.join(parts)}]"


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    # pytest-forked appends a crashed child's captured streams to report.sections
    # using lowercase headers ("captured stdout"/"captured stderr"), but pytest's
    # TestReport.capstdout/capstderr properties only match headers that start with
    # "Captured stdout"/"Captured stderr" (capital C). The junit XML writer reads
    # via those properties, so without renaming, <system-out> stays empty for
    # forked crashes. Rename in place so the ttsim "ERROR: ..." line lands in the
    # XML and any junit-XML-aware viewer (junit2html, CI, etc.) can render it.
    sections = getattr(report, "sections", None)
    if sections:
        report.sections = [
            (
                ("Captured stdout call", content)
                if name == "captured stdout"
                else (
                    ("Captured stderr call", content)
                    if name == "captured stderr"
                    else (name, content)
                )
            )
            for name, content in sections
        ]

    # Rewrite the headline of forked-crash reports from the useless
    #   ":-1: running the test CRASHED with signal 0"
    # to the actual ttsim category/function so it shows up in the test summary,
    # in <error message="..."> in the junit XML, and in CI annotations.
    #
    # We also normalize report.when from pytest-forked's sentinel "???" to "call".
    # Without this, pytest-sugar (and other reporters that count by phase) treat
    # forked-crash reports as setup-phase errors and miss them in the live
    # pass/fail/skip footer; the junit writer also classifies them as <error>
    # rather than <failure>. Setting when="call" makes the report indistinguish-
    # able from a normal call-phase failure, which is what we actually want:
    # the test ran, ttsim hit an unimplemented path mid-execution, the test
    # failed.
    if report.outcome == "failed" and "CRASHED with signal" in str(
        report.longrepr or ""
    ):
        report.when = "call"
        parsed = parse_ttsim_error(report.capstdout or "")
        if parsed:
            cat, func, msg = parsed
            report.longrepr = (
                f"[ttsim:{cat}] {func}: {msg}" if msg else f"[ttsim:{cat}] {func}"
            )
            props = list(getattr(report, "user_properties", []))
            props.append(("ttsim_category", cat))
            props.append(("ttsim_func", func))
            report.user_properties = props


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    global _RECORD_TEST_ORDER

    # Execute all other hooks to obtain the report object
    outcome = yield
    report = outcome.get_result()

    if report.when == "call" and not report.skipped and _RECORD_TEST_ORDER:
        worker_id = getattr(item.config, "workerinput", {}).get("workerid", "master")

        order_processing.append_record(
            f"{worker_id}.jsonl",
            {
                "test": item.nodeid,
                "status": report.outcome,
                "state": asdict(
                    get_tensix_state(TestConfig.TENSIX_LOCATION, device_id=0)
                ),
            },
        )

    if variant_collapse_check.ENABLED and report.when == "call":
        group = _compile_group_key(item)
        if group is not None:
            variant_collapse_check.record(
                " ".join(group), item.nodeid, TestConfig.HASHED_VARIANT_IDS
            )
        TestConfig.HASHED_VARIANT_IDS.clear()

    if hasattr(item, "callspec") and item.callspec:
        report.test_params = _stringify_params(item.callspec.params)
    else:
        report.test_params = None

    if report.skipped and report.when == "call":
        skip_reason = (
            str(report.longrepr[2])
            if hasattr(report.longrepr, "__getitem__") and len(report.longrepr) > 2
            else str(report.longrepr)
        )

        if (
            TestConfig.SKIP_JUST_FOR_COMPILE_MARKER in skip_reason
            or TestConfig.SKIP_JUST_FOR_STIMULI_MARKER in skip_reason
            or TestConfig.SKIP_JUST_FOR_HASH_MARKER in skip_reason
        ):
            report.outcome = "passed"

    if report.failed and report.when == "call":
        if hasattr(report, "longrepr") and report.longrepr:
            if hasattr(call, "excinfo") and call.excinfo:
                exc_type = call.excinfo.type

                test_file_and_func = report.nodeid.split("[")[0]

                stack_trace = []
                current_working_directory = Path.cwd()
                for entry in call.excinfo.traceback:
                    path_str = str(entry.path)
                    # Skip pytest and pluggy internal frames
                    if "_pytest" in path_str or "pluggy" in path_str:
                        continue

                    try:
                        file_path = entry.path.relative_to(current_working_directory)
                    except (ValueError, AttributeError):
                        file_path = entry.path
                    line_number = entry.lineno + 1

                    stack_trace.append(f"  {file_path}:{line_number}")

                stack_trace_str = "\n".join(stack_trace) if stack_trace else ""

                exc_msg = str(call.excinfo.value) if call.excinfo.value.args else ""

                if exc_type == LLKAssertException:
                    report.longrepr = f"LLK ASSERT HIT {test_file_and_func}{report.test_params} {exc_msg}"
                elif exc_type == TimeoutError:
                    report.longrepr = f"TENSIX TIMED OUT {test_file_and_func}{report.test_params} {exc_msg}"
                    # Log the timeout error
                    logger.error(
                        f"TENSIX TIMED OUT {test_file_and_func}{report.test_params} {exc_msg}"
                    )
                elif exc_type == AssertionError:
                    # If we want to record test ordering, we already now from order report if test failed, thus to de-clutter logs,
                    # we will mark test as if it passed to speed the whole execution up
                    if _RECORD_TEST_ORDER:
                        logger.error(
                            f"⨯ AssertionError during order recording: {test_file_and_func}{report.test_params} {exc_msg}"
                        )
                        report.outcome = "passed"

                    # Handle assertion failures
                    report.longrepr = (
                        f"⨯ {test_file_and_func}{report.test_params} {exc_msg}"
                    )
                else:
                    report.longrepr = (
                        f"⨯ {test_file_and_func}{report.test_params} Error type: {exc_type.__name__}\n"
                        f"{exc_msg}\n"
                        f"Python Call trace:\n{stack_trace_str}"
                    )

    return report


_reset_simulator_pending = False


def pytest_runtest_teardown(item, nextitem):
    """Mark that a restart is needed before the next test."""
    if not TestConfig.TEST_TARGET.reset_simulator_per_test:
        return
    if nextitem is None:
        return
    if hasattr(item.config, "workerinput"):
        return

    global _reset_simulator_pending
    if _sim_server is not None:
        _reset_simulator_pending = True


def _attach_to_sim_server(server_directory: str) -> None:
    tt_exalens_init.init_ttexalens(simulation_directory=server_directory)
    TestConfig.resolve_worker_tensix_location()


def _fail_xdist_worker(item, msg: str) -> NoReturn:
    """Fail this item and stop the xdist session.

    pytest.exit from a worker leaves the current item pending and reports
    workerfinished with no shouldstop. pytest-xdist 3.8.0 then raises
    INTERNALERROR (``assert not crashitem``) and the message never surfaces.
    """
    item.session.shouldstop = msg
    pytest.fail(msg, pytrace=False)


def pytest_runtest_setup(item):
    """Start the host on the first test, or restart between tests if requested.

    On an xdist worker, also stop the session when the controller's simulation
    host was never started or has died.
    """
    global _reset_simulator_pending

    TestConfig.HASHED_VARIANT_IDS.clear()
    TestConfig.CURRENT_RUNTIME_AXES = _runtime_axes(item)

    if item.config.getoption("forked", default=False):
        # a forked test shares the worker heap copy on write, so keep full collections off it
        gc.freeze()

    if _worker_fatal is not None:
        _fail_xdist_worker(item, _worker_fatal)

    stop_at = os.environ.get("LLK_STOP_AT")
    if stop_at and datetime.datetime.now().timestamp() > float(stop_at):
        pytest.skip("past the LLK_STOP_AT deadline")

    if _sim_host_pid is not None and not pid_alive(_sim_host_pid):
        _fail_xdist_worker(
            item, f"Simulation host (PID {_sim_host_pid}) is no longer running."
        )

    if _sim_server is None:
        return

    if not _sim_server.running and not _sim_server.ever_started:
        _sim_server.start()
        _attach_to_sim_server(_sim_server.server_directory)
    elif not _sim_server.running:
        logger.error("Simulation host is no longer running unexpectedly.")
        pytest.exit(returncode=1)
    elif _reset_simulator_pending:
        _reset_simulator_pending = False
        tt_exalens_init.cleanup_global_context()
        _sim_server.restart()
        _attach_to_sim_server(_sim_server.server_directory)


def pytest_sessionstart(session):
    if hasattr(session.config, "workerinput"):
        return
    session.config._llk_split_start = time.perf_counter()
    # Under xdist no test runs on the controller; start the host before xdist's (trylast)
    # pytest_sessionstart spawns the workers.
    if (
        _sim_server is not None
        and not _sim_server.ever_started
        and session.config.pluginmanager.has_plugin("dsession")
    ):
        _sim_server.start()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    if _sim_server is not None and _sim_server.running:
        node.workerinput[_SIM_SERVER_DIR_KEY] = _sim_server.server_directory
        node.workerinput[_SIM_HOST_PID_KEY] = _sim_server.pid


# Every chunk of a module this worker ran (worksteal can split a module). Only this worker writes its
# <module>.<worker> files and the controller reads them after the workers end, so no other process races them.
_MODULE_REPORTS: dict[str, PerfReport] = {}


def _module_report(key: str, report: PerfReport, context: str) -> PerfReport:
    """This chunk's rows added to the earlier chunks of the module, failing before any write if their column schemas
    differ: a CSV must hold exactly one schema."""
    # The chunk's own tests first, by test name: frame() below joins them and fills the columns a test lacks.
    report.assert_single_schema(context=context)
    merged = _MODULE_REPORTS.setdefault(key, PerfReport())
    merged.append(report.frame(), label=context)
    merged.assert_single_schema(context=context)
    return merged


def _dump_perf_report(test_module: str, worker_id: str, report: PerfReport):
    """Write this worker's raw and post-processed CSVs of the module, over every chunk of it the worker ran."""
    # More than one schema means two unrelated tests/ops share this module (split them into separate files) or one
    # test emits inconsistent columns across its sweep.
    # Keyed by the output directory too: each code position dumps into its own directory, and a
    # shared key would carry position 0's rows into every other position's file.
    merged = _module_report(
        f"{TestConfig.PERF_DATA_DIR}/{test_module}.{worker_id}",
        report,
        f"{test_module} (worker {worker_id})",
    )
    merged.dump_csv(TestConfig.PERF_DATA_DIR / f"{test_module}.{worker_id}.csv")

    post = PerfReport()
    post.append(merged.frame().copy())
    post.post_process()
    post.dump_csv(TestConfig.PERF_DATA_DIR / f"{test_module}.{worker_id}.post.csv")


_FORK_IDS: dict[int, str] = {}


def _report_id(worker_id: str) -> str:
    """A forked child's reports get their own name; pid and start time, as a pid can come back."""
    pid = os.getpid()
    if pid == _WORKER_PID:
        return worker_id
    return f"{worker_id}-{_FORK_IDS.setdefault(pid, f'{pid}{time.time_ns()}')}"


@pytest.fixture(scope="module", autouse=True)
def counter_report(request, worker_id):
    """Separate report for raw hardware counter CSV data (--dump-perf-counters)."""
    if not TestConfig.DUMP_PERF_COUNTERS:
        PerfConfig.COUNTER_REPORT = None
        yield None
        return

    test_module = request.path.stem
    temp_report = PerfReport()
    PerfConfig.COUNTER_REPORT = temp_report

    try:
        yield temp_report
    except Exception as e:
        logger.warning("Counter report: Unexpected error, saving anyway: {}", e)

    PerfConfig.COUNTER_REPORT = None

    if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
        return

    if PerfConfig.TEST_COUNTER == 0:
        return

    worker_id = _report_id(worker_id)
    merged = _module_report(
        f"{test_module}.{worker_id}.counters",
        temp_report,
        f"{test_module} counters (worker {worker_id})",
    )
    merged.dump_csv(
        TestConfig.PERF_DATA_DIR / f"{test_module}.{worker_id}.counters.csv"
    )


@pytest.fixture(scope="module", autouse=True)
def perf_report(request, worker_id):

    test_module = request.path.stem

    temp_report = PerfReport()
    PerfConfig.SHIFT_REPORTS = {shift: PerfReport() for shift in CODE_SHIFTS[1:]}

    try:
        yield temp_report
    except Exception as e:
        logger.warning("Perf: Unexpected error, saving report anyway: {}", e)

    if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
        return

    if PerfConfig.TEST_COUNTER == 0:
        return

    worker_id = _report_id(worker_id)
    _dump_perf_report(test_module, worker_id, temp_report)
    for shift, report in PerfConfig.SHIFT_REPORTS.items():
        with _shift_output(shift):
            _dump_perf_report(test_module, worker_id, report)


@contextlib.contextmanager
def _shift_output(shift):
    saved_dir, saved_tag = TestConfig.PERF_DATA_DIR, os.environ.get("PERF_RUN_TAG")
    TestConfig.PERF_DATA_DIR = TestConfig.ARTEFACTS_DIR / f"temp_perf_data_p{shift}"
    os.environ["PERF_RUN_TAG"] = f"p{shift}"
    try:
        yield
    finally:
        TestConfig.PERF_DATA_DIR = saved_dir
        if saved_tag is None:
            os.environ.pop("PERF_RUN_TAG", None)
        else:
            os.environ["PERF_RUN_TAG"] = saved_tag


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Merge an xdist worker's ``--ulp-emit`` measurements and ``--check-variant-collapse``
    records into the controller's."""
    from . import ulp_sweep

    ulp_sweep.merge_measured(
        getattr(node, "workeroutput", {}).get(ulp_sweep.WORKEROUTPUT_KEY)
    )
    variant_collapse_check.merge(
        getattr(node, "workeroutput", {}).get(variant_collapse_check.WORKEROUTPUT_KEY)
    )


def _finish_variant_collapse_check(session):
    """Under ``--check-variant-collapse``, fail the session if a compile group split.

    The verdict is printed by pytest_terminal_summary, which starts on a fresh line.
    """
    if not variant_collapse_check.ENABLED:
        return
    split = variant_collapse_check.split_groups(variant_collapse_check.RECORDS)
    if not split:
        session.config._llk_variant_collapse_report = (
            f"--check-variant-collapse: {len(variant_collapse_check.RECORDS)} id(s) checked, "
            "every compile group hashes to one variant id"
        )
        return
    session.config._llk_variant_collapse_report = variant_collapse_check.format_report(
        split
    )
    if session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _finish_ulp_emit(session):
    """Under ``--ulp-emit``, write the session's measurements into the table once; a
    refusal fails a clean session and leaves an interrupted one's status alone."""
    from . import ulp_sweep
    from .ulp_table import TABLE_PATH

    if not ulp_sweep.EMIT:
        return
    if TestConfig.BUILD_MODE == BuildMode.PRODUCE or session.config.option.collectonly:
        # The producer only compiles, and --collect-only runs nothing: neither measures.
        _ulp_emit_line(
            session, "--ulp-emit: nothing runs in this session; nothing to write"
        )
        return
    try:
        if not ulp_sweep.MEASURED:
            raise RuntimeError("nothing was measured, so the table was not touched")
        # The hook also runs after a Ctrl-C, with INTERRUPTED already in `exitstatus`.
        clean = session.testsfailed == 0 and session.exitstatus == pytest.ExitCode.OK
        written = ulp_sweep.finish_emit(get_chip_architecture(), clean, TABLE_PATH)
        message = f"--ulp-emit: rewrote {len(written)} op(s) in {TABLE_PATH.name}"
    except (RuntimeError, ValueError) as exc:
        # A ValueError is a TableError: the table on disk does not load, or the rewrite
        # would not (`write_table_file` reads its dump back first); nothing was written.
        message = f"--ulp-emit: {exc}"
        if session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    _ulp_emit_line(session, message)


def _ulp_emit_line(session, message):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(message)
    else:
        print(message)


def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput"):
        if _sim_host_pid is not None:
            tt_exalens_init.cleanup_global_context()
        # Each worker measured its own share; the controller merges them in
        # pytest_testnodedown and writes the table once.
        from . import ulp_sweep

        if ulp_sweep.EMIT:
            session.config.workeroutput[ulp_sweep.WORKEROUTPUT_KEY] = (
                ulp_sweep.export_measured()
            )
        if variant_collapse_check.ENABLED:
            session.config.workeroutput[variant_collapse_check.WORKEROUTPUT_KEY] = (
                variant_collapse_check.export()
            )
        return

    _finish_ulp_emit(session)
    _finish_variant_collapse_check(session)
    _store_split_durations(session)

    if not _HARDWARE_FREE and TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        combine_perf_reports()
        for shift in CODE_SHIFTS[1:]:
            with _shift_output(shift):
                combine_perf_reports()

        # This was set by pytest CLI argument in pytest_configure call
        if _RECORD_TEST_ORDER:
            order_processing.unify_files(_UNIFIED_ORDER_FILE)

        if TestConfig.WITH_COVERAGE:
            process_coverage_run_artefacts()

    _stop_sim_server()


# Skip decorators for specific architectures
# These decorators can be used to skip tests based on the architecture
# For example, if you want to skip a test for the "wormhole" architecture,
# decorate the test with @skip_for_wormhole.

skip_for_wormhole = pytest.mark.skipif(
    get_chip_architecture() == ChipArchitecture.WORMHOLE,
    reason="Test is not supported on Wormhole architecture",
)

skip_for_blackhole = pytest.mark.skipif(
    get_chip_architecture() == ChipArchitecture.BLACKHOLE,
    reason="Test is not supported on Blackhole architecture",
)

skip_for_quasar = pytest.mark.skipif(
    get_chip_architecture() == ChipArchitecture.QUASAR,
    reason="Test is not supported on Quasar architecture",
)

wormhole_only = pytest.mark.skipif(
    get_chip_architecture() != ChipArchitecture.WORMHOLE,
    reason="Test is only supported on Wormhole architecture",
)

blackhole_only = pytest.mark.skipif(
    get_chip_architecture() != ChipArchitecture.BLACKHOLE,
    reason="Test is only supported on Blackhole architecture",
)

quasar_only = pytest.mark.skipif(
    get_chip_architecture() != ChipArchitecture.QUASAR,
    reason="Test is only supported on Quasar architecture",
)

skip_for_coverage = pytest.mark.skipif(
    "config.coverage_enabled",
    reason="Coverage shouldn't be ran with this test",
)
