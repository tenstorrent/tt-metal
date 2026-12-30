# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# You need to run these tests from python_env that is created with ./create_venv.sh
# You also need to install everything needed to run tt-triage.py in that environment
# Run manually ./tools/tt-triage.py --help to see if it works and install requirements

from collections import Counter, deque
from dataclasses import fields
from datetime import timedelta
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time

import pytest


metal_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
triage_script = os.path.join(metal_home, "tools", "tt-triage.py")
triage_home = os.path.join(metal_home, "tools", "triage")


# Add triage tools directory to Python path
sys.path.insert(0, triage_home)


import triage
from triage import CheckType, run_script, ScriptArguments
from triage_hw_utils import device_has_firmware
from serializers import strip_rich_markup
from ttexalens.context import Context, NocId
from ttexalens.tt_exalens_init import init_ttexalens
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.tt_exalens_lib import parse_elf, read_from_device


triage.progress_disabled = True  # Disable progress bars for tests


def logged_errors() -> list[str]:
    """The failed checks reported so far, formatted the way triage prints them."""
    return [check.formatted_message for check in triage.CHECKS if check.type is CheckType.ERROR]


def assert_same_values(actual, expected, where: str) -> None:
    """Fails with the first difference. A plain assert makes pytest diff the sequences, which takes minutes with -v."""
    if actual is None:
        pytest.fail(f"{where}: no values", pytrace=False)
    if actual == expected:
        return
    index = next((i for i, (a, e) in enumerate(zip(actual, expected)) if a != e), min(len(actual), len(expected)))
    pytest.fail(
        f"{where}: {len(actual)} values, expected {len(expected)}; first difference at index {index}: "
        f"got {list(actual[index : index + 4])}, expected {list(expected[index : index + 4])}",
        pytrace=False,
    )


# Mapping of hang application paths to their expected test results
HANG_APP_ADD_2_INTEGERS = "tools/tests/triage/hang_apps/add_2_integers_hang/triage_hang_app_add_2_integers_hang"
HANG_APP_ADD_2_INTEGERS_LIGHTWEIGHT_ASSERT = f"{HANG_APP_ADD_2_INTEGERS} with lightweight asserts"
HANG_APP_TTNN_ADD_INTEGERS = (
    "tools/tests/triage/hang_apps/ttnn_add_integers_hang/triage_hang_app_ttnn_add_integers_hang"
)
HANG_APP_MESH_SOCKET = "tools/tests/triage/hang_apps/mesh_socket_hang/mesh_socket_hang.py"
HANG_APP_DEVICE_TENSORS = "tools/tests/triage/hang_apps/device_tensors/device_tensors.py"

# The tensors the device tensors app plants
sys.path.insert(0, os.path.join(metal_home, os.path.dirname(HANG_APP_DEVICE_TENSORS)))
import device_tensor_cases as cases

MESH_SOCKET_FIFO_SIZE = 1024

SIMULATOR_HANG_DEADLINE_SECONDS = int(os.environ.get("TT_TRIAGE_SIMULATOR_HANG_DEADLINE_SECONDS", "900"))
SIMULATOR_POLL_INTERVAL_SECONDS = 2
APP_SHUTDOWN_TIMEOUT_SECONDS = 20

HANG_APP_EXPECTED_RESULTS = {
    HANG_APP_ADD_2_INTEGERS: {
        "lightweight_asserts": {
            "kernel_name": "add_2_tiles_hang",
            "compute_cores_hang": True,
            "first_callstack_file": "add_2_tiles_hang.cpp",
            "first_callstack_line": 46,
        },
        "callstacks": {
            "device_to_check": 0,
            "location_to_check": "0,0",  # Only check this core location
            "cores_to_check": {
                "trisc0": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
                "trisc1": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
                "trisc2": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
            },
        },
    },
    HANG_APP_TTNN_ADD_INTEGERS: {
        "lightweight_asserts": {
            "kernel_name": "add_2_tiles_hang",
            "compute_cores_hang": True,
            "first_callstack_file": "add_2_tiles_hang.cpp",
            "first_callstack_line": 46,
        },
        "callstacks": {
            "device_to_check": 0,
            "location_to_check": "0,0",
            "cores_to_check": {
                "trisc0": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
                "trisc1": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
                "trisc2": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 46,
                },
            },
        },
        "running_operations": {
            "expected_op_name_contains": "AddIntegersHang",
            "assert_no_na": True,
        },
    },
    HANG_APP_ADD_2_INTEGERS_LIGHTWEIGHT_ASSERT: {
        "lightweight_asserts": {
            "kernel_name": "add_2_tiles_hang",
            "compute_cores_hang": True,
            "assert_code": "ASSERT(magic == n)",
        },
        "callstacks": {
            "device_to_check": 0,
            "location_to_check": "0,0",
            "cores_to_check": {
                "trisc0": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 43,
                },
                "trisc1": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 43,
                },
                "trisc2": {
                    "file": "add_2_tiles_hang.cpp",
                    "line": 43,
                },
            },
        },
    },
}


class AppOutput:
    RETAINED_LINES = 20000

    def __init__(self, proc: subprocess.Popen, ready_line: str | None = None):
        self._lock = threading.Lock()
        self._chunks: deque[str] = deque(maxlen=self.RETAINED_LINES)
        self._ready_line = ready_line
        self.ready_line_seen = False
        # Set when ready_line arrives or both streams close (the app exited), so the fixture can sleep on it.
        self.stop_waiting = threading.Event()
        streams = (proc.stdout, proc.stderr)
        self._open_streams = len(streams)
        for stream in streams:
            threading.Thread(target=self._drain, args=(stream,), daemon=True).start()

    def _drain(self, stream) -> None:
        try:
            for line in iter(stream.readline, b""):
                text = line.decode("utf-8", errors="replace")
                with self._lock:
                    self._chunks.append(text)
                if self._ready_line is not None and self._ready_line in text:
                    self.ready_line_seen = True
                    self.stop_waiting.set()
        except (ValueError, OSError):
            pass  # the pipe was closed under us while the app was being torn down
        finally:
            with self._lock:
                self._open_streams -= 1
                if self._open_streams == 0:
                    self.stop_waiting.set()

    def text(self) -> str:
        with self._lock:
            return "".join(self._chunks)

    def print(self) -> None:
        # Pytest will only display this if the test fails.
        print("\n=== Application output ===")
        print(self.text() or "(empty)")


def compute_risc_names(location: OnChipCoordinate, neo_id: int | None) -> set[str]:
    return {
        risc.risc_location.risc_name
        for risc in location.device.get_block(location).all_riscs
        if risc.risc_location.neo_id == neo_id and risc.risc_location.risc_name.startswith("trisc")
    }


def hang_is_in_place(context: Context, expected_results: dict) -> bool:
    expected = expected_results.get("callstacks")
    if not expected:
        return True

    location_str = expected.get("location_to_check")
    wanted = len(expected.get("cores_to_check", {})) or 1
    for device in context.devices.values():
        location = OnChipCoordinate.create(location_str, device)
        halted = 0
        for risc_debug in location.device.get_block(location).all_riscs:
            try:
                if risc_debug.is_halted():
                    halted += 1
            except Exception:
                continue
        if halted >= wanted:
            return True
    return False


def wait_for_simulated_hang(proc: subprocess.Popen, output: AppOutput, app: str, expected_results: dict) -> Context:
    deadline = time.monotonic() + SIMULATOR_HANG_DEADLINE_SECONDS
    context: Context | None = None
    consecutive_ready = 0
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"{app} exited with {proc.returncode} before its device hung.\n{output.text()}")
        try:
            if context is None:
                context = init_ttexalens()
            consecutive_ready = consecutive_ready + 1 if hang_is_in_place(context, expected_results) else 0
            if consecutive_ready >= 2:
                return context
        except Exception:
            consecutive_ready = 0

        if time.monotonic() > deadline:
            stage = "start its simulator" if context is None else "reach its hang"
            raise RuntimeError(
                f"{app} did not {stage} within {SIMULATOR_HANG_DEADLINE_SECONDS}s. Raise "
                f"TT_TRIAGE_SIMULATOR_HANG_DEADLINE_SECONDS if the simulator is simply slow.\n{output.text()}"
            )
        time.sleep(SIMULATOR_POLL_INTERVAL_SECONDS)


@pytest.fixture(scope="class")
def cause_hang_with_app(request):
    # Reset the device state after the hang if set in environment
    if os.environ.get("TT_METAL_RESET_DEVICE_AFTER_HANG", "0") == "1":
        subprocess.run(["tt-smi", "-r"], check=True)

    global metal_home

    app, args, app_configuration, timeout = request.param
    os.environ.pop("TT_METAL_LOGS_PATH", None)
    min_devices = app_configuration.get("min_devices", 1)

    on_simulator = bool(os.environ.get("TT_METAL_SIMULATOR"))
    if on_simulator and app_configuration.get("auto_timeout", False):
        pytest.skip("Automatic hang detection cannot be exercised on a simulator")

    if on_simulator and min_devices > 1:
        pytest.skip(f"{app} needs {min_devices} chips, and a simulator hosts one config")

    if not on_simulator:
        request.cls.exalens_context = init_ttexalens()
        if len(request.cls.exalens_context.devices) < min_devices:
            pytest.skip(f"{app} needs {min_devices} chips")

    if app.endswith(".py"):
        # Python apps live in the source tree and need this venv's interpreter, not the system one.
        cmd = [sys.executable, os.path.join(metal_home, app)]
    else:
        cmd = [os.path.join(metal_home, "build", app)]
    # Pull TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS out of the outside env, so only configurations that set it get it.
    env = {key: value for key, value in os.environ.items() if key != "TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS"}
    proc = subprocess.Popen(
        cmd + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**env, **app_configuration.get("env", {})},
    )

    # An app that hangs nothing names the line it prints once its state is ready.
    ready_line = app_configuration.get("ready_line")
    output = AppOutput(proc, ready_line or "Device timeout detected as expected.")
    try:
        expected_results = app_configuration.get("expected_results", {})
        if on_simulator:
            request.cls.exalens_context = wait_for_simulated_hang(proc, output, app, expected_results)
        else:
            auto_timeout = app_configuration.get("auto_timeout", False)
            # auto_timeout apps print a line once they detect their own hang and then stay alive; expect_running ones
            # stay wedged.
            expect_running = app_configuration.get("expect_running", False)
            if auto_timeout or ready_line:
                # Sleep until the application reports its own hang (or that it is ready), exits, or the timeout runs out
                output.stop_waiting.wait(timeout)
                if not output.ready_line_seen:
                    failure = f"The application did not {'get ready' if ready_line else 'hang as expected'}"
                    failure += "." if proc.poll() is None else f" (exit code {proc.returncode})."
                    # Print process output for debugging
                    print(failure)
                    output.print()
                    raise RuntimeError(failure)
            elif expect_running:
                # Wait for the application to hang itself
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    pass

                # Check if the process has exited
                if proc.returncode is not None:
                    # Print process output for debugging
                    print("The application did not hang as expected.")
                    output.print()
                    raise RuntimeError("The application did not hang as expected.")
            else:
                time.sleep(timeout)

        request.cls.app_configuration = app_configuration
        request.cls.expected_results = expected_results
        request.cls.app_output = output

        yield
    finally:
        # Clean up the hung application
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=APP_SHUTDOWN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        output.print()


@pytest.mark.parametrize(
    "cause_hang_with_app",
    [
        (
            # Automatic hang detection with timeout inside the app, fast dispatch
            # with lightweight asserts on
            HANG_APP_ADD_2_INTEGERS,
            [],
            {
                "auto_timeout": True,
                "env": {
                    "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.5",
                    "TT_TRIAGE_HANG_APP_STAY_ALIVE": "1",
                    "TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS": "1",
                    "TT_METAL_WATCHER_DISABLE_ASSERT": "1",
                },
                "expected_results": HANG_APP_EXPECTED_RESULTS[HANG_APP_ADD_2_INTEGERS_LIGHTWEIGHT_ASSERT],
            },
            60,
        ),
        (
            # Automatic hang detection with timeout inside the app, slow dispatch
            HANG_APP_ADD_2_INTEGERS,
            [],
            {
                "auto_timeout": True,
                "env": {
                    "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.5",
                    "TT_TRIAGE_HANG_APP_STAY_ALIVE": "1",
                    "TT_METAL_SLOW_DISPATCH_MODE": "1",
                },
                "expected_results": HANG_APP_EXPECTED_RESULTS[HANG_APP_ADD_2_INTEGERS],
            },
            60,
        ),
        (
            # TTNN-dispatched hang: auto detection, fast dispatch
            HANG_APP_TTNN_ADD_INTEGERS,
            [],
            {
                "auto_timeout": True,
                "env": {
                    "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.5",
                    "TT_TRIAGE_HANG_APP_STAY_ALIVE": "1",
                },
                "expected_results": HANG_APP_EXPECTED_RESULTS[HANG_APP_TTNN_ADD_INTEGERS],
            },
            60,
        ),
        (
            # TTNN-dispatched hang: auto detection, slow dispatch
            HANG_APP_TTNN_ADD_INTEGERS,
            [],
            {
                "auto_timeout": True,
                "env": {
                    "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.5",
                    "TT_TRIAGE_HANG_APP_STAY_ALIVE": "1",
                    "TT_METAL_SLOW_DISPATCH_MODE": "1",
                },
                "expected_results": HANG_APP_EXPECTED_RESULTS[HANG_APP_TTNN_ADD_INTEGERS],
            },
            60,
        ),
    ],
    indirect=True,
)
@pytest.mark.usefixtures("cause_hang_with_app")
class TestTriage:
    app_configuration: dict
    exalens_context: Context

    def test_triage_help(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--help"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0
        stdout = result.stdout.decode("utf-8")
        assert "Usage:" in stdout
        assert "triage " in stdout
        assert "Options:" in stdout

    def test_triage_executes_no_errors(self):
        global triage_script

        result = subprocess.run(
            [triage_script],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_verbosity(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--verbosity=4", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_with_noc_0(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--noc-id=0", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_skip_version_check(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--skip-version-check", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_print_script_times(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--print-script-times", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_verbose(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "-vvv", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    def test_triage_disable_colors(self):
        global triage_script

        result = subprocess.run(
            [triage_script, "--disable-colors", "--run=test_output"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert len(result.stderr) == 0

    # Tests below test individual triage scripts

    def test_check_arc(self):
        result = self.run_triage_script("check_arc.py")

        if not self.any_device_has_firmware():
            assert result is None, "check_arc.py has no ARC to report on, so it should return nothing"
            pytest.skip("No device exposes firmware that triage can read")
        assert result is not None, "Expected non-None result from check_arc.py"
        for check in result:
            assert check.result is not None, "Expected non-None result for each ARC check"

            assert (
                check.result.location == check.device_description.device.arc_block.location
            ), f"Incorrect ARC location: {check.result.location}"
            assert 0 < check.result.clock_mhz < 10000, f"Invalid ARC clock: {check.result.clock_mhz}"
            assert (
                timedelta(seconds=0) < check.result.uptime < timedelta(days=8 * 365)
            ), f"Invalid ARC uptime: {check.result.uptime}"

    def test_device_telemetry(self):
        result = self.run_triage_script("device_telemetry.py")

        if not self.any_device_has_firmware():
            assert result is None, "device_telemetry.py has no telemetry to report, so it should return nothing"
            pytest.skip("No device exposes firmware that triage can read")
        self.assert_no_errors_or_none_in_result(result)

    def test_firmware_versions(self):
        result = self.run_triage_script("firmware_versions.py")

        if not self.any_device_has_firmware():
            assert result is None, "firmware_versions.py has no firmware to report, so it should return nothing"
            pytest.skip("No device exposes firmware that triage can read")
        self.assert_no_errors_or_none_in_result(result)

    def test_check_binary_integrity(self):
        self.run_triage_script("check_binary_integrity.py", argv=["--dump-mismatch"])

    def test_check_binary_integrity_reports_mismatch(self):
        # Corrupt 4 bytes of the first RISC's firmware in L1 and check that the report shows them
        location = OnChipCoordinate.create("0,0", self.exalens_context.devices[0])
        risc_location = location.noc_block.all_riscs[0].risc_location
        dispatcher_data = self.run_triage_script("dispatcher_data.py", assert_failure_checks=False)
        core_data = dispatcher_data.get_cached_core_data(risc_location)
        text = parse_elf(core_data.firmware_path, self.exalens_context).get_section_by_name(".text")
        address = text.address + 16
        expected = bytes(text.data[16:20])
        corrupted = bytes(b ^ 0xFF for b in expected)
        l1 = dispatcher_data.l1_memory_access(location)
        try:
            l1.write(address, corrupted)
            self.run_triage_script("check_binary_integrity.py", argv=["--dump-mismatch"], assert_failure_checks=False)
        finally:
            l1.write(address, expected)

        errors = [check for check in triage.CHECKS if check.type is CheckType.ERROR]
        assert len(errors) == 1, logged_errors()
        assert errors[0].location == location and errors[0].risc_name == risc_location.risc_name
        message = "".join(errors[0].message.split())
        for info in (f"4/{len(text.data)}", f"{address:08x}", f"expected:{expected.hex()}", f"found:{corrupted.hex()}"):
            assert info in message, errors[0].message

    def test_check_cb_inactive(self):
        self.run_triage_script("check_cb_inactive.py")

    def test_check_core_magic(self):
        self.run_triage_script("check_core_magic.py")

    def test_check_l1_status(self):
        self.run_triage_script("check_l1_status.py")

    def test_check_eth_status(self):
        self.run_triage_script("check_eth_status.py")

    def test_check_noc_locations(self):
        self.run_triage_script("check_noc_locations.py")

    def test_check_noc_status(self):
        self.run_triage_script("check_noc_status.py", assert_failure_checks=False)

        # Some mismatches may occur on unused cores.
        non_state_failures = [failure for failure in logged_errors() if "Mismatched state" not in failure]
        assert (
            len(non_state_failures) == 0
        ), f"Check NOC status check failed with {len(non_state_failures)} failures: {non_state_failures}"

    def test_dump_circular_buffers(self):
        result = self.run_triage_script("dump_circular_buffers.py")
        self.skip_unless_circular_buffers(result)
        assert result is not None, "Expected CB rows for the hung core"

        # The app's dataflow buffers are laid out as circular buffers here, in the order the program declares
        # them -- in0, in1, out -- each taking the lowest free slot. The compute kernel waited on the two inputs,
        # then hit ebreak before popping them or pushing the output.
        location = OnChipCoordinate.create("0,0", result[0].device_description.device)
        counts = {row.result.cb: (row.result.pushed, row.result.popped) for row in result if row.location == location}
        assert counts == {0: (1, 0), 1: (1, 0), 2: (0, 0)}, f"Unexpected CB state on (0,0): {counts}"

    def test_dump_circular_buffers_content(self):
        result = self.run_triage_script("dump_circular_buffers.py", argv=["--include-cb-content"])
        self.skip_unless_circular_buffers(result)
        assert result is not None, "Expected CB rows for the hung core"
        location = OnChipCoordinate.create("0,0", result[0].device_description.device)
        rows = {row.result.cb: row.result for row in result if row.location == location}
        # The hang app fills its two input tiles with random bf16 values in [0, 14] and [0, 8].
        for cb, limit in ((0, 14.0), (1, 8.0)):
            data = bytes.fromhex(rows[cb].content)
            assert len(data) == rows[cb].size
            values = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for (u,) in struct.iter_unpack("<H", data)]
            assert all(0.0 <= v <= limit for v in values), f"CB{cb} does not hold the input tile"

    def test_dump_fabric_stream_regs(self):
        self.run_triage_script("dump_fabric_stream_regs.py")

    def test_dump_fast_dispatch(self):
        self.run_triage_script("dump_fast_dispatch.py")

    def test_dump_lightweight_asserts(self):
        result = self.run_triage_script("dump_lightweight_asserts.py")

        assert result is not None, "Expected non-None result from dump_lightweight_asserts.py"

        # Get expected results from configuration, skip detailed checks if not provided
        expected = self.expected_results.get("lightweight_asserts")
        if not expected:
            return  # No expected results configured, just verify it runs without failures

        if expected.get("compute_cores_hang"):
            # The whole compute pipeline stops on the kernel's ebreak, so every compute core of the
            # NEO that ran it should report -- and nothing else should.
            reported = {(check.neo_id, check.risc_name) for check in result}
            neo_ids = {neo_id for neo_id, _ in reported}
            assert len(neo_ids) == 1, f"Expected one NEO to have run the compute kernel, got {neo_ids}"
            expected_risc_names = compute_risc_names(result[0].location, next(iter(neo_ids)))
            risc_names = {name for _, name in reported}
            assert risc_names == expected_risc_names, f"Expected {expected_risc_names}, got {risc_names}"
            assert len(result) == len(reported), f"Expected one result per core, got {len(result)} for {reported}"

        for check in result:
            assert check.result is not None, f"Expected non-None result for {check.risc_name}"

            # Verify kernel name if specified
            expected_kernel_name = expected.get("kernel_name")
            if expected_kernel_name:
                assert (
                    check.result.kernel_name == expected_kernel_name
                ), f"{check.risc_name}: Expected kernel_name '{expected_kernel_name}', got '{check.result.kernel_name}'"

            # Verify callstack exists and has entries
            callstack = check.result.kernel_callstack_with_message.callstack.callstack
            assert callstack and len(callstack) > 0, f"{check.risc_name}: Callstack is empty"

            # Verify first callstack entry if specified
            first_entry = callstack[0]
            expected_file = expected.get("first_callstack_file")
            expected_line = expected.get("first_callstack_line")
            if expected_file or expected_line:
                assert (
                    first_entry.file_info is not None
                ), f"{check.risc_name}: Expected file_info on first callstack entry, got None"

            if expected_file:
                assert first_entry.file_info.file.endswith(
                    expected_file
                ), f"{check.risc_name}: Expected file ending with '{expected_file}', got '{first_entry.file_info.file}'"

            if expected_line:
                assert (
                    first_entry.file_info.line == expected_line
                ), f"{check.risc_name}: Expected line {expected_line}, got {first_entry.file_info.line}"

            # Verify the quoted ASSERT if specified
            expected_assert_code = expected.get("assert_code")
            if expected_assert_code:
                code = strip_rich_markup(check.result.kernel_callstack_with_message.code_line)
                assert (
                    code == expected_assert_code
                ), f"{check.risc_name}: Expected {expected_assert_code!r}, got {code!r}"

    def test_dump_configuration(self):
        result = self.run_triage_script("dump_configuration.py")
        assert result is not None, "Expected non-None result from dump_configuration.py"
        assert len(result) > 0, "Expected at least one configuration entry"

    def test_dump_running_operations(self):
        result = self.run_triage_script("dump_running_operations.py")

        expected = self.expected_results.get("running_operations")
        if not expected:
            return

        assert result is not None, "Expected non-None result from dump_running_operations.py"
        assert len(result) > 0, "Expected at least one running operation in dump_running_operations output"

        live_ops = [op for op in result if op.host_assigned_id]
        assert len(live_ops) > 0, (
            "Expected at least one running op with a non-zero host_assigned_id; "
            "got only background entries (op_id == 0)"
        )

        if expected.get("assert_no_na"):
            for op in live_ops:
                assert op.operation_name != "N/A", (
                    f"Op id {op.host_assigned_id}: operation_name resolved to N/A. "
                    f"Dispatcher host_assigned_id failed to lookup against "
                    f"Inspector getMeshWorkloadRuntimeEntries()."
                )
                assert op.operation_parameters != "N/A", (
                    f"Op id {op.host_assigned_id}: operation_parameters resolved to N/A. "
                    f"Op was named '{op.operation_name}' but params were empty in Inspector."
                )

        expected_name = expected.get("expected_op_name_contains")
        if expected_name:
            matching = [op for op in live_ops if expected_name in op.operation_name]
            assert len(matching) > 0, (
                f"No running op with name containing '{expected_name}'. "
                f"Got: {[op.operation_name for op in live_ops]}"
            )
            assert any(
                "writer_1_tile: tensor::out[0]=0x2, tensor::out[1]=0x800, ct_marker=0x5678" in op.compile_time_args
                for op in matching
            ), f"Writer compile-time args missing. Got: {[op.compile_time_args for op in matching]}"
            assert any(
                re.fullmatch(r"writer_1_tile: incremented_semaphore=0x[0-9a-f]+, tensor::out=0x[0-9a-f]+", line)
                for op in matching
                for line in op.common_runtime_args
            ), f"Writer common runtime args missing. Got: {[op.common_runtime_args for op in matching]}"

    def test_dump_semaphores(self):
        result = self.run_triage_script("dump_semaphores.py")
        assert result is not None, "Expected semaphore rows for the hung core"

        # The hang app bumps (0,0)'s program semaphore 0 -> 2 and one GlobalSemaphore 5 -> 6; the one at 3 is untouched,
        # so it is hidden. The program semaphore cannot start anywhere but zero -- Quasar only allows zero, and a non-zero
        # start is deprecated on every architecture -- so it is the global one that shows a non-zero initial is reported.
        location = OnChipCoordinate.create("0,0", result[0].device_description.device)
        rows = {
            (row.result.kind, row.result.id, row.result.value, row.result.initial)
            for row in result
            if row.location == location
        }
        assert rows == {("program", 0, 2, 0), ("global", None, 6, 5)}, f"Unexpected semaphores on (0,0): {rows}"

    def test_dump_watcher_ringbuffer(self):
        self.run_triage_script("dump_watcher_ringbuffer.py")

    def test_dump_risc_debug_signals(self):
        self.run_triage_script("dump_risc_debug_signals.py")

    def test_dump_aggregated_callstacks(self):
        os.environ["TT_TRIAGE_ENABLE_AGGREGATED_CALLSTACKS"] = "1"
        try:
            result = self.run_triage_script("dump_aggregated_callstacks.py")
            assert result is not None, "Expected non-None result from dump_aggregated_callstacks.py"

            # If we have valid kernel names, validate against expected results
            valid_rows = [row for row in result if row.kernel_name is not None]
            if len(valid_rows) > 0:
                expected = self.expected_results.get("lightweight_asserts")
                if expected and expected.get("kernel_name"):
                    expected_kernel_name = expected["kernel_name"]
                    expected_file = expected.get("first_callstack_file")

                    # Find aggregated row(s) with the expected kernel
                    matching_rows = [row for row in valid_rows if row.kernel_name == expected_kernel_name]
                    if len(matching_rows) > 0:
                        row = matching_rows[0]

                        # An aggregated row groups cores across locations, so it names a risc but no
                        # single core to look up. Assert what is left and is still true everywhere:
                        # the cores that stop on the kernel's ebreak are the compute ones.
                        if expected.get("compute_cores_hang"):
                            assert row.risc_name.startswith(
                                "trisc"
                            ), f"Expected a compute core to have hung, got '{row.risc_name}'"

                        # Validate callstack if expected
                        if expected_file and row.callstack:
                            callstack = row.callstack.callstack
                            assert len(callstack) > 0, "Expected non-empty callstack in aggregated row"
                            matching_entries = [
                                e for e in callstack if e.file_info and e.file_info.file.endswith(expected_file)
                            ]
                            assert len(matching_entries) > 0, (
                                f"Expected file '{expected_file}' not found in aggregated callstack. "
                                f"Callstack files: {[e.file_info.file if e.file_info else None for e in callstack]}"
                            )

        finally:
            os.environ.pop("TT_TRIAGE_ENABLE_AGGREGATED_CALLSTACKS", None)

    # Running dump_callstacks with --full-callstack or --gdb-callstack breaks brisc so that it cannot be halted
    # and it affects other tests in the same test class, so we move it to be run last.
    def test_dump_callstacks(self):
        semaphores = self.run_triage_script("dump_semaphores.py")
        result = self.run_triage_script("dump_callstacks.py", argv=["--full-callstack"])

        assert result is not None, "Expected non-None result from dump_callstacks.py"

        # Get expected results from configuration
        expected = self.expected_results.get("callstacks")
        if not expected:
            # No expected results configured, just do basic validation
            return

        # Validate expected cores
        cores_to_check = expected.get("cores_to_check", {})
        location_to_check = expected.get("location_to_check")
        device_to_check = expected.get("device_to_check")

        # Filter results to only the expected cores and location
        filtered_results = result
        if location_to_check and device_to_check is not None:
            device = result[0].device_description.device  # Get device from first result
            expected_coord = OnChipCoordinate.create(location_to_check, device)
            filtered_results = [
                check
                for check in result
                if check.location == expected_coord and check.device_description.device.id == device_to_check
            ]

        results_by_risc = {check.risc_name: check for check in filtered_results if check.risc_name in cores_to_check}

        for risc_name, expected_data in cores_to_check.items():
            assert risc_name in results_by_risc, f"Expected {risc_name} in results, got {list(results_by_risc.keys())}"

            check = results_by_risc[risc_name]
            assert check.result is not None, f"Expected non-None result for {risc_name}"
            assert hasattr(check.result, "frame_locals"), f"{risc_name}: Expected a Locals column with --full-callstack"

            # Verify core is halted (stuck on ebreak)
            risc_debug = check.location.noc_block.get_risc_debug(risc_name, check.neo_id)
            assert risc_debug.is_halted(), f"{risc_name}: Core is not halted (not stuck on ebreak)"

            # Verify callstack
            callstack_with_message = check.result.kernel_callstack_with_message
            callstack = callstack_with_message.callstack
            assert len(callstack) > 0, f"{risc_name}: Callstack is empty"

            # Every local the debugger returned a value for must appear in the Locals column, once per frame it is in
            frame_locals = check.result.frame_locals or ""
            expected_locals = Counter(
                var.name for frame in callstack for var in frame.locals if var.value is not None and var.name
            )
            for name, count in expected_locals.items():
                shown = len(re.findall(rf"\b{re.escape(name)}\b", frame_locals))
                assert (
                    shown >= count
                ), f"{risc_name}: local '{name}' has a value in {count} frame(s) but is shown {shown} time(s)"

            # Verify callstack contains expected file and line
            expected_file = expected_data.get("file")
            expected_line = expected_data.get("line")
            if expected_file:
                # Search through callstack to find the expected file/line
                matching_entries = [
                    entry for entry in callstack if entry.file_info and entry.file_info.file.endswith(expected_file)
                ]
                assert len(matching_entries) > 0, (
                    f"{risc_name}: Expected file '{expected_file}' not found in callstack. "
                    f"Callstack files: {[entry.file_info.file if entry.file_info else None for entry in callstack]}"
                )

                if expected_line is not None:
                    # Find entry with matching file and line
                    matching_entry = next(
                        (entry for entry in matching_entries if entry.file_info.line == expected_line), None
                    )
                    assert matching_entry is not None, (
                        f"{risc_name}: Expected file '{expected_file}' at line {expected_line} not found. "
                        f"Found {expected_file} at lines: {[entry.file_info.line for entry in matching_entries]}"
                    )

        def names_and_values(kernel_args):
            return [(arg.name, arg.value) for arg in kernel_args]

        incremented_semaphore = next(
            row.result.address for row in semaphores if row.result.kind == "global" and row.result.initial == 5
        )
        args = {check.result.dispatcher_core_data.kernel_name: check.result.kernel_args for check in filtered_results}
        writer, reader, compute = args["writer_1_tile"], args["reader_binary_1_tile"], args["add_2_tiles_hang"]
        assert names_and_values(writer.compile_time_args) == [
            ("tensor::out[0]", 2),
            ("tensor::out[1]", 2048),
            ("ct_marker", 0x5678),
        ]
        assert names_and_values(writer.runtime_args) == [("rt_marker", 0x9ABC), (None, 0x1234)]
        assert [arg.name for arg in writer.common_runtime_args] == ["incremented_semaphore", "tensor::out"]
        assert writer.common_runtime_args[0].value == incremented_semaphore
        assert names_and_values(reader.compile_time_args) == [
            ("tensor::in0[0]", 2),
            ("tensor::in0[1]", 2048),
            ("tensor::in1[0]", 2),
            ("tensor::in1[1]", 2048),
        ]
        assert reader.runtime_args == []
        assert [arg.name for arg in reader.common_runtime_args] == ["tensor::in0", "tensor::in1"]
        assert (compute.compile_time_args, compute.runtime_args, compute.common_runtime_args) == ([], [], [])

    def skip_unless_circular_buffers(self, result) -> None:
        """Skip where dump_circular_buffers has nothing to read: it covers Gen1 circular buffers only.

        Quasar's dataflow buffers are not built on circular buffers, so there the script reports nothing --
        checked rather than assumed, since what it must do there is return quietly, not fail.
        """
        if not any(device.is_wormhole() or device.is_blackhole() for device in self.exalens_context.devices.values()):
            assert result is None, "dump_circular_buffers.py has no circular buffers to report here"
            pytest.skip("dump_circular_buffers covers Wormhole and Blackhole only")

    def any_device_has_firmware(self) -> bool:
        return any(device_has_firmware(device) for device in self.exalens_context.devices.values())

    def assert_no_errors_or_none_in_result(self, result: list | None):
        assert result is not None, "Expected non-None result"
        assert len(result) > 0, "Expected at least one row"

        for check in result:
            device_id = check.device_description.device.id
            assert check.result is not None, f"No result for device {device_id}"

            for field in fields(check.result):
                value = str(getattr(check.result, field.name))
                assert (
                    "none" not in value.lower() and "error" not in value.lower()
                ), f"Device {device_id} field '{field.name}' is {value!r}"

    def run_triage_script(
        self,
        script_name: str,
        args: ScriptArguments = None,
        argv: list[str] = [],
        return_result: bool = True,
        assert_failure_checks: bool = True,
    ):
        global triage_home

        triage.CHECKS.clear()
        result = run_script(
            script_path=os.path.join(triage_home, script_name),
            args=args,
            context=self.exalens_context,
            argv=argv,
            return_result=return_result,
        )

        if assert_failure_checks:
            failures = logged_errors()
            assert len(failures) == 0, f"{script_name} failed with {len(failures)} failures: {failures}"

        return result


@pytest.mark.parametrize(
    "cause_hang_with_app",
    [
        (
            HANG_APP_MESH_SOCKET,
            [str(MESH_SOCKET_FIFO_SIZE)],
            {"expect_running": True},
            15,
        ),
    ],
    indirect=True,
)
@pytest.mark.skipif(bool(os.environ.get("TT_METAL_SIMULATOR")), reason="Not supported on a simulator yet")
@pytest.mark.usefixtures("cause_hang_with_app")
class TestMeshSocketTriage:
    exalens_context: Context

    def test_dump_sockets(self):
        global triage_home

        def dump(script):
            triage.CHECKS.clear()
            result = run_script(
                script_path=os.path.join(triage_home, script),
                context=self.exalens_context,
                argv=[],
                return_result=True,
            )
            failures = logged_errors()
            assert not failures, f"{script} failed with: {failures}"
            assert result is not None, f"Expected {script} rows while the sockets are wedged"
            return result

        sender_checks = dump("dump_sender_sockets.py")
        receiver_checks = dump("dump_receiver_sockets.py")
        sender_rows = [check.result for check in sender_checks]
        receiver_rows = [check.result for check in receiver_checks]
        checks = sender_checks + receiver_checks
        device_of = {id(check.result): check.device_description.device.id for check in checks}
        location_of = {id(check.result): check.location for check in checks}

        def core_label(row):
            return f"dev{device_of[id(row)]} ({location_of[id(row)]})"

        for row in sender_rows + receiver_rows:
            assert row.fifo_size == MESH_SOCKET_FIFO_SIZE
            # Node is the core's own fabric node, so it agrees with the device the row came from.
            assert row.node == f"chip{device_of[id(row)]}/mesh0"

        # The host sockets: the host wrote half the H2D fifo, and the D2H kernel wedged on its full fifo
        # because the host never reads it.
        h2d = [row for row in receiver_rows if row.peer == "host"]
        d2h = [row for row in sender_rows if row.peer == "host"]
        assert len(h2d) == 1, f"Expected 1 H2D receiver row, got {len(h2d)}"
        assert len(d2h) == 1, f"Expected 1 D2H sender row, got {len(d2h)}"
        assert h2d[0].sent == MESH_SOCKET_FIFO_SIZE // 2, "Expected the host to write half the H2D fifo"
        assert h2d[0].acked == 0, "Expected no acks, since nothing on the chip reads the H2D fifo"
        # A D2H downstream is a host address, so Downstream Addr reads N/A. wr_off comes from the kernel's
        # locals, which triage cannot read for this kernel, so it is not checked.
        assert (d2h[0].downstream_config_addr, d2h[0].num_downstreams, d2h[0].downstream) == (None, 1, 0)
        assert d2h[0].sent == MESH_SOCKET_FIFO_SIZE, "Expected the D2H kernel to have filled the fifo"
        assert d2h[0].acked == 0, "Expected no acks, since the host never reads"

        # The D2D sockets, all on one chip: a 1:1 pair, plus a fan-out sender feeding two receiver cores.
        # The fan-out sender is a single core, so it contributes one row per downstream. No op runs on
        # these sockets, so nothing reaches their receivers.
        senders = [row for row in sender_rows if row.peer != "host"]
        receivers = [row for row in receiver_rows if row.peer != "host"]
        pair_senders = [row for row in senders if row.num_downstreams == 1]
        fanout_senders = [row for row in senders if row.num_downstreams == 2]
        assert len(pair_senders) == 1, f"Expected 1 paired sender row, got {len(pair_senders)}"
        assert len(fanout_senders) == 2, f"Expected 2 fan-out sender rows, got {len(fanout_senders)}"
        assert len(receivers) == 3, f"Expected 3 receiver rows, got {len(receivers)}"
        assert all(row.sent == 0 for row in receivers), "Expected nothing sent to the D2D receivers"

        # The fan-out rows come from one core, so they share its config buffer and differ
        # only in which downstream they describe.
        assert len({r.config_addr for r in fanout_senders}) == 1, "Fan-out rows should share one config buffer"
        assert len({str(location_of[id(r)]) for r in fanout_senders}) == 1, "Fan-out rows should share one core"
        assert sorted(r.downstream for r in fanout_senders) == [0, 1]
        assert len({r.peer for r in fanout_senders}) == 2, "Each downstream should name its own receiver core"

        # Downstream Addr is the documented join key between the two dumps: it names the peer receiver's
        # config buffer. The fan-out receivers are pages of one buffer, so they share an address and both
        # match. Peer names the core at the other end, so each side names the other's Dev and Loc.
        receivers_by_config_addr: dict[int, list] = {}
        for row in receivers:
            receivers_by_config_addr.setdefault(row.config_addr, []).append(row)
        for snd in senders:
            matched = receivers_by_config_addr.get(snd.downstream_config_addr)
            assert matched, f"Sender at {snd.config_addr:#x} points at no receiver row"
            assert snd.peer in {core_label(rcv) for rcv in matched}, f"Sender peer {snd.peer} is not its receiver"
            for rcv in matched:
                assert rcv.peer == core_label(snd), f"Receiver peer {rcv.peer} is not its sender"
        assert len(receivers_by_config_addr[fanout_senders[0].downstream_config_addr]) == 2


def memory_value(location: OnChipCoordinate, data_type: str, address: str):
    """The value at an address dump_tensors shows: of a block float, at its byte (and half) and its exponent's."""
    if data_type == "UINT32":
        return struct.unpack("<I", read_from_device(location, int(address, 16), num_bytes=4))[0]
    match = re.fullmatch(r"(0x[0-9a-f]+)( lo| hi)? \(exp (0x[0-9a-f]+)\)", address)
    assert match, address
    byte = read_from_device(location, int(match[1], 16), num_bytes=1)[0]
    code = {" lo": byte & 0xF, " hi": byte >> 4, None: byte}[match[2]]
    exponent = read_from_device(location, int(match[3], 16), num_bytes=1)[0]
    bits = 8 if data_type == "BFLOAT8_B" else 4
    sign, mantissa = code >> (bits - 1), code & ((1 << (bits - 1)) - 1)
    # The mantissa's top bit is worth 2 ** (exponent - 127).
    return (-1) ** sign * mantissa * 2.0 ** (exponent - 127 - (bits - 2))


def op_params_tensors(parameters: str) -> list[dict[str, str]]:
    """The tensors of dump_running_operations' Op Params, each as its top-level key -> value."""
    tensors: list[dict[str, str]] = []
    for line in parameters.splitlines():
        if line.startswith("Tensor["):
            tensors.append({})
        elif tensors and ": " in line:
            key, _, value = line.strip().partition(": ")
            tensors[-1].setdefault(key, value)
    return tensors


@pytest.mark.parametrize(
    "cause_hang_with_app",
    [
        (
            HANG_APP_DEVICE_TENSORS,
            [],
            {
                "ready_line": cases.READY_LINE,
                # For the per-core allocated tensor.
                "env": {"TT_METAL_ALLOCATOR_MODE_HYBRID": "1"},
            },
            180,  # several programs to compile on a cold kernel cache
        ),
    ],
    indirect=True,
)
@pytest.mark.skipif(bool(os.environ.get("TT_METAL_SIMULATOR")), reason="Not supported on a simulator yet")
@pytest.mark.usefixtures("cause_hang_with_app")
class TestTensorsTriage:
    exalens_context: Context
    app_output: AppOutput

    @pytest.fixture(params=[NocId.NOC0, NocId.NOC1], ids=lambda noc: noc.name)
    def noc(self, request):
        """Reads over this NOC: a DRAM bank has an endpoint for each, and on Blackhole they are different cores."""
        original_noc = self.exalens_context.noc_id
        self.exalens_context.noc_id = request.param
        yield request.param
        self.exalens_context.noc_id = original_noc

    def ids(self) -> dict[str, int]:
        """Name -> tensor id of each tensor the app planted, from the TENSOR_LINEs it printed."""
        lines = [line.split() for line in self.app_output.text().splitlines()]
        tensor_line = cases.TENSOR_LINE
        ids = {parts[1]: int(parts[2]) for parts in lines if len(parts) == 3 and parts[0] == tensor_line}
        assert ids, "The app printed no tensor ids"
        return ids

    def run(self, script: str, *argv: str):
        """What the triage script returns. Fails if it logs an error."""
        triage.CHECKS.clear()
        result = run_script(
            script_path=os.path.join(triage_home, script),
            context=self.exalens_context,
            argv=list(argv),
            return_result=True,
        )
        failures = logged_errors()
        assert not failures, f"{script} failed with: {failures}"
        return result

    def run_dump(self, *argv: str) -> list:
        """The checks dump_tensors returns, or [] if it lists nothing."""
        return self.run("dump_tensors.py", *argv) or []

    def dump(self, *argv: str) -> dict:
        """Rows of dump_tensors for every tensor the app planted, keyed by (name, logical Loc, shard), then device."""
        ids = self.ids()
        names_by_id = {tensor_id: name for name, tensor_id in ids.items()}
        result = self.run_dump(*(f"--tensor-id={tensor_id}" for tensor_id in ids.values()), "--all-values", *argv)

        rows: dict = {}
        for check in result:
            row = check.result
            assert row.tensor_id in names_by_id, f"Unexpected tensor {row.tensor_id}"
            name = names_by_id[row.tensor_id]
            core = None if row.location is None else row.location.to_str("logical")
            by_device = rows.setdefault((name, core, row.shard), {})
            device = check.device_description.device.id
            assert device not in by_device, f"Two rows for {name}, core {core}, shard {row.shard}, device {device}"
            by_device[device] = row
        # The app puts the same tensors on every chip, except those it puts on one chip only.
        single_device = {case.name for case in cases.SHARDED if case.single_device}
        single_device.add(cases.PER_CORE_VIEW)
        for (name, _, _), by_device in rows.items():
            if name in single_device:
                assert len(by_device) == 1, f"{name} must be dumped on its one device, not {sorted(by_device)}"
            else:
                assert set(by_device) == set(self.exalens_context.devices), f"{name} is not dumped on every device"
        return rows

    def dram_banks(self) -> dict[str, str]:
        """DRAM bank "b,0" -> the logical location of its endpoint for NOC0, which Loc shows, from the Inspector."""
        inspector_data = self.run("inspector_data.py")
        device = next(iter(self.exalens_context.devices.values()))
        banks = {}
        for record in inspector_data.getTensors().tensors:
            for region in record.regions or record.chipRegions[0].regions:
                if region.isDram and region.hasShardCore:
                    location = OnChipCoordinate(region.coreX, region.coreY, "noc0", device, "dram")
                    banks[f"{region.shardCore.x},{region.shardCore.y}"] = location.to_str("logical")
        return banks

    def expected_shards(self, case) -> dict:
        """cases.shards(case), with the cores as Loc shows them."""
        shards = cases.shards(case)
        if case.buffer != "DRAM":
            return shards
        banks = self.dram_banks()
        return {(banks[core], shard): shard_values for (core, shard), shard_values in shards.items()}

    def test_values(self, noc):
        rows = self.dump("--max-tensor-values=100000")
        for case in cases.INTERLEAVED:
            expected = cases.values(case)
            # A whole tensor is one row, without its padding.
            for device, row in rows[(case.name, None, None)].items():
                where = f"{case.name} on device {device}, over {noc.name}"
                assert (row.data_type, row.shape, row.shard_shape) == (case.data_type, list(case.shape), None), where
                assert_same_values(row.values, expected, where)
        for case in cases.SHARDED:
            expected = self.expected_shards(case)
            shards = {(core, shard) for name, core, shard in rows if name == case.name}
            assert shards == set(expected), f"Shards of {case.name}: {sorted(shards)}"
            # One row per shard, holding what the shard holds of the tensor.
            for (core, shard), (shape, values) in expected.items():
                for device, row in rows[(case.name, core, shard)].items():
                    where = f"{case.name}, core {core}, shard {shard}, device {device}, over {noc.name}"
                    assert (row.data_type, row.shape, row.shard_shape) == (
                        case.data_type,
                        list(case.shape),
                        shape,
                    ), where
                    assert_same_values(row.values, values, where)
            if case.buffer == "L1":
                # Per-core allocation gives a core its own address; the other tensors have one on every core.
                first_on_core = {core: shard for core, shard in sorted(expected, reverse=True)}
                first_shards = [rows[(case.name, core, shard)] for core, shard in first_on_core.items()]
                for device in first_shards[0]:
                    addresses = {by_device[device].address for by_device in first_shards}
                    assert (len(addresses) > 1) == case.per_core, f"Addresses of {case.name} on device {device}"

    def test_addresses_hold_their_values(self):
        # DRAM banks with several shards, an L1 interleaved tensor (each address gives its core), and block floats,
        # one with padding inside its tiles.
        names = [
            "dram_nd_sharded_tiles",
            "l1_uint32_transposed_32x16_tiles",
            "l1_bfloat8_padded_tiles",
            "dram_bfloat4_tiles",
        ]
        ids = self.ids()
        result = self.run_dump("--all-values", "--max-tensor-values=100000", *(f"--tensor-id={ids[n]}" for n in names))
        assert {check.result.tensor_id for check in result} == {ids[name] for name in names}
        for check in result:
            row, device = check.result, check.device_description.device
            assert len(row.addresses) == len(row.values), row.tensor_id
            for value, address in list(zip(row.values, row.addresses))[::37]:  # a sample
                core, _, address = address.rpartition(":")  # an interleaved row's address gives its core
                location = OnChipCoordinate.create(core, device, "noc0") if core else row.location
                assert memory_value(location, row.data_type, address) == value, f"{row.tensor_id} at {address}"

    def test_include_padding_shows_whole_shards(self):
        # The second shard on core 0,0 holds data only in its first 32 rows and columns.
        case = next(case for case in cases.SHARDED if case.name == "l1_nd_wide_edge_tiles")
        rows = self.dump("--include-padding", "--max-tensor-values=100000")
        height, width = case.shard_shape
        for (core, shard), ((held_rows, columns), values) in cases.shards(case).items():
            for row in rows[(case.name, core, shard)].values():
                assert row.shard_shape == [height, width]
                kept = [value for i in range(held_rows) for value in row.values[i * width : i * width + columns]]
                assert_same_values(kept, values, f"shard {shard} on {core}")
                for value, address in list(zip(row.values, row.addresses))[::37]:  # a sample, also of the padding
                    assert memory_value(row.location, row.data_type, address) == value, address
        # An interleaved tensor of 2x3 matrices of 33x65: whole tiles.
        for row in rows[("dram_uint32_batched_tiles", None, None)].values():
            assert (row.shape, row.shard_shape, len(row.values)) == ([2, 3, 64, 96], None, 2 * 3 * 64 * 96)
        # An address in that padding finds the shard.
        last = next(iter(rows[(case.name, "0,0", 3)].values())).addresses[-1]
        found = self.run_dump("--include-padding", f"--address={last}")
        assert (self.ids()[case.name], 3) in {(check.result.tensor_id, check.result.shard) for check in found}

    def test_lifetime(self):
        assert any(
            name.startswith(f"{cases.CAPTURED}_") for name in self.ids()
        ), "No ids printed for the captured tensor"
        rows = self.dump()
        # An id whose tensor is freed gets a warning.
        freed = self.ids()[cases.FREED]
        warnings = [check.formatted_message for check in triage.CHECKS if check.type is CheckType.WARNING]
        assert any(re.search(rf"No device tensor with id [\d, ]*\b{freed}\b", w) for w in warnings), warnings
        # Asked for by id, as the app printed them: a tensor whose memory is gone is not dumped, nor one that no
        # longer exists. Every other one is.
        gone = {cases.FREED, cases.DELETED, cases.RENAMED_NEW_ID, cases.CLOSED_SUBMESH}
        gone |= {cases.VIEW_OF_FREED, cases.FREED_PER_CORE_VIEW}
        printed = {name for name in self.ids() if not name.startswith(f"{cases.CAPTURED}_")}
        assert {name for name, _, _ in rows} == printed - gone, "Only existing tensors whose memory is allocated"
        # Each shows the values it holds now: written after it was made, or the result an op put in its place.
        expected = {
            cases.WRITTEN_VIEW: (cases.VIEW_SHAPE, cases.written_values()),
            cases.ACCUMULATED: (cases.ACCUMULATED_SHAPE, cases.accumulated_values()),
        }
        for name, (shape, values) in expected.items():
            for device, row in rows[(name, None, None)].items():
                assert row.shape == list(shape), f"{name} on device {device}"
                assert_same_values(row.values, values, f"{name} on device {device}")
        # The view's spare core holds no data and has no row: one row of its owner on each of the first cores.
        owner_shards = cases.shards(cases.PER_CORE_VIEW_OWNER).items()
        view_shards = {
            key: shard for key, shard in owner_shards if int(key[0].split(",")[0]) < cases.PER_CORE_VIEW_ROWS
        }
        assert {(core, shard) for name, core, shard in rows if name == cases.PER_CORE_VIEW} == set(view_shards)
        for (core, shard), (shape, values) in view_shards.items():
            for device, row in rows[(cases.PER_CORE_VIEW, core, shard)].items():
                assert row.shard_shape == shape, f"{cases.PER_CORE_VIEW}, core {core}, device {device}"
                assert_same_values(row.values, values, f"{cases.PER_CORE_VIEW}, core {core}, device {device}")

    def test_names(self):
        ids = self.ids()
        named = {name: ids[name] for name in [*cases.NAMED_ARGS, cases.NAMED_REPLACED]}
        rows = {
            check.result.tensor_id: check.result
            for check in self.run_dump(*(f"--tensor-id={tensor_id}" for tensor_id in named.values()))
        }
        # Each by its arg, as of the last launch: a compile-time, a common runtime and a per-core runtime arg.
        for name, arg in cases.NAMED_ARGS.items():
            assert rows[named[name]].names == [arg], f"{name}: {rows[named[name]].names}"
        # Not named: the common arg's tensor of the first launch, as the second gave it another.
        assert rows[named[cases.NAMED_REPLACED]].names == [], rows[named[cases.NAMED_REPLACED]].names

    def running_op(self):
        """dump_running_operations' row of the op the app left running."""
        added = self.ids()[cases.ADDED]
        # The app prints its ready line right after it queues the op: give the op a moment to start.
        for _ in range(10):
            result = self.run("dump_running_operations.py")
            if result:
                break
            time.sleep(0.5)
        ops = [
            op
            for op in result or []
            if any(t.get("id") == str(added) for t in op_params_tensors(op.operation_parameters))
        ]
        assert len(ops) == 1, f"Expected one running op that uses tensor {added}: {result}"
        return ops[0]

    def expected_tensors(self) -> list[tuple[str, str, list]]:
        """(name, role, first values) of the running op's tensors, in Op Params order."""
        return [
            (cases.ADDED, "input", [2 * value for value in cases.values(cases.RUNNING_INPUT)]),
            (cases.RUNNING_NAN.name, "input", cases.running_nan_values()),
            # Sharded: the values of its first shard.
            (cases.PER_CORE_VIEW_OWNER.name, "input", cases.shards(cases.PER_CORE_VIEW_OWNER)[("0,0", 0)][1]),
            (cases.RUNNING_OUTPUT.name, "output", cases.values(cases.RUNNING_OUTPUT)),
        ]

    def test_without_a_filter_the_running_op_tensors_are_dumped(self):
        ids = self.ids()
        op = self.running_op()
        label = f"op {op.host_assigned_id} {op.operation_name}"
        expected = self.expected_tensors()
        # Op Params give each tensor its id.
        tensors = op_params_tensors(op.operation_parameters)
        assert [(t["id"], t["role"]) for t in tensors] == [(str(ids[name]), role) for name, role, _ in expected]
        checks = self.run_dump()
        rows = [check.result for check in checks]
        # Also the tensors whose addresses its kernel gets as named args: a plain one and a blaze-style one.
        named = [cases.NAMED_ARG, cases.BLAZE_NAMED_ARG]
        # Every row on each device the op runs on, which is every device: one per tensor, or per shard if sharded.
        tensor_ids = [ids[name] for name, _, _ in expected] + [ids[case.name] for _, case in named]
        tensor_ids += [ids[cases.PER_CORE_VIEW_OWNER.name]] * (len(cases.shards(cases.PER_CORE_VIEW_OWNER)) - 1)
        assert sorted((check.result.tensor_id, check.device_description.device.id) for check in checks) == sorted(
            (tensor_id, device) for tensor_id in tensor_ids for device in self.exalens_context.devices
        )
        counts = {"input": 0, "output": 0}
        for name, role, values in expected:
            row = next(row for row in rows if row.tensor_id == ids[name])
            assert row.location is None or (row.location.to_str("logical"), row.shard) == ("0,0", 0), name
            shown = values[:8] + (["..."] if len(values) > 8 else [])  # the first 8, then "..." if there are more
            assert str(row.values) == str(shown), f"Values of {name}"  # str: NaN != NaN
            # Used by: the op's id and name, and the tensor's place among its inputs or outputs.
            assert row.used_by == [f"{label}, {role} {counts[role]}"], name
            counts[role] += 1
        for arg_name, case in named:
            row = next(row for row in rows if row.tensor_id == ids[case.name])
            assert row.used_by == [f"{label}, arg {arg_name}"], case.name
            assert row.names == [arg_name], f"Name of {case.name}: {row.names}"
        # --all-tensors: one row per tensor.
        everything = [check.result.tensor_id for check in self.run_dump("--all-tensors")]
        assert set(tensor_ids) <= set(everything) and len(everything) == len(set(everything))

    def test_made_by_names_the_op_that_wrote_the_tensor(self):
        ids = self.ids()
        op = self.running_op()
        names = [cases.RUNNING_OUTPUT.name, cases.ADDED, cases.RESHAPED, cases.RUNNING_NAN.name]
        rows = {
            check.result.tensor_id: check.result for check in self.run_dump(*(f"--tensor-id={ids[n]}" for n in names))
        }
        # The running op's output is its own; the sum is the add's, an op before it; a tensor written from the host
        # has none.
        assert rows[ids[cases.RUNNING_OUTPUT.name]].made_by == f"op {op.host_assigned_id} {op.operation_name}"
        made_by_add = rows[ids[cases.ADDED]].made_by
        assert int(made_by_add.split()[1]) < op.host_assigned_id, made_by_add
        # A reshape of another add's result, a view of a tensor that is gone: made by that add, through the view.
        made_by_reshaped = rows[ids[cases.RESHAPED]].made_by
        assert made_by_reshaped is not None and made_by_reshaped != made_by_add, made_by_reshaped
        assert made_by_reshaped.split()[2] == made_by_add.split()[2], made_by_reshaped
        assert rows[ids[cases.RUNNING_NAN.name]].made_by is None
