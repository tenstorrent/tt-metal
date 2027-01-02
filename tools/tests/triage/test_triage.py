# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# You need to run these tests from python_env that is created with ./create_venv.sh
# You also need to install everything needed to run tt-triage.py in that environment
# Run manually ./tools/tt-triage.py --help to see if it works and install requirements

from collections import Counter, deque
import contextlib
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
from types import SimpleNamespace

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
from ttexalens.context import Context
from ttexalens.tt_exalens_init import init_ttexalens
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.tt_exalens_lib import parse_elf
import tt_umd


triage.progress_disabled = True  # Disable progress bars for tests


def logged_errors() -> list[str]:
    """The failed checks reported so far, formatted the way triage prints them."""
    return [check.formatted_message for check in triage.CHECKS if check.type is CheckType.ERROR]


# Mapping of hang application paths to their expected test results
HANG_APP_ADD_2_INTEGERS = "tools/tests/triage/hang_apps/add_2_integers_hang/triage_hang_app_add_2_integers_hang"
HANG_APP_ADD_2_INTEGERS_LIGHTWEIGHT_ASSERT = f"{HANG_APP_ADD_2_INTEGERS} with lightweight asserts"
HANG_APP_TTNN_ADD_INTEGERS = (
    "tools/tests/triage/hang_apps/ttnn_add_integers_hang/triage_hang_app_ttnn_add_integers_hang"
)
HANG_APP_MESH_SOCKET = "tools/tests/triage/hang_apps/mesh_socket_hang/mesh_socket_hang.py"

MESH_SOCKET_FIFO_SIZE = 1024

SIMULATOR_HANG_DEADLINE_SECONDS = int(os.environ.get("TT_TRIAGE_SIMULATOR_HANG_DEADLINE_SECONDS", "900"))
SIMULATOR_POLL_INTERVAL_SECONDS = 2
# Printed by print_launch_marker() in hang_apps/launch_marker.hpp, which says why; change the two together.
SIMULATOR_LAUNCH_MARKER = "[hang-app] launching the workload that hangs."
# Printed by report_teardown_finished() in hang_apps/stop_simulation_on_termination.hpp once the teardown that a signal
# started has run to the end, which releases the simulator only if the app had brought it up (see
# simulator_release_problem); change the two together. The app writes its "[hang-app] " prefix separately, and the
# message in one write, which another writer to its stderr cannot split.
SIMULATOR_TEARDOWN_FINISHED = "teardown finished; the simulator has been released."
# Printed by handle_termination_signal(), in the same header, when it takes a signal and before it makes a second one
# of that kind fatal; change the two together. The handler writes this text in one write too.
SIMULATOR_SIGNAL_TAKEN = "received signal "
# The handler's line up to the signal number, prefix included, which nothing else prints. The cleanup sends no SIGINT to
# an app that has printed it. The app writes its prefix separately, so another writer to its stderr can split the line;
# the cleanup then sends its SIGINT as if the line had not come.
SIMULATOR_SIGNAL_LINE = "[hang-app] " + SIMULATOR_SIGNAL_TAKEN
APP_SHUTDOWN_TIMEOUT_SECONDS = 20
# How long an app's last lines may take to come through its pipes after it has exited.
APP_OUTPUT_GRACE_SECONDS = 5
# How long the cleanup lets a simulator app's output show SIMULATOR_SIGNAL_LINE before it sends its own SIGINT. The
# handler prints the line as soon as it takes a signal, so this only has to cover the line's way through the pipe. Keep
# it short: it also gives an app interrupted as it starts that much longer to start its simulator job.
APP_SIGNAL_CHECK_SECONDS = 0.1
# The signals the fixture takes while a simulator app runs, each with the handler Python starts with.
INTERRUPT_SIGNALS = (
    (signal.SIGINT, signal.default_int_handler),
    (signal.SIGTERM, signal.SIG_DFL),
    (signal.SIGHUP, signal.SIG_DFL),
)
# The fixture raises a KeyboardInterrupt for one of those signals only this long after the last one it raised.
INTERRUPT_REPEAT_SECONDS = 3

# A mark, not a skip inside the fixture: on silicon the fixture starts by resetting the board when
# TT_METAL_RESET_DEVICE_AFTER_HANG=1, and a mark skips before the fixture runs.
SIMULATOR_ONLY = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR"),
    reason="Simulator-only configuration; on silicon the auto_timeout configurations run these apps",
)
# The ids simulator_configuration() has declared, which TT_TRIAGE_TEST_ATTACH_TO_RUNNING_APP may name.
SIMULATOR_CONFIGURATION_IDS: list[str] = []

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

    def __init__(self, proc: subprocess.Popen, ready_line: str | None = None, noted_lines: tuple[str, ...] = ()):
        self._lock = threading.Condition()
        self._chunks: deque[str] = deque(maxlen=self.RETAINED_LINES)
        self._ready_line = ready_line
        self.ready_line_seen = False
        self._noted_lines = noted_lines
        # Noted as they arrive: output that follows, from a simulator the app started, can push them out of the deque.
        self._lines_seen: set[str] = set()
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
                    for noted_line in self._noted_lines:
                        if noted_line in text:
                            self._lines_seen.add(noted_line)
                            self._lock.notify_all()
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
                    self._lock.notify_all()

    def text(self) -> str:
        with self._lock:
            return "".join(self._chunks)

    def wait_for_line(self, line: str, timeout: float) -> bool:
        """Whether line, one of noted_lines, has arrived, waiting up to timeout seconds for it while the app's pipes are
        open: an app's last lines can still be in them after it has exited."""
        with self._lock:
            self._lock.wait_for(lambda: line in self._lines_seen or self._open_streams == 0, timeout)
            return line in self._lines_seen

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


def fail_if_cards_are_visible() -> None:
    """Fail on a host with Tenstorrent cards. Unless told which simulation server to attach to, which tt-triage cannot
    be, tt-exalens and tt-triage look for cards before they look for one, and on a card whose cores read as halted, a
    test that writes to L1 would write to the card's."""
    cards = tt_umd.PCIDevice.enumerate_devices()
    if cards:
        pytest.fail(
            f"TT_METAL_SIMULATOR is set, but this host has Tenstorrent cards (PCI devices {cards}), and tt-exalens and "
            "tt-triage look for cards before they look for a simulation server. Run the simulator configurations on a "
            "host without cards.",
            pytrace=False,
        )


def simulation_server_problem(directory: str) -> str | None:
    """Why no simulation server is serving in directory, or None if one is. tt-exalens would start a simulator from any
    other directory."""
    if not os.path.isdir(directory):
        return "no such directory"
    try:
        role = tt_umd.SimulationConnector.role_for(directory)
    except Exception as error:  # UMD raises for a directory whose server is gone
        return str(error).splitlines()[0]
    return None if role == tt_umd.SimulationConnector.Role.CLIENT else "no server is serving there"


def fail_unless_only_simulation_server(directory: str | None) -> None:
    """Fail unless directory holds the only simulation server under TMPDIR, or, when directory is None, unless there is
    none there yet. Told no server, tt-exalens and tt-triage attach to the only one there, and fail if there are
    several; tt-triage, which the command-line tests run, has no option to name one."""
    found = [os.path.realpath(server.directory) for server in tt_umd.SimulationConnector.list_servers()]
    if directory is None and found:
        pytest.fail(
            f"Simulation server directories are already present: {', '.join(found)}. tt-exalens and tt-triage "
            "count each as a running server, including one left behind by a server that is gone, so they would not "
            "know which is the hang app's. Stop those servers or remove your own leftovers, or run pytest with a "
            "TMPDIR of its own.",
            pytrace=False,
        )
    if directory is not None and found != [os.path.realpath(directory)]:
        pytest.fail(
            f"tt-triage, which the command-line tests run, attaches to the only simulation server under TMPDIR, and "
            f"finds {', '.join(found) if found else 'none'} there rather than just {directory}. Run pytest with the "
            "TMPDIR the app ran with, and with no other simulation server, or leftover of one, under it.",
            pytrace=False,
        )


@contextlib.contextmanager
def past_capture(request):
    """Print straight to the terminal while pytest is capturing output: when an interrupt ends a fixture's setup or
    teardown, pytest drops what that phase printed."""
    capture = request.config.pluginmanager.getplugin("capturemanager")
    if capture is None:
        yield
        return
    with capture.global_and_fixture_disabled():
        yield


def simulator_release_problem(
    app: str, proc: subprocess.Popen, output: AppOutput | None, killed: bool, sent_sigint: bool
) -> str | None:
    """Why a simulator job the app started may still be running after the app has exited, or None if the app reported
    that its teardown ran to the end after it launched its workload, or if it started nothing."""
    launched = output is not None and output.ready_line_seen
    if (
        proc.returncode == -signal.SIGINT
        and not launched
        and not (output is not None and output.wait_for_line(SIMULATOR_SIGNAL_TAKEN, APP_OUTPUT_GRACE_SECONDS))
    ):
        # The first thing the app's main() does, stop_simulation_on_termination(), installs a SIGINT handler that prints
        # SIMULATOR_SIGNAL_TAKEN before it makes a second SIGINT fatal. Without that message, the app died of a SIGINT
        # before that handler was in place, so it had started nothing.
        return None
    if output is not None and output.wait_for_line(SIMULATOR_TEARDOWN_FINISHED, APP_OUTPUT_GRACE_SECONDS):
        if launched:
            return None
        return f"{app} was stopped before it launched its workload, so a simulator job it started may still be running."
    if killed:
        stop = "its SIGINT" if sent_sigint else "the signal it had taken"
        ended = f"did not exit within {APP_SHUTDOWN_TIMEOUT_SECONDS}s of {stop} and was killed"
    elif proc.returncode < 0:
        ended = f"was killed by signal {-proc.returncode}"
    else:
        ended = f"exited with status {proc.returncode}"
    return (
        f"{app} {ended} without reporting that its teardown ran to the end, so its simulator job may still be running: "
        f"its output lacks {SIMULATOR_TEARDOWN_FINISHED!r}."
    )


def wait_for_simulated_hang(
    app: str,
    expected_results: dict,
    proc: subprocess.Popen | None = None,
    output: AppOutput | None = None,
    context: Context | None = None,
) -> Context:
    """Wait until the app's cores read halted twice in a row, and return the tt-exalens context.

    For an app the fixture started, pass its process and its output, whose ready line must be SIMULATOR_LAUNCH_MARKER:
    the wait then fails if the app exits, and attaches and reads the device only after the launch line. In attach mode,
    pass the context already attached to the app instead; whoever started the app has waited for that line.
    """
    deadline = time.monotonic() + SIMULATOR_HANG_DEADLINE_SECONDS
    consecutive_ready = 0
    last_error: Exception | None = None
    while True:
        if proc is not None and proc.poll() is not None:
            app_output = output.text() if output is not None else ""
            raise RuntimeError(f"{app} exited with {proc.returncode} before its device hung.\n{app_output}")
        # Read the device only after the launch line; print_launch_marker() in hang_apps/launch_marker.hpp says why.
        launched = output is None or output.ready_line_seen
        if launched:
            try:
                if context is None:
                    context = init_ttexalens()
                    last_error = None
                consecutive_ready = consecutive_ready + 1 if hang_is_in_place(context, expected_results) else 0
                if consecutive_ready >= 2:
                    return context
            except Exception as error:
                last_error = error
                consecutive_ready = 0

        if time.monotonic() > deadline:
            within = f"within {SIMULATOR_HANG_DEADLINE_SECONDS}s"
            if not launched:
                reason = (
                    f"did not print {SIMULATOR_LAUNCH_MARKER!r} {within}: the simulator may not have started (see the "
                    "app's output below), or the hang app was built before that line was added and needs a rebuild"
                )
            elif context is None:
                reason = f"could not be attached to {within}"
            else:
                reason = f"did not reach its hang {within}"
            if last_error is not None:
                reason += f" (last error: {last_error!r})"
            app_output = f"\n{output.text()}" if output is not None else ""
            raise RuntimeError(
                f"{app} {reason}. Raise TT_TRIAGE_SIMULATOR_HANG_DEADLINE_SECONDS if the simulator is simply slow."
                f"{app_output}"
            )
        time.sleep(SIMULATOR_POLL_INTERVAL_SECONDS)


@pytest.fixture(scope="class")
def cause_hang_with_app(request):
    on_simulator = bool(os.environ.get("TT_METAL_SIMULATOR"))
    # Reset the device state after the hang if set in environment. A simulator run hangs no card.
    if not on_simulator and os.environ.get("TT_METAL_RESET_DEVICE_AFTER_HANG", "0") == "1":
        subprocess.run(["tt-smi", "-r"], check=True)

    global metal_home

    app, args, app_configuration, timeout = request.param
    os.environ.pop("TT_METAL_LOGS_PATH", None)
    min_devices = app_configuration.get("min_devices", 1)

    if on_simulator and app_configuration.get("auto_timeout", False):
        pytest.skip("Automatic hang detection cannot be exercised on a simulator")

    if on_simulator and min_devices > 1:
        pytest.skip(f"{app} needs {min_devices} chips, and a simulator hosts one config")

    if on_simulator:
        fail_if_cards_are_visible()

    attached_configuration = os.environ.get("TT_TRIAGE_TEST_ATTACH_TO_RUNNING_APP")
    if on_simulator and attached_configuration:
        # Attach to a hang app started by hand instead of starting one, which saves an app start and a simulator boot
        # on every pytest run. The variable names the configuration the app was started for; the others skip.
        if attached_configuration not in SIMULATOR_CONFIGURATION_IDS:
            pytest.fail(
                f"TT_TRIAGE_TEST_ATTACH_TO_RUNNING_APP={attached_configuration!r} names no simulator configuration; "
                f"use one of {', '.join(SIMULATOR_CONFIGURATION_IDS)}",
                pytrace=False,
            )
        if app_configuration.get("id") != attached_configuration:
            pytest.skip(f"The running hang app was started for {attached_configuration}")
        # Left to find a server itself, tt-exalens attaches to any one it finds alone, which need not be this app's.
        server_directory = os.environ.get("TT_TRIAGE_TEST_SIMULATION_SERVER", "")
        problem = simulation_server_problem(server_directory)
        if problem is not None:
            pytest.fail(
                f"No simulation server is serving in TT_TRIAGE_TEST_SIMULATION_SERVER={server_directory!r} "
                f"({problem}). Set it to the directory in the running app's 'Simulation host serving sockets in "
                "<directory>' log line.",
                pytrace=False,
            )
        fail_unless_only_simulation_server(server_directory)
        expected_results = app_configuration.get("expected_results", {})
        # Attach once, so that a missing app fails here: retrying would attach as soon as an app's server comes up,
        # while its Tensix tile is still held in reset. Then wait for the hang as for an app the fixture starts.
        try:
            context = init_ttexalens(simulation_directory=server_directory)
        except Exception as error:
            raise RuntimeError(
                f"Could not attach to the simulation server in {server_directory}; check that it is the {app} started "
                "for this configuration, and that the app has printed its launch line"
            ) from error
        request.cls.exalens_context = wait_for_simulated_hang(app, expected_results, context=context)
        request.cls.app_configuration = app_configuration
        request.cls.expected_results = expected_results
        yield
        return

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
    if on_simulator:
        # Serving the simulated chip over sockets has been opt-in since #60565, and wait_for_simulated_hang attaches
        # to that server. It also turns on -g for the kernels on a simulator, which the callstack tests need.
        env["TT_METAL_SIMULATOR_SERVE_OVER_SOCKETS"] = "1"
        fail_unless_only_simulation_server(None)

    # While a simulator app runs, take SIGINT, SIGTERM and SIGHUP, unless someone else handles them, and raise a
    # KeyboardInterrupt for them, so that the cleanup below stops the app. In its own session the app gets none of the
    # signals sent to pytest's process group, and SIGTERM and SIGHUP would kill pytest without stopping it, leaving it,
    # or the simulator job it started, running. Hold the signals while the app starts and during the cleanup, which an
    # interrupt would cut short, and raise one that came meanwhile afterwards. Otherwise raise one per
    # INTERRUPT_REPEAT_SECONDS: `timeout` sends each signal to pytest and to its group, and passes a terminal's Ctrl-C
    # on to both again, and a second KeyboardInterrupt on its way to the cleanup could cut it short. A signal that comes
    # later raises another, in case triage swallowed the first; shouldstop ends the session after the current test even
    # if every one is swallowed.
    taken_signals = {
        signum: default for signum, default in INTERRUPT_SIGNALS if on_simulator and signal.getsignal(signum) is default
    }
    interrupted = False
    interrupt_raised_at = None
    holding_interrupts = True

    def take_interrupt(signum, frame):
        nonlocal interrupted, interrupt_raised_at
        interrupted = True
        request.session.shouldstop = f"received {signal.Signals(signum).name}"
        if holding_interrupts:
            return
        now = time.monotonic()
        if interrupt_raised_at is None or now - interrupt_raised_at >= INTERRUPT_REPEAT_SECONDS:
            interrupt_raised_at = now
            raise KeyboardInterrupt

    proc = None
    output = None
    tests_finished = False
    try:
        for signum in taken_signals:
            signal.signal(signum, take_interrupt)
        proc = subprocess.Popen(
            cmd + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**env, **app_configuration.get("env", {})},
            # On a simulator the app needs exactly one SIGINT, which the finally below sends unless the app has taken a
            # signal already, to tear down and release the simulator: a second one kills it before it does. In a
            # session of its own, a Ctrl-C reaches only pytest.
            start_new_session=on_simulator,
        )
        output = AppOutput(
            proc,
            SIMULATOR_LAUNCH_MARKER if on_simulator else "Device timeout detected as expected.",
            (SIMULATOR_SIGNAL_TAKEN, SIMULATOR_SIGNAL_LINE, SIMULATOR_TEARDOWN_FINISHED) if on_simulator else (),
        )
        holding_interrupts = False
        if interrupted:
            interrupt_raised_at = time.monotonic()
            raise KeyboardInterrupt

        expected_results = app_configuration.get("expected_results", {})
        if on_simulator:
            request.cls.exalens_context = wait_for_simulated_hang(app, expected_results, proc, output)
        else:
            auto_timeout = app_configuration.get("auto_timeout", False)
            # auto_timeout apps print a line once they detect their own hang and then stay alive; expect_running ones
            # stay wedged.
            expect_running = app_configuration.get("expect_running", False)
            if auto_timeout:
                # Sleep until the application reports its own hang, exits, or the timeout runs out
                output.stop_waiting.wait(timeout)
                if not output.ready_line_seen:
                    # Print process output for debugging
                    print("The application did not hang as expected.")
                    output.print()
                    raise RuntimeError("The application did not hang as expected.")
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

        yield
        tests_finished = True
    finally:
        holding_interrupts = True
        app_label = f"{app} ({app_configuration.get('id')})"
        problem = None
        try:
            if proc is not None:
                # Clean up the hung application. On a simulator, an app whose output shows that it has taken a signal,
                # for example from a `pkill -INT -f triage` that matched pytest too, is tearing down already and needs
                # no SIGINT: after a SIGINT, a second one would kill it before it releases the simulator. Send the
                # SIGINT even if the check is cut short, as a pytest-timeout alarm would.
                killed = False
                sent_sigint = True
                try:
                    if on_simulator and output is not None:
                        sent_sigint = not output.wait_for_line(SIMULATOR_SIGNAL_LINE, APP_SIGNAL_CHECK_SECONDS)
                finally:
                    if sent_sigint:
                        proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=APP_SHUTDOWN_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    killed = True
                if on_simulator:
                    problem = simulator_release_problem(app_label, proc, output, killed, sent_sigint)
        finally:
            # SIGINT last, so that no KeyboardInterrupt cuts this short; the app is gone, so SIGTERM and SIGHUP can now
            # kill pytest without leaving it behind.
            for signum, default in reversed(taken_signals.items()):
                signal.signal(signum, default)
        # pytest drops what a setup or teardown printed when an interrupt ends it, so then show past its capture what
        # may need doing about the simulator.
        with past_capture(request) if interrupted and problem is not None else contextlib.nullcontext():
            if problem is not None:
                print(f"\n{problem}")
            if output is not None:
                output.print()
        if interrupted and interrupt_raised_at is None:
            raise KeyboardInterrupt
        if problem is not None and not interrupted:
            # Stop the session after the current test: another app would wait for a simulator this one's job may still
            # hold.
            request.session.shouldfail = f"{app_label} may have left its simulator job running"
            if tests_finished:
                # pytest finalizes the fixture as the configuration's last test tears down or, when another
                # configuration follows, as that configuration's first test sets up, which this then fails. A failed
                # setup keeps its own error, with the problem in its output.
                pytest.fail(problem, pytrace=False)


def simulator_configuration(config_id: str, app: str, env: dict[str, str], expected_results: dict):
    """A hang configuration only a simulator runs. In slow dispatch a simulator waits for the cores with no operation
    timeout, so the app blocks for good on its hang. When the fixture starts the app, it reads the device only after the
    app's launch line, and hands it to the tests once the cores halt. It does not use the timeout field on a simulator.
    """
    SIMULATOR_CONFIGURATION_IDS.append(config_id)
    return pytest.param(
        (app, [], {"id": config_id, "env": env, "expected_results": expected_results}, None),
        id=config_id,
        marks=SIMULATOR_ONLY,
    )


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
        # The auto_timeout configurations above skip on a simulator. These three run there instead, in slow dispatch,
        # the one mode the Quasar 1x3 emulator can run, since it has no dispatch cores.
        # add_2_integers_hang, which blocks in Finish.
        simulator_configuration(
            "sim_add2_slow",
            HANG_APP_ADD_2_INTEGERS,
            {"TT_METAL_SLOW_DISPATCH_MODE": "1"},
            HANG_APP_EXPECTED_RESULTS[HANG_APP_ADD_2_INTEGERS],
        ),
        # add_2_integers_hang with lightweight asserts on, which silicon runs in fast dispatch.
        simulator_configuration(
            "sim_add2_slow_lwassert",
            HANG_APP_ADD_2_INTEGERS,
            {
                "TT_METAL_SLOW_DISPATCH_MODE": "1",
                "TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS": "1",
                "TT_METAL_WATCHER_DISABLE_ASSERT": "1",
            },
            HANG_APP_EXPECTED_RESULTS[HANG_APP_ADD_2_INTEGERS_LIGHTWEIGHT_ASSERT],
        ),
        # ttnn_add_integers_hang, which blocks in its read-back of the result.
        simulator_configuration(
            "sim_ttnn_slow",
            HANG_APP_TTNN_ADD_INTEGERS,
            {"TT_METAL_SLOW_DISPATCH_MODE": "1"},
            HANG_APP_EXPECTED_RESULTS[HANG_APP_TTNN_ADD_INTEGERS],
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

    def test_check_l1_ecc(self):
        self.run_triage_script("check_l1_ecc.py")

    def test_check_noc_responses(self):
        result = self.run_triage_script("check_noc_responses.py")
        # A tile has a row only if its requests and responses differ while its NoC is idle.
        assert not result, f"Unbalanced NoC requests: {[(str(row.location), row.result) for row in result]}"

    def test_check_pcie_health(self):
        result = self.run_triage_script("check_pcie_health.py")
        if result is None and os.environ.get("TT_METAL_SIMULATOR"):
            pytest.skip("A simulated device has no PCI address")
        assert result, "Expected a row for every device on PCIe"
        for row in result:
            pcie = row.result
            assert re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]", pcie.pci_bdf), pcie.pci_bdf
            assert pcie.link_speed and pcie.max_speed, f"No link speed for {pcie.pci_bdf}"
            assert (
                pcie.link_width and pcie.max_width and pcie.link_width <= pcie.max_width
            ), f"Bad link width for {pcie.pci_bdf}: {pcie.link_width} of {pcie.max_width}"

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


@pytest.mark.parametrize(
    "is_wormhole, raw, expected",
    [(True, 0x00075000, "7.5.0"), (False, 0x00010D01, "1.13.1")],
    ids=["wormhole", "blackhole"],
)
def test_firmware_versions_eth_fw_decoding(monkeypatch, is_wormhole, raw, expected):
    import firmware_versions
    import triage_hw_utils

    monkeypatch.setattr(triage_hw_utils, "read_firmware_telemetry_entry", lambda device_id, tag: raw)
    monkeypatch.setattr(firmware_versions, "device_has_firmware", lambda device: True)
    device = SimpleNamespace(id=0, is_wormhole=lambda: is_wormhole)

    assert firmware_versions.get_firmware_versions(device).eth_fw == expected
