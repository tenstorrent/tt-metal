# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Up-front precompile for a ttnn pytest run.

Before the tests run for real, every test body runs once in a dry run (ttnn.device.BeginDryRun): nothing is sent to
the device, and each program the body would have launched has its kernel builds queued. The queue is built between
the two passes, with no device open and no test running, and the real pass starts when the last build is done: it
finds the kernels in Metal's kernel cache and its tests do not wait for them.

    pytest -p tests.plugins.precompile <tests>          PRECOMPILE=on|off|auto (default auto)

The dry pass uses each test's own fixtures, so devices open and close as the tests ask. Its test results are never
reported. Whatever a body does differently without real device data only changes which kernels are built ahead: a
kernel that was not found is built by the test that needs it, as without this plugin.
"""

import gc
import os
import random
import signal
import time

import pytest
from _pytest.runner import runtestprotocol

_MODE = os.environ.get("PRECOMPILE", "auto")
# A dry body that runs longer than this is ended (a loop driven by device data that was never read, for example).
_BODY_SECONDS = float(os.environ.get("PRECOMPILE_BODY_SECONDS", "60"))
# PRECOMPILE_STRICT=1: no dry body on a device that kept chip access. Metal opens a dry-pass device normally when the
# open needs the chip (the watcher, a profiler, dprint), and a dry body on such a device is the weaker dry run on a
# real device. With this switch the first such open ends the dry pass; the tests after it are not run dry.
_STRICT = os.environ.get("PRECOMPILE_STRICT") == "1"
_STATE = {"dry": False, "bodies": 0, "ended_early": 0, "timed_out": 0, "body_seconds": 0.0, "left_changed": []}
_STATE.update(in_body=False, read_back=False, ended_by={})


# Calls that reach the device outside the command queue, or wait for an answer no blocked op will send: a dry body ends
# where it reaches one. The kernels of what came before are already queued.
_STOP_AT = {
    "ttnn": (
        "light_metal_begin_capture LightMetalReplay MeshSocket create_socket_pair H2DSocket D2HSocket H2DStreamService "
        "D2HStreamService D2DStreamService D2DStreamServiceSender D2DStreamServiceReceiver ReadDeviceProfiler"
    ),
    "ttnn.experimental": (
        "start_tensor_prefetcher queue_tensor_prefetcher_request queue_tensor_prefetcher_wait_for_signal "
        "wait_for_cq_on_tensor_prefetcher signal_tensor_prefetcher stop_tensor_prefetcher CommandListBuilder CommandList"
    ),
    "ttnn._experimental.reload": "read_core_l1 write_core_l1",
    "tt_py_test_utils_common.realtime_profiler_utils": "profile_realtime_program profile_realtime_program_merged",
}


class _BodyTimeout(BaseException):
    pass


class _BodyStop(BaseException):
    """Ends a dry body. Its argument names the rule that ended it."""


# Shared comparison helpers, by name prefix. A dry body reads no real data from the device, so a check on device data
# says nothing, and what follows the first check is mostly more reading and checking: the body ends there.
_STOP_AT_CHECKS = {
    "tt_py_test_utils_common.comparison_funcs": "comp_",
    "tt_py_test_utils_common.utils_for_testing": "assert_ comp_ check_",
}
# Random test data, and what a dry body gets instead: memory that is allocated but never written. The data is not sent
# to a device, and filling large tensors is a large part of a body's host work.
_UNFILLED = {"rand": "empty", "randn": "empty", "rand_like": "empty_like", "randn_like": "empty_like"}


# Experiment, PRECOMPILE_DRY_DATA=1 (off by default): a tensor a dry body reads back from the device is marked, and the
# body ends where the values are first compared or turned into a Python value. The list of shared checks above only
# knows helpers by name; a test that compares with torch.allclose and a loop of its own runs on to its time limit.
_DRY_DATA = os.environ.get("PRECOMPILE_DRY_DATA") == "1"
# torch functions and Tensor methods that compare values, or turn them into a truth value or a Python number.
_LOOKS = frozenset(
    "eq ne lt le gt ge equal allclose isclose greater greater_equal less less_equal not_equal all any nonzero "
    "count_nonzero isnan isinf isfinite argwhere __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __contains__ item tolist "
    "__bool__ __float__ __int__ __index__ __complex__".split()
)
# numpy data cannot carry the mark: a body that read device data as numpy, or as a Python list, ends at the next of
# these comparisons.
_NUMPY_CHECKS = {
    "numpy": "allclose array_equal array_equiv isclose",
    "numpy.testing": "assert_allclose assert_array_equal assert_array_almost_equal assert_almost_equal assert_equal "
    "assert_array_less assert_approx_equal",
}


def _stop_at(rule):
    def stop(*args, **kwargs):
        raise _BodyStop(rule)

    return stop


def _stop_after_read_back(real):
    def check(*args, **kwargs):
        if _STATE["read_back"]:
            raise _BodyStop("numpy comparison after a read-back")
        return real(*args, **kwargs)

    return check


def _mark_read_backs(ttnn):
    """Make the Tensor methods that hand device data to the host mark it while a dry body runs. Returns the function
    that undoes this and turns the marked tensors still alive back into plain ones; it returns how many there were.

    Marked data can be moved freely (reshape, slicing, arithmetic, dtype changes, back to a device with from_torch);
    the results stay marked. Printing it shows shape and dtype only. Outside a dry body it behaves as a plain tensor."""
    import torch

    class DryData(torch.Tensor):
        @classmethod
        def __torch_function__(cls, function, types, args=(), kwargs=None):
            if _STATE["in_body"]:
                name = getattr(function, "__name__", "")
                if name in _LOOKS:
                    raise _BodyStop("device data looked at")
                if name in ("numpy", "__array__"):
                    _STATE["read_back"] = True
            return super().__torch_function__(function, types, args, kwargs or {})

        def __repr__(self):
            return f"DryData(shape={tuple(self.shape)}, dtype={self.dtype})"

        __str__ = __repr__

        def __format__(self, spec):
            return repr(self)

    real = {}

    def replace(name, marks):
        method = real[name] = getattr(ttnn.Tensor, name)

        def read(self, *args, **kwargs):
            data = method(self, *args, **kwargs)
            if not _STATE["in_body"]:
                return data
            if marks:
                return data.as_subclass(DryData)
            _STATE["read_back"] = True
            return data

        setattr(ttnn.Tensor, name, read)

    for name in ("to_torch", "to_torch_with_padded_shape"):
        replace(name, marks=True)
    for name in ("to_numpy", "to_list", "item"):
        replace(name, marks=False)

    def undo():
        for name, method in real.items():
            setattr(ttnn.Tensor, name, method)
        alive = [data for data in gc.get_objects() if type(data) is DryData]
        for data in alive:
            data.__class__ = torch.Tensor
        return len(alive)

    return undo


def _unfilled(empty):
    def stand_in(*args, generator=None, **kwargs):
        return empty(*args, **kwargs)

    return stand_in


def _in_the_dry_pass_only(stand_in, real):
    """`stand_in` while the dry pass runs and `real` at any other time. A reference to a stand-in can outlive the dry
    pass where _restore does not find it (a closure, a default argument, a partial made by code that ran in the dry
    pass); it then does what the real function does."""

    def call(*args, **kwargs):
        return (stand_in if _STATE["dry"] else real)(*args, **kwargs)

    call.real = real
    return call


def _stand_ins():
    """{id(real function): stand-in} for the calls that end a dry body and for random test data."""
    import importlib

    import torch

    stand_ins = {}

    def stand_in_for(real, stand_in):
        stand_ins[id(real)] = _in_the_dry_pass_only(stand_in, real)

    for name, empty in _UNFILLED.items():
        stand_in_for(getattr(torch, name), _unfilled(getattr(torch, empty)))
    for module_name, names in _STOP_AT.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in names.split():
            if hasattr(module, name):
                stand_in_for(getattr(module, name), _stop_at("stop list"))
    for module_name, prefixes in _STOP_AT_CHECKS.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name, value in vars(module).items():
            is_own = callable(value) and getattr(value, "__module__", "") == module.__name__
            if is_own and name.startswith(tuple(prefixes.split())):
                stand_in_for(value, _stop_at("shared check"))
    for module_name, names in _NUMPY_CHECKS.items() if _DRY_DATA else ():
        module = importlib.import_module(module_name)
        for name in names.split():
            if hasattr(module, name):
                stand_in_for(getattr(module, name), _stop_after_read_back(getattr(module, name)))
    return stand_ins


def _rebind(stand_ins):
    """Put the stand-ins in place of the real functions in every loaded module, also where a test file imported one
    by name. Returns what was replaced, for _restore."""
    import sys

    replaced = []
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for name, value in list(namespace.items()):
            stand_in = stand_ins.get(id(value))
            if stand_in is not None:
                replaced.append((namespace, name, value))
                namespace[name] = stand_in
    return replaced


def _restore(replaced, stand_ins=()):
    """Put the real functions back where _rebind replaced them, and wherever else a stand-in got bound meanwhile: a
    module that was first imported during the dry pass took the names it imports from namespaces that held stand-ins
    then (`from torch import rand`, `from ...utils_for_testing import assert_with_pcc`), in its own namespace or in
    a class body. Returns how many such bindings were found."""
    import sys

    for namespace, name, value in replaced:
        namespace[name] = value
    real_of = {id(stand_in): stand_in.real for stand_in in (stand_ins.values() if stand_ins else ())}
    if not real_of:
        return 0
    found = 0
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for name, value in list(namespace.items()):
            if id(value) in real_of:
                namespace[name] = real_of[id(value)]
                found += 1
            # type(), not isinstance(): no attribute of a module's objects is touched (some warn or import on access).
            elif issubclass(type(value), type) and value.__dict__.get("__module__") == namespace.get("__name__"):
                for attribute, held in list(vars(value).items()):
                    if id(held) in real_of:
                        setattr(value, attribute, real_of[id(held)])
                        found += 1
    return found


def _asks_for_fabric(item):
    params = getattr(getattr(item, "callspec", None), "params", {}).get("device_params")
    config = params.get("fabric_config") if isinstance(params, dict) else None
    return config is not None and getattr(config, "name", "") != "DISABLED"


def _decide(session):
    """Whether this run gets a dry pass, and what was looked at. Decided before the dry pass, from this run alone."""
    items = session.items
    functions = {(item.path, getattr(item, "originalname", item.name)) for item in items}
    seen = (
        f"{len(items)} tests, {len(functions)} test functions, {sum(map(_asks_for_fabric, items))} asking for a "
        f"fabric config, {len(os.sched_getaffinity(0))} CPUs, {_kernels_in_cache()} kernels in the cache"
    )
    if _MODE in ("on", "off"):
        return _MODE == "on", f"PRECOMPILE={_MODE}; {seen}"
    maxfail = session.config.option.maxfail
    if maxfail:
        # The run asks to stop at a failure, and a dry pass runs every body before the first test can fail.
        return False, f"auto, off in a run that stops after {maxfail} failed (-x, --maxfail); {seen}"
    # No rule yet: nothing a run can see before its dry pass separated the jobs that gain from the ones that lose.
    return False, f"auto, no rule decides on yet; {seen}"


def _cache_root():
    return os.environ.get("TT_METAL_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "tt-metal-cache")


def _kernels_in_cache():
    """Number of built kernels in Metal's kernel cache: kernels/<name>/<hash> with a binary (<target>/<target>.elf).
    A kernel whose build is only queued may have its directory and generated files already; it does not count."""
    root = _cache_root()
    count = 0
    try:
        for build_key in os.scandir(root):
            kernels = os.path.join(build_key.path, "kernels")
            if os.path.isdir(kernels):
                for name in os.scandir(kernels):
                    if name.is_dir():
                        count += sum(1 for kernel in os.scandir(name.path) if _has_binary(kernel.path))
    except OSError:
        pass
    return count


def _has_binary(kernel_directory):
    try:
        for target in os.scandir(kernel_directory):
            if target.is_dir() and os.path.exists(os.path.join(target.path, target.name + ".elf")):
                return True
    except OSError:
        pass
    return False


_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP", "SIGALRM", "SIGUSR1", "SIGUSR2")


def _settings(ttnn):
    """Process-wide settings a test body can change, as {name: (value now, function that sets a value)}.

    A test that changes one usually puts it back at its end, and a dry body that ends early never gets there. Not
    here, because nothing reads them back: ttnn.set_printoptions, ttnn.device.EnableMemoryReports, ttnn.SetRootDir,
    loguru's sinks, and whatever native code read from an environment variable before the variable was put back.
    pytest itself puts the warning filters back after every test."""
    import logging
    import sys

    import numpy
    import torch

    graph, config, root_logger = ttnn.graph, ttnn.CONFIG, logging.getLogger()

    def switch(is_on, on, off):
        return is_on(), lambda value: (on if value else off)()

    def end_captures(active):
        while not active and graph.is_graph_capture_active():
            graph.end_graph_capture()

    def set_gc(value):
        (gc.enable if value[0] else gc.disable)()
        gc.set_threshold(*value[1])

    fabric = ttnn._ttnn.fabric

    def set_fabric(value):
        # A dry body that ended early can leave a fabric config set that its own last lines would have cleared, and a
        # fixture of the dry pass can leave settings that came with its config. The next set_fabric_config with
        # another config would be fatal, and the real pass would start from other settings than a plain run.
        arguments = {name: value[name] for name in ("reliability_mode", "fabric_tensix_config", "fabric_udm_mode")}
        arguments["fabric_manager_mode"] = value["fabric_manager_mode"]
        if value["max_packet_payload_size_bytes"] is not None:
            arguments["router_config"] = fabric.FabricRouterConfig()
            arguments["router_config"].max_packet_payload_size_bytes = value["max_packet_payload_size_bytes"]
        fabric.set_fabric_config(value["fabric_config"], **arguments)
        now = fabric.GetFabricSettings()
        if now != value:
            raise RuntimeError(f"set_fabric_config left {now!r}")

    settings = {
        "fabric settings": (fabric.GetFabricSettings(), set_fabric),
        "ttnn.graph python stack traces": switch(
            graph.is_python_stack_trace_enabled, graph.enable_python_stack_traces, graph.disable_python_stack_traces
        ),
        "ttnn.graph python io recording": switch(
            graph.is_python_io_recording_enabled, graph.enable_python_io_recording, graph.disable_python_io_recording
        ),
        "ttnn.graph detailed buffer tracing": switch(
            graph.is_detailed_buffer_tracing_enabled,
            graph.enable_detailed_buffer_tracing,
            graph.disable_detailed_buffer_tracing,
        ),
        "ttnn.graph capture active": (graph.is_graph_capture_active(), end_captures),
        "ttnn.tracer": switch(ttnn.tracer.is_tracing_enabled, ttnn.tracer.enable_tracing, ttnn.tracer.disable_tracing),
        "torch default dtype": (torch.get_default_dtype(), torch.set_default_dtype),
        "torch threads": (torch.get_num_threads(), torch.set_num_threads),
        "torch grad": (torch.is_grad_enabled(), torch.set_grad_enabled),
        "numpy errors": (numpy.geterr(), lambda value: numpy.seterr(**value)),
        "gc": ((gc.isenabled(), gc.get_threshold()), set_gc),
        "root log level": (root_logger.level, root_logger.setLevel),
        "working directory": (os.getcwd(), os.chdir),
        "sys.path": (list(sys.path), lambda value: sys.path.__setitem__(slice(None), value)),
    }
    for name in config.keys():
        settings["ttnn.CONFIG." + name] = (getattr(config, name), lambda value, name=name: setattr(config, name, value))
    for name in _SIGNALS:
        number = getattr(signal, name)
        settings["signal " + name] = (
            signal.getsignal(number),
            lambda value, number=number: signal.signal(number, value),
        )
    for name, value in os.environ.items():
        if name != "PYTEST_CURRENT_TEST":  # pytest's own, different in every test
            settings["env " + name] = (value, None)
    return settings


def _put_back(ttnn, saved, left_by):
    """Set every setting that differs from `saved` to its saved value, and note it for the end of the dry pass."""
    now = _settings(ttnn)
    for name in now.keys() | saved.keys():
        value, was = now.get(name, (None,))[0], saved.get(name, (None,))[0]
        if value == was:
            continue
        try:
            if not name.startswith("env "):
                saved[name][1](was)
            elif was is None:
                del os.environ[name[4:]]
            else:
                os.environ[name[4:]] = was
            outcome = "put back"
        except Exception as error:
            outcome = f"could not be put back ({type(error).__name__}: {error})"
        _STATE["left_changed"].append(f"{name}: {was!r} was {value!r}, {outcome}; left by {left_by}")


def _release_memory():
    """Give the memory the dry pass no longer uses back to the system: glibc keeps freed heap pages for the process,
    and the compilers that run next need them. Returns the resident size in MB before and after."""

    def resident():
        with open("/proc/self/statm") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") >> 20

    before = resident()
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):  # a C library without malloc_trim
        pass
    return before, resident()


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    if not _STATE["dry"]:
        return (yield)
    import ttnn

    def on_alarm(signum, frame):
        raise _BodyTimeout()

    _STATE["bodies"] += 1
    settings = _settings(ttnn)
    previous = signal.signal(signal.SIGALRM, on_alarm)
    ttnn._ttnn.device.BeginDryRun()
    body_start = time.monotonic()
    _STATE["in_body"], ended_by = True, "ran to its end"
    # The time limit is a one-shot timer whose signal raises wherever Python happens to be, the handlers and finally
    # blocks below included. Whatever it interrupts, the dry run started above is ended: the timer is disarmed in the
    # innermost finally, and if it fires even there, the next finally runs with no timer left to fire.
    try:
        try:
            try:
                signal.setitimer(signal.ITIMER_REAL, _BODY_SECONDS)
                yield
            except KeyboardInterrupt:
                raise
            except _BodyTimeout:
                _STATE["timed_out"] += 1
                ended_by = "time limit"
            except BaseException as error:
                # A failed check, a skip, or an error from reading data the device never produced: the body ends here.
                _STATE["ended_early"] += 1
                skipped = "Skip" in type(error).__name__
                ended_by = error.args[0] if isinstance(error, _BodyStop) else "skip" if skipped else "error"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, previous)
            ttnn._ttnn.device.EndDryRun()
            _STATE["in_body"] = _STATE["read_back"] = False
    except _BodyTimeout:
        # The limit fired while the end of the body was being handled.
        _STATE["timed_out"] += 1
        ended_by = "time limit"
    _STATE["ended_by"][ended_by] = _STATE["ended_by"].get(ended_by, 0) + 1
    _STATE["body_seconds"] += time.monotonic() - body_start
    _put_back(ttnn, settings, pyfuncitem.nodeid)
    # What the body left behind must be gone before its fixtures close the device. Its objects are young; a full
    # collection costs about 70 ms per test with torch and ttnn loaded.
    gc.collect(1)
    return True


def _say(text, **print_arguments):
    """Print a line of the plugin, and keep it: under pytest-xdist a worker's output is not shown, so the lines go to
    the controller when the worker ends (pytest_sessionfinish, pytest_testnodedown)."""
    print(text, **print_arguments)
    _STATE.setdefault("lines", []).extend(line for line in text.splitlines() if line.strip())


# A pytest-xdist worker that waits for the worker running the dry pass gives up when that worker has shown no sign of
# life for this long, and runs its tests as without the plugin.
_XDIST_STALE_SECONDS = float(os.environ.get("PRECOMPILE_XDIST_STALE_SECONDS", "300"))


def _claim_dry_pass(config):
    """One dry pass and one build stage per run.

    Under pytest-xdist every worker collects every test, and the workers share the kernel cache. The first worker to
    take a lock file in the run's temporary directory runs the dry pass and the build stage for all tests. The others
    wait at the lock, find it marked done and go straight to the real pass: their tests find the kernels on disk, as
    a second run with a full cache does.

    Returns a function to call with whether the dry pass and the builds were completed, or None when this worker has
    nothing to do: another worker did it, or that worker did not finish (it died, which frees the lock unmarked, or
    showed no sign of life for _XDIST_STALE_SECONDS). A PRECOMPILE line says which.
    Without pytest-xdist there is nothing to claim.
    """
    worker = getattr(config, "workerinput", None)
    if worker is None:
        return lambda done: None
    import fcntl
    import threading

    # The directory all workers of one run share: each worker's base temporary directory is a child of it.
    try:
        shared = str(config._tmp_path_factory.getbasetemp().parent)
    except Exception:
        import tempfile

        shared = tempfile.gettempdir()
    path = os.path.join(shared, f"precompile-{worker.get('testrunuid', 'run')}.lock")
    lock = open(path, "a+")
    waited = time.monotonic()
    # A sign of life is a change of the file's modification time between two looks of this worker; the time itself
    # is not compared with this machine's clock.
    seen, seen_at = os.path.getmtime(path), time.monotonic()
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if os.path.getmtime(path) != seen:
                seen, seen_at = os.path.getmtime(path), time.monotonic()
            if time.monotonic() - seen_at > _XDIST_STALE_SECONDS:
                lock.close()
                _say(
                    f"\nPRECOMPILE: off for this worker. The pytest-xdist worker that runs the dry pass has shown no "
                    f"sign of life for {_XDIST_STALE_SECONDS:.0f} s; this worker's tests run as without the plugin.",
                    flush=True,
                )
                return None
            time.sleep(0.2)
    waited = time.monotonic() - waited
    lock.seek(0)
    state = lock.read()
    if state:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        if "done" in state:
            _say(
                f"\nPRECOMPILE: on. Another pytest-xdist worker ran the dry pass and the builds for the run "
                f"({state.splitlines()[0]}); this worker waited {waited:.1f} s for them.",
                flush=True,
            )
        else:
            _say(
                f"\nPRECOMPILE: off for this worker. The pytest-xdist worker that started the dry pass did not finish "
                f"it ({state.splitlines()[0]}); this worker's tests run as without the plugin.",
                flush=True,
            )
        return None
    lock.write(f"started by {worker.get('workerid', '?')}, pid {os.getpid()}\n")
    lock.flush()
    stop = threading.Event()

    def show_life():
        while not stop.wait(5):
            os.utime(path)

    threading.Thread(target=show_life, daemon=True).start()

    def release(done):
        stop.set()
        if done:
            lock.write("done\n")
            lock.flush()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

    return release


def _back_to_chip_access(ttnn):
    """Ask for normal devices again, at the end of the dry pass. Metal then tears the dry pass's device context down,
    and chip reads and writes work again from here.

    Metal refuses while a device opened without chip access is still open. The dry pass closes its devices with its
    fixtures, so such a device is one that a test keeps alive: in a module global, a cache, the frame of a body that
    failed. A full garbage collection closes what nothing reaches any more, and devices that are still reachable are
    closed here. If Metal still refuses, the session ends with that message: its tests would be handed devices that
    reach no chip."""
    try:
        return ttnn._ttnn.device.RequestChipAccess(live=True)
    except RuntimeError:
        pass
    gc.collect()
    left_open = [candidate for candidate in gc.get_objects() if type(candidate) is ttnn.MeshDevice]
    for device in left_open:
        try:
            ttnn.close_mesh_device(device)
        except Exception:
            pass
    try:
        ttnn._ttnn.device.RequestChipAccess(live=True)
    except RuntimeError as error:
        pytest.exit(
            "PRECOMPILE: a device opened in the dry pass is still open and could not be closed. The real pass cannot "
            "start: Metal would give its tests devices that reach no chip. Close the device in the test or fixture "
            f"that keeps it, or run with --no-precompile. Metal: {str(error).splitlines()[0]}",
            returncode=pytest.ExitCode.INTERNAL_ERROR,
        )
    _say(
        f"\nPRECOMPILE: a device of the dry pass was still open after its last test and was closed here "
        f"({len(left_open)} still reachable, the rest by a garbage collection).",
        flush=True,
    )


def _end_dry_runs_left_on(ttnn):
    """A dry run that is still on after the dry pass would make the whole real pass send nothing. Every dry body ends
    the one it started, so this finds none; if it finds one it ends it, and the session ends with that message: the
    plugin lost track of its own state."""
    left_on = 0
    while ttnn._ttnn.device.DryRunActive() and left_on < 1000:
        ttnn._ttnn.device.EndDryRun()
        left_on += 1
    if left_on:
        pytest.exit(
            f"PRECOMPILE: a dry run was still on after the dry pass ({left_on} deep) and was ended here. The real "
            "pass is not started: this is an error of the precompile plugin. Run with --no-precompile.",
            returncode=pytest.ExitCode.INTERNAL_ERROR,
        )


def _before_real_pass(ttnn):
    """Called once between the passes: the dry pass has closed its devices, Metal has torn their context down (chip
    reads and writes work again), and with the build barrier every queued build has been joined. Next, pytest sets
    up the first real test. The place for what has to be done to the board before real opens, and nowhere else.
    Empty."""


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    if session.config.pluginmanager.hasplugin("dsession"):
        # The controller of a pytest-xdist run collects and runs nothing itself. One of its workers runs the dry pass
        # (_claim_dry_pass), and every worker's lines are printed when it ends.
        return None
    start = time.monotonic()
    on, why = _decide(session)
    if not on or session.testsfailed or session.config.option.collectonly:
        _say(f"\nPRECOMPILE: off ({why}). Deciding took {time.monotonic() - start:.2f} s.", flush=True)
        return None
    release = _claim_dry_pass(session.config)
    if release is None:
        return None  # under pytest-xdist: another worker ran the dry pass for the run, or did not finish it
    done = False
    try:
        _dry_pass_and_build_stage(session, why)
        done = True
    finally:
        release(done)
    return None  # pytest's own loop now runs the real pass


def _dry_pass_and_build_stage(session, why):
    import numpy
    import torch
    import ttnn

    items = session.items
    present = _STATE["present"] = _kernels_in_cache()
    # The dry pass draws from the random generators and may record properties on the items both passes share; the
    # real pass must start from what plain pytest would see. pytest also keeps what a test printed on its item
    # (_report_sections) and puts all of it into every later report of that item: without the reset below a real
    # report would carry the dry body's output, and that text would stay in memory for the whole session.
    rng = (random.getstate(), numpy.random.get_state(), torch.get_rng_state())
    properties = [list(item.user_properties) for item in items]
    sections = [list(getattr(item, "_report_sections", ())) for item in items]
    settings = _settings(ttnn)
    stand_ins = _stand_ins()
    replaced = _rebind(stand_ins)
    unmark_read_backs = _mark_read_backs(ttnn) if _DRY_DATA else None
    start = time.monotonic()
    _STATE["dry"] = True
    # The build stage is a barrier: no kernel is built during the dry pass, everything it found is built when it ends,
    # and pytest sets up the first real test only after the last build was joined. So no fixture opens a device while
    # compilers run. Metal's queue has no other mode: a queued build starts only when FinishQueuedBuilds is called.
    try:
        # The devices of the dry pass are opened without chip access: host state only, nothing reset or launched.
        ttnn._ttnn.device.RequestChipAccess(live=False)
        for i, item in enumerate(items):
            # log=False: no report of a dry body reaches the terminal, JUnit or -x. nextitem=None on the last item
            # tears every fixture down, so the real pass sets everything up again.
            runtestprotocol(item, nextitem=items[i + 1] if i + 1 < len(items) else None, log=False)
            if _STRICT and ttnn._ttnn.device.ChipAccessFallbacks():
                # What this test left set up for the next one is torn down, as after the last test.
                try:
                    session._setupstate.teardown_exact(None)
                except Exception:
                    pass
                _STATE["not_run_dry"] = len(items) - i - 1
                break
    finally:
        _STATE["dry"] = False
        dry_seconds = time.monotonic() - start
        if _restore(replaced, stand_ins):
            _say(
                "\nPRECOMPILE: modules imported during the dry pass held stand-ins; the real functions are back",
                flush=True,
            )
        if unmark_read_backs and unmark_read_backs():
            _say("\nPRECOMPILE: marked data outlived the dry pass and was turned back into plain tensors", flush=True)
        # Last, because they can end the session: see there.
        _end_dry_runs_left_on(ttnn)
        _back_to_chip_access(ttnn)
    random.setstate(rng[0])
    numpy.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    for item, saved, printed in zip(items, properties, sections):
        item.user_properties[:] = saved
        if hasattr(item, "_report_sections"):
            item._report_sections[:] = printed
    # Nothing process-wide stays from the dry pass: settings are put back after every dry body and here.
    _put_back(ttnn, settings, "the dry pass as a whole")
    left = _STATE["left_changed"]
    if left:
        show = left if os.environ.get("PRECOMPILE_SHOW_SETTINGS") else left[:3]
        _say(f"\nPRECOMPILE: {len(left)} settings were left changed in the dry pass and put back", flush=True)
        _say("".join(f"PRECOMPILE SETTING {line}\n" for line in show), end="", flush=True)
        if len(show) < len(left):
            _say("PRECOMPILE SETTING ... all of them with PRECOMPILE_SHOW_SETTINGS=1", flush=True)
    _say("\nPRECOMPILE: memory after the dry pass %d MB, %d MB after giving back what it freed" % _release_memory())
    # Opens that needed the chip (watcher, profiler, dprint) were normal opens also in the dry pass.
    fallbacks = ttnn._ttnn.device.ChipAccessFallbacks()
    # Kernels the dry pass built itself, not through the queue: by opens that kept chip access (dispatch and router
    # kernels) and by bodies that compile in line. They are in the cache before the real pass starts, so they are not
    # late. Exact, because no queued build has started yet.
    _STATE["in_dry_pass"] = max(0, _kernels_in_cache() - present - ttnn._ttnn.device.QueuedBuildsBuilt())
    before = ttnn._ttnn.device.QueuedBuildsReport()
    ttnn._ttnn.device.FinishQueuedBuilds(drop_queued=False)
    stage = ttnn._ttnn.device.QueuedBuildsReport()
    failures = stage["failures"][len(before["failures"]) :]
    _say(
        f"\nPRECOMPILE: builds after the dry pass took {time.monotonic() - start - dry_seconds:.1f} s: "
        f"{stage['built'] - before['built']} kernels built, {stage['present'] - before['present']} found built, "
        f"{stage['failed'] - before['failed']} failed, "
        f"{stage['dropped'] - before['dropped']} dropped"
        f"{'; a failed kernel is built again by the test that needs it, which reports the error' if failures else ''}",
        flush=True,
    )
    for failure in failures[:20]:
        _say(f"PRECOMPILE BUILD FAILED {failure}", flush=True)
    if len(failures) > 20:
        _say(f"PRECOMPILE BUILD FAILED ... and {len(failures) - 20} more", flush=True)
    _before_real_pass(ttnn)
    _say(
        f"\nPRECOMPILE: on ({why}). Dry pass over {len(items) - _STATE.get('not_run_dry', 0)} tests took "
        f"{dry_seconds:.1f} s "
        f"({_STATE['bodies']} bodies, {_STATE['ended_early']} ended early, {_STATE['timed_out']} timed out; "
        f"{_STATE['body_seconds']:.1f} s in bodies; ended by: "
        f"{', '.join(f'{rule} {count}' for rule, count in sorted(_STATE['ended_by'].items()))}). "
        f"Kernels: {present} already present, "
        f"{_kernels_in_cache() - present} built so far; "
        f"every queued build has ended ({stage['failed'] - before['failed']} failed). "
        f"Chip accesses attempted in the dry pass: {ttnn._ttnn.device.BlockedChipAccesses()}. "
        f"Dry-pass opens that kept chip access (reset, firmware, launch): {sum(fallbacks.values())}"
        f"{' (' + ', '.join(f'{reason} {count}' for reason, count in sorted(fallbacks.items())) + ')' if fallbacks else ''}."
        + (
            f" PRECOMPILE_STRICT=1: the dry pass ended at the first such open; {_STATE['not_run_dry']} tests were not "
            "run dry."
            if "not_run_dry" in _STATE
            else ""
        ),
        flush=True,
    )


def pytest_sessionfinish(session):
    if "present" in _STATE:
        import ttnn

        # Nothing needs a kernel any more: builds still in the queue are dropped.
        ahead = ttnn._ttnn.device.FinishQueuedBuilds()
        in_dry_pass = _STATE.get("in_dry_pass", 0)
        # Not below zero: the queue also counts a kernel it builds again after a test cleared the kernel cache.
        late = max(0, _kernels_in_cache() - _STATE["present"] - ahead - in_dry_pass)
        if hasattr(session.config, "workeroutput"):
            # The other workers of the run build late kernels into the same cache until they end: the controller
            # counts once all have (pytest_sessionfinish there).
            session.config.workeroutput["precompile_counts"] = (_STATE["present"], ahead, in_dry_pass)
        else:
            _say(_last_line(ahead, in_dry_pass, late), flush=True)
            report = ttnn._ttnn.device.QueuedBuildsReport()
            if report["failed"]:
                names = ", ".join(failure.split(": ", 1)[0] for failure in report["failures"][:10])
                _say(f"PRECOMPILE: {report['failed']} queued builds failed: {names}", flush=True)
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["precompile"] = _STATE.get("lines", [])
    elif "run_counts" in _STATE:
        # pytest-xdist controller, after its last worker ended.
        present, ahead, in_dry_pass = _STATE["run_counts"]
        print(_last_line(ahead, in_dry_pass, max(0, _kernels_in_cache() - present - ahead - in_dry_pass)), flush=True)


def _last_line(ahead, in_dry_pass, late):
    return (
        f"\nPRECOMPILE: {ahead} kernels built ahead by the queue, {in_dry_pass} built in the dry pass outside the "
        f"queue, {late} built late in the real pass by the test that needed them."
    )


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """pytest-xdist controller: a worker has ended; print what its plugin said."""
    output = getattr(node, "workeroutput", {})
    lines = output.get("precompile", ())
    reporter = node.config.pluginmanager.get_plugin("terminalreporter")
    if lines and reporter is not None:
        # The reporter may be in the middle of a line (the last test result): the worker's lines start on their own.
        reporter.ensure_newline()
    for line in lines:
        print(f"[{node.gateway.id}] {line}", flush=True)
    if "precompile_counts" in output:
        _STATE["run_counts"] = tuple(output["precompile_counts"])
