# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
LLK 2.0 deferred waits (``llk2/inc/common/compute_api/deferred.h``:
``wait_front_deferred``), hardware-free: ``llk2/tests/host/deferred_wait_test.cpp``.

- Host build and run (C++20, deferred.h alone): a handle waits for its pages once,
  at an op's arrive or at its release, and release pops them; nothing waits at
  ``wait_front_deferred``.
- Device compiler, the kernels' include roots, ``-DDEVICE_OPS``: add, sub, mul,
  matmul, reduce and copy take a handle as any L1 input, with the result type they
  give for Tensors.
- Each ``-DEXPECT_FAIL=<n>`` case is refused with the message that says why: the
  handle's data from the RISC side (address, read_value), its views, the forms not
  ported, an op that takes no handle, and copying or assigning a handle (it is move-only;
  a moved-from handle used by an op or released is an LLK_ASSERT, checked in the host run).
- The order in the code: the unpack thread's build of add, matmul and reduce with
  handles issues the unpack configure, then the waits, then the first UNPACR; with
  ``wait_front`` the waits come first. An op on a moved-from or released handle,
  asserts compiled out, traps (ebreak) before any UNPACR; a second release traps
  before a second pop.

No card, no simulator.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_TT_LLK = Path(__file__).resolve().parents[3]
_LLK2 = _TT_LLK / "llk2"
_TESTS = _TT_LLK / "tests"
_SOURCE = _LLK2 / "tests/host/deferred_wait_test.cpp"
_BH = _TT_LLK / "tt_llk_blackhole"
_METAL = _TT_LLK.parent
_HOST_COMPILER = shutil.which("g++")
_DEVICE_COMPILER = _TESTS / "sfpi/compiler/bin/riscv-tt-elf-g++"
_OBJDUMP = _TESTS / "sfpi/compiler/bin/riscv-tt-elf-objdump"

_HOST_INCLUDES = [
    f"-I{_LLK2 / 'tests/host/stubs'}",  # llk_assert.h
    f"-I{_LLK2 / 'inc/common'}",
    f"-I{_METAL / 'hw/inc/internal/tt-1xx/blackhole'}",  # tensix_types.h: DataFormat
]
_HOST_FLAGS = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTENSIX_FIRMWARE"]
# The roots and flags the tt-llk harness compiles LLK 2.0 kernels with (as test_llk2_dest_views_ops.py).
_DEVICE_INCLUDES = [
    f"-I{p}"
    for p in (
        _LLK2 / "inc/common",
        _LLK2 / "inc/blackhole",
        _TESTS / "sfpi/include",
        _BH / "llk_lib",
        _BH / "llk_lib/hal",
        _BH / "common/inc",
        _BH / "common/inc/sfpu",
        _TT_LLK / "common",
        _TT_LLK / "tools/include",
        _METAL / "hw/inc",
        _TESTS / "firmware/riscv/common",
        _TESTS / "helpers/include",
        _METAL / "hostdevcommon/api",
        _METAL / "hw/inc/internal/tt-1xx/blackhole",
        _METAL / "hw/ckernels/blackhole/metal/llk_api",
    )
]
_DEVICE_FLAGS = [
    "-std=c++17",
    "-mcpu=tt-bh-tensix",
    "-ftt-nttp",
    "-ftt-constinit",
    "-ftt-consteval",
    "-ftt-no-dyninit",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Werror",
    "-Wunused-parameter",
    "-DTENSIX_FIRMWARE",
    "-DARCH_BLACKHOLE",
    "-DLLK2_MATH_FIDELITY=0",
    "-DDEVICE_OPS",
]

_VIEW = "not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole"
# EXPECT_FAIL case -> a piece of the diagnostic that shows it failed for the right reason.
_MUST_NOT_COMPILE = {
    1: "has no member named",  # address
    2: "read_value: a deferred handle (wait_front_deferred) gives no access to its data",
    3: f"row: {_VIEW}",
    4: f"rows: {_VIEW}",
    5: f"cols: {_VIEW}",
    6: f"tile: {_VIEW}",
    7: f"tiles: {_VIEW}",
    8: f"narrow: {_VIEW}",
    9: f"narrow: {_VIEW}",
    10: f"select: {_VIEW}",
    11: f"cols_up_to: {_VIEW}",
    12: f"rows_up_to: {_VIEW}",
    13: f"narrow_up_to: {_VIEW}",
    14: f"tiles: {_VIEW}",
    15: f"row_major_cols: {_VIEW}",
    16: "wait_front_deferred(buffer, when): not ported (a conditional deferred wait)",
    17: "wait_front_deferred: not ported for a buffer the build does not have",
    18: "wait_front_deferred<S>(buffer): S marks a run-time size",
    19: "wait_front_deferred(buffer, count): the spec marks no run-time size",
    20: "conversion from",
    21: "no matching function for call to 'pack(",
    22: "no matching function for call to 'add(",
    23: "use of deleted function",  # copy construction
    24: "use of deleted function",  # copy assignment
    25: "use of deleted function",  # move assignment
    26: "use of deleted function",  # passed by value
    # the library's path to a handle's tensor needs a DeferredKey (only the ops' deferred entries make one)
    27: "DeferredAccess::tensor(const llk::DeferredFront",  # no overload without the key
    28: "operand_tensor(const llk::DeferredFront",  # no overload without the key
    29: "is private within this context",  # DeferredKey {}
    30: "is private within this context",  # operand_tensor({}, h)
    # a forged key (reinterpret_cast of another object): the key is taken by value and is neither copied nor moved
    # (the deleted constructor the diagnostic names; the quotes around it depend on the locale)
    31: "llk::detail::DeferredKey::DeferredKey(const llk::detail::DeferredKey&)",
    32: "llk::detail::DeferredKey::DeferredKey(const llk::detail::DeferredKey&)",
    33: "llk::detail::DeferredKey::DeferredKey(llk::detail::DeferredKey&&)",
    34: "is not trivially copyable",  # __builtin_bit_cast into a key
}
_DEVICE_ONLY = {21, 22}


def _host_has_cpp20():
    if _HOST_COMPILER is None:
        return False
    probe = subprocess.run(
        [_HOST_COMPILER, "-std=c++20", "-fsyntax-only", "-x", "c++", "-"],
        input="struct S { int v; }; template <S s> struct T {}; T<S {1}> t;",
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


needs_host_compiler = pytest.mark.skipif(
    not _host_has_cpp20(), reason="no host g++ with C++20 class-type template arguments"
)
needs_device_compiler = pytest.mark.skipif(
    not _DEVICE_COMPILER.exists(), reason="no sfpi compiler"
)


def _host(*extra):
    return [str(_HOST_COMPILER), *_HOST_FLAGS, *_HOST_INCLUDES, *extra, str(_SOURCE)]


def _device(*extra):
    return [str(_DEVICE_COMPILER), *_DEVICE_FLAGS, *_DEVICE_INCLUDES, *extra, str(_SOURCE)]


@needs_host_compiler
@pytest.mark.parametrize("opt", ["-O0", "-O2"])
def test_deferred_wait_on_host(tmp_path, opt):
    built = subprocess.run(
        _host(opt, "-o", "deferred_wait_test"), cwd=tmp_path, capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr
    assert subprocess.run(["./deferred_wait_test"], cwd=tmp_path).returncode == 0


@needs_device_compiler
@pytest.mark.parametrize("dest_fp32", [0, 1])
def test_deferred_wait_ops_on_device_compiler(dest_fp32):
    built = subprocess.run(
        _device(f"-DLLK2_DEST_FP32={dest_fp32}", "-fsyntax-only"), capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr


def _assert_refused(built, case):
    assert built.returncode != 0, f"EXPECT_FAIL={case} compiled"
    assert _MUST_NOT_COMPILE[case] in built.stderr, built.stderr


@needs_host_compiler
@pytest.mark.parametrize("case", sorted(set(_MUST_NOT_COMPILE) - _DEVICE_ONLY))
def test_deferred_wait_refuse_on_host(case):
    built = subprocess.run(
        _host("-fsyntax-only", f"-DEXPECT_FAIL={case}"), capture_output=True, text=True
    )
    _assert_refused(built, case)


@needs_device_compiler
@pytest.mark.parametrize("case", sorted(_MUST_NOT_COMPILE))
def test_deferred_wait_refuse_on_device_compiler(case):
    built = subprocess.run(
        _device("-DLLK2_DEST_FP32=0", "-fsyntax-only", f"-DEXPECT_FAIL={case}"),
        capture_output=True,
        text=True,
    )
    _assert_refused(built, case)


def _events(listing, function):
    """In `function` of an objdump -dr listing, in address order: 'cfg' for the configure-once check (the load of
    unpack_programmed_for), 'wait' for a call of buffer_wait, 'pop' for a call of buffer_pop, 'unpack' for an UNPACR,
    'trap' for an ebreak."""
    events, inside = [], False
    for line in listing.splitlines():
        if line.endswith(">:"):
            label = line.split("<", 1)[1]
            if not label.startswith(".L"):  # a local label stays in its function
                inside = label.startswith(function + ">")
            continue
        if not inside:
            continue
        if re.search(r"\bebreak\b", line):
            events.append("trap")
        elif re.search(r"R_RISCV_\w+\s+.*unpack_programmed_for", line):
            events.append("cfg")
        elif re.search(r"R_RISCV_CALL\w*\s+buffer_wait", line):
            events.append("wait")
        elif re.search(r"R_RISCV_CALL\w*\s+buffer_pop", line):
            events.append("pop")
        elif "ttunpacr" in line:
            events.append("unpack")
    return events


def _order_listing(tmp_path, opt):
    obj = tmp_path / "order.o"
    built = subprocess.run(
        _device("-DLLK2_DEST_FP32=0", "-DEMIT_ORDER", "-DLLK_TRISC_UNPACK", opt, "-c", "-o", str(obj)),
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run([str(_OBJDUMP), "-dr", str(obj)], capture_output=True, text=True, check=True).stdout


@needs_device_compiler
@pytest.mark.parametrize("opt", ["-O2", "-O3"])
@pytest.mark.parametrize("op", ["add", "matmul", "reduce"])
def test_deferred_wait_configures_before_it_waits(tmp_path, opt, op):
    """op on two handles (add, matmul: in0 and in1; reduce: in and scaler): configure, then both waits, then the
    first UNPACR. With wait_front: both waits first."""
    listing = _order_listing(tmp_path, opt)
    deferred = _events(listing, f"{op}_deferred")
    plain = _events(listing, f"{op}_wait_front")
    for events in (deferred, plain):
        assert events.count("wait") == 2 and "cfg" in events and "unpack" in events, f"{events}\n{listing}"
        assert "trap" not in events, f"a trap where no handle was moved from: {events}"
    first_unpack = deferred.index("unpack")
    assert deferred.index("cfg") < deferred.index("wait"), f"{op} on handles: a wait before the configure: {deferred}"
    assert max(i for i, e in enumerate(deferred) if e == "wait") < first_unpack, f"{op}: an UNPACR before a wait: {deferred}"
    assert max(i for i, e in enumerate(plain) if e == "wait") < plain.index("cfg"), f"{op} wait_front: {plain}"


@needs_device_compiler
@pytest.mark.parametrize("opt", ["-O2", "-O3"])
def test_deferred_wait_empty_handle_traps_without_asserts(tmp_path, opt):
    """add on a moved-from handle, built without ENABLE_LLK_ASSERT: an ebreak, and no UNPACR before it."""
    events = _events(_order_listing(tmp_path, opt), "add_after_move")
    assert "trap" in events, f"no trap for an empty handle: {events}"
    assert "unpack" not in events[: events.index("trap")], f"an UNPACR before the trap: {events}"


@needs_device_compiler
@pytest.mark.parametrize("opt", ["-O2", "-O3"])
def test_deferred_wait_released_handle_traps_without_asserts(tmp_path, opt):
    """add on a released handle (use after pop), built without ENABLE_LLK_ASSERT: an ebreak, and no UNPACR before it."""
    events = _events(_order_listing(tmp_path, opt), "add_after_release")
    assert "trap" in events, f"no trap for a released handle: {events}"
    assert "unpack" not in events[: events.index("trap")], f"an UNPACR before the trap: {events}"


@needs_device_compiler
@pytest.mark.parametrize("opt", ["-O2", "-O3"])
def test_deferred_wait_double_release_traps_without_asserts(tmp_path, opt):
    """A handle released twice, built without ENABLE_LLK_ASSERT: one pop, then an ebreak, and no second pop."""
    events = _events(_order_listing(tmp_path, opt), "double_release")
    assert events.count("pop") >= 1 and "trap" in events, f"{events}"
    assert events.index("pop") < events.index("trap"), f"the trap before the first release's pop: {events}"
    assert "pop" not in events[events.index("trap") :], f"a pop after the trap: {events}"
    assert events.count("pop") == 1, f"a second pop for a released handle: {events}"
