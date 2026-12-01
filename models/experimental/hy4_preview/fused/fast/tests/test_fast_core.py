#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""core.py's host parts without a device: a candidate's bundle hash and its modules, the comparison in every bit.

    python test_fast_core.py      (torch only: ttnn is replaced by an empty module; also collectable by pytest)
"""

import importlib.util
import os
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _core():
    if "hy4_fast_core_under_test" in sys.modules:
        return sys.modules["hy4_fast_core_under_test"]
    os.environ["HY4_FAST_SNAP"] = tempfile.mkdtemp(prefix="hy4fast_snap_")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = types.ModuleType("ttnn")
    try:
        spec = importlib.util.spec_from_file_location("hy4_fast_core_under_test", os.path.join(HERE, "..", "core.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            del sys.modules["ttnn"]
        else:
            sys.modules["ttnn"] = saved
    return mod


def _tree(root, text, kernel):
    os.makedirs(os.path.join(root, "pkg", "kernels"), exist_ok=True)
    with open(os.path.join(root, "pkg", "prog.py"), "w") as f:
        f.write(text)
    with open(os.path.join(root, "pkg", "kernels", "k.cpp"), "w") as f:
        f.write(kernel)


def test_candidate_hash_and_modules():
    core = _core()
    patterns = ("pkg/prog.py", "pkg/kernels/*.cpp", "pkg/kernels/*.h")
    text = "from pathlib import Path\nKERNEL_DIR = Path(__file__).parent / 'kernels'\nVALUE = 1\n"
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        _tree(a, text, "int x;")
        _tree(b, text, "int x;")
        ca, cb = core.Candidate(a, patterns), core.Candidate(b, patterns)
        # the same content under another root: the same hash, the same snapshot, the same module object
        assert ca.sha == cb.sha and ca.snap == cb.snap and len(ca.files) == 2
        ma = ca.module("pkg/prog.py")
        assert cb.module("pkg/prog.py") is ma and str(ma.KERNEL_DIR) == os.path.join(ca.snap, "pkg", "kernels")
        assert open(ca.path("pkg/kernels/k.cpp")).read() == "int x;"
        _tree(a, text.replace("VALUE = 1", "VALUE = 2"), "int x;")  # (the root edited IN PLACE)
        c2 = core.Candidate(a, patterns)
        assert c2.sha != ca.sha and c2.snap != ca.snap and c2.module("pkg/prog.py").VALUE == 2 and ma.VALUE == 1
        _tree(a, text, "int y;")  # (only a kernel changed)
        c3 = core.Candidate(a, patterns)
        assert c3.snap not in (ca.snap, c2.snap) and open(c3.path("pkg/kernels/k.cpp")).read() == "int y;"
        assert open(ca.path("pkg/kernels/k.cpp")).read() == "int x;"  # (the earlier snapshot is what it was)
        open(os.path.join(a, "pkg", "kernels", "extra.h"), "w").write("// a new header\n")
        assert len(core.Candidate(a, patterns).files) == 3
        try:
            core.Candidate(a, ("nothing/*.cpp",))
            raise SystemExit("an empty bundle was accepted")
        except AssertionError:
            pass


def test_compare_is_bit_exact():
    core = _core()
    want = torch.randn(1, 1, 64, 96)
    want[0, 0, 3, 5] = 0.0
    ref = core.Ref("x", want)
    assert core.compare(ref, want.clone(), "t")["equal"]
    got = want.clone()
    got[0, 0, 3, 5] = -0.0  # (equal as numbers, not in its bits)
    c = core.compare(ref, got, "t")
    assert not c["equal"] and c["n"] == 1 and c["rows"] == 1 and c["first"]["index"] == [0, 0, 3, 5], c
    assert c["first"]["want"] == "0x0" and c["first"]["got"] == "0x80000000", c
    got = want.clone()
    got.view(torch.int32)[0, 0, 40, 7] ^= 1  # (one unit in the last place)
    got.view(torch.int32)[0, 0, 41, 0] ^= 1
    c = core.compare(ref, got, "t")
    assert not c["equal"] and c["n"] == 2 and c["rows"] == 2 and c["first"]["index"] == [0, 0, 40, 7], c
    nan = want.clone()
    nan[0, 0, 0, 0] = float("nan")
    assert core.compare(core.Ref("n", nan), nan.clone(), "t")["equal"]  # (the same NaN pattern IS equal)
    half = torch.randn(1, 1, 32, 32).to(torch.bfloat16)
    href = core.Ref("h", half)
    assert href.bits.dtype == torch.int16 and core.compare(href, half.clone(), "t")["equal"]
    other = half.clone()
    other.view(torch.int16)[0, 0, 31, 31] ^= 1
    c = core.compare(href, other, "t")
    assert c["n"] == 1 and c["first"]["index"] == [0, 0, 31, 31], c
    assert not core.compare(ref, want[:, :, :32], "t")["equal"]  # (another shape)


def test_hang_texts():
    core = _core()
    assert core.is_hang(
        "RuntimeError: TT_THROW ... TIMEOUT: device timeout, potential hang detected, the device is unrecoverable"
    )
    assert core.is_hang("TIMEOUT: device timeout in fetch queue wait, potential hang detected")
    assert not core.is_hang("RuntimeError: Failed to generate binaries for ihc_site_writer: build failed")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASSED {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                import traceback

                traceback.print_exc()
                print(f"FAILED {name}: {e!r}")
    print(f"{'FAILED' if failed else 'ALL PASSED'}: {failed} failed")
    sys.exit(1 if failed else 0)
