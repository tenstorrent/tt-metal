# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The reader of the host's token loop (eng_loop_tokens) when it loses its CPU at the worst place. Host only: no boards.

  python tests/test_engram_gap.py

A thread asks for a feed's tokens while this one plays the device. The library is built three times: with a pause between the reader's two looks, once as it is
and once with the two looks in the old order (then every feed that arrives in the pause must be reported as gone: the test can find the fault), and as shipped.
Also: a feed that is really gone, or was a reload, is still reported so, and one that never comes ends as a timeout."""
import ctypes as C
import subprocess, sys, tempfile, threading, time
from pathlib import Path

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

LOOK = "        const uint64_t served = p->served.load(std::memory_order_acquire);\n        ENG_BETWEEN;\n        const uint64_t s = b.seq.load(std::memory_order_acquire);\n"
OLD = "        const uint64_t s = b.seq.load(std::memory_order_acquire);\n        ENG_BETWEEN;\n        const uint64_t served = p->served.load(std::memory_order_acquire);\n"


def build(d, name, old, pause_us):
    here = Path(E.HERE)
    src = (here / "engram.cpp").read_text()
    assert src.count(LOOK) == 1, "the two looks are not where this test expects them"
    (d / f"{name}.cpp").write_text(src.replace(LOOK, OLD) if old else src)
    subprocess.check_call([str(here / "build.sh"), str(d / f"{name}.so"), str(d / f"{name}.cpp"), *([f"-DENG_BETWEEN=usleep({pause_us})"] if pause_us else [])])
    return d / f"{name}.so"


def run(so, feeds, gap_s):
    """-> how the reader fared: {'right', 'wrong', 'gone', 'timeout'}, and the checks of feeds that are gone"""
    first = E.lib()  # its signatures, on the library under test
    new = C.CDLL(str(so))
    for k in [k for k in dir(first) if k.startswith("eng_")]:
        getattr(new, k).restype, getattr(new, k).argtypes = getattr(first, k).restype, getattr(first, k).argtypes
    E._lib, keep = new, first
    try:
        tab = E.Tables(ram=False, populate=False, keep_warm=0)
        lp = E.TokenLoop(tab, [], [(0, 0, 0, 0, 0)] * 4)
        rng, got = np.random.default_rng(0), dict(right=0, wrong=0, gone=0, timeout=0)
        lines = rng.integers(0, 120000, (7, 16)).astype(np.int32)  # few, so that the tables' pages are in memory after the first round
        lp.reload(1, rng.integers(0, 120000, (16, 3)).astype(np.int32), [1] * 16)
        lp.play(1)
        for seq in range(2, feeds + 2):
            tok, out = lines[seq % len(lines)], []

            def read():
                try:
                    out.append(lp.tokens(seq, 5.0))
                except KeyError:
                    out.append("gone")
                except TimeoutError:
                    out.append("timeout")

            t = threading.Thread(target=read)
            t.start()
            time.sleep(gap_s * rng.random())
            lp.play(seq, tok)
            t.join()
            got[out[0] if isinstance(out[0], str) else "right" if (out[0] == tok).all() else "wrong"] += 1
        last, ends = feeds + 1, []
        for seq, want in ((1, KeyError), (last - 256, KeyError), (last + 1, TimeoutError)):
            try:
                lp.tokens(seq, 0.05)
                ends.append(False)
            except (KeyError, TimeoutError) as e:
                ends.append(type(e) is want)
        lp.close(), tab.close()
        return got, ends
    finally:
        E._lib = keep


def main():
    bad = 0
    E.lib()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, old, pause, feeds, gap in (("old_order_with_pause", True, 2000, 400, 0.004), ("with_pause", False, 2000, 400, 0.004), ("as_shipped", False, 0, 20000, 0.0003)):
            got, ends = run(build(d, name, old, pause), feeds, gap)
            ok = all(ends) and got["wrong"] == got["timeout"] == 0 and (got["gone"] > feeds // 4 if old else got["right"] == feeds)
            bad += not ok
            print(f"RES {'ok   ' if ok else 'WRONG'} {name}: {feeds} feeds {got}; gone, gone, never came: {ends}", flush=True)
    print(f"RES {'PASS' if not bad else 'FAIL'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
