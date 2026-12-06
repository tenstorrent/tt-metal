# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC ABSORB in place (QWEN4_HC_R_L1): host test of the kernel text order the in-place R' update depends on (audit absorb_inplace_audit_1, M3).

R' overwrites R in L1; that is safe only because worker c writes R'(b, c) AFTER its 4 r flags landed (r is sent by a reducer after the sum-of-squares tiles of ALL stats cores of the branch
arrived, i.e. after every stats core read its R tiles).  The simulator cannot see a regression of this order (the broken order is bit-equal on its own schedule), so the order is pinned here:
a tiny ``#if`` evaluator selects the active lines of ``hr_worker_dm.cpp`` for a define set and the statements must come in the audited order.
"""
import re
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "ttnn" / "fused" / "gr_read" / "kernels"


def active_lines(text, defs):
    """The lines of ``text`` the preprocessor keeps for the macro set ``defs`` (``#ifdef`` / ``#ifndef`` / ``#if`` with defined(), !, &&, ||, ``#else``, ``#endif``)."""

    def cond(expr):
        py = re.sub(r"defined\s*\(\s*(\w+)\s*\)", lambda m: str(m[1] in defs), expr.split("//")[0])
        py = py.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        assert re.fullmatch(r"[\sA-Za-z()]*", py) and set(re.findall(r"[A-Za-z]+", py)) <= {
            "True",
            "False",
            "and",
            "or",
            "not",
        }, expr
        return bool(eval(py))  # noqa: S307 (only True / False / and / or / not / parentheses, checked above)

    out, stack = [], []  # stack of [parent_active, taken, active]
    for line in text.splitlines():
        t = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|else|endif)\b\s*(.*)", t)
        if not m:
            if all(f[2] for f in stack):
                out.append(line)
            continue
        kw, rest = m[1], m[2]
        parent = all(f[2] for f in stack)
        if kw in ("ifdef", "ifndef", "if"):
            c = (
                (rest.split()[0] in defs)
                if kw == "ifdef"
                else (rest.split()[0] not in defs)
                if kw == "ifndef"
                else cond(rest)
            )
            stack.append([parent, c, c])
        elif kw == "else":
            stack[-1][2] = not stack[-1][1]
        else:
            stack.pop()
    assert not stack
    return "\n".join(out)


def order(text, *needles):
    pos = []
    for n in needles:
        m = re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(n), text
        )  # whole identifier start: ``r.push_back`` is not ``xr.push_back``
        assert m, f"missing {n!r}"
        pos.append(m.start())
    assert pos == sorted(pos), dict(zip(needles, pos))


WORKER = (KERNELS / "hr_worker_dm.cpp").read_text()


def test_shipped_order_the_rnew_write_follows_the_r_flags():
    a = active_lines(WORKER, {"HR_ABSORB"})
    assert a.count("noc.async_write(rw, rnew") == 1  # one R' write site on the default path
    order(
        a,
        "hr_clear_flags(r.get_write_ptr()",  # stale flags cleared before any wait
        "async_read_barrier<NocOptions::TXN_ID>(trid3)",  # this worker's own R tiles are read
        "hr_wait_flags(r.get_write_ptr()",  # all 4 r flags landed = every stats core read its R tiles
        "r.push_back(branches)",
        "rw.wait_front(branches)",
        "noc.async_write(rw, rnew",  # only now R' may overwrite R
        "rw.pop_front(branches)",
    )


def test_without_absorb_there_is_no_rnew_write():
    assert "rnew" not in active_lines(WORKER, set())


def test_the_evaluator_tells_the_broken_variant_apart():
    if "HR_FAULT_RNEW_EARLY" not in WORKER:  # the fault hooks live on the dev branch only (sim_inplace_fault.py)
        return
    e = active_lines(WORKER, {"HR_ABSORB", "HR_FAULT_RNEW_EARLY"})
    assert e.count("noc.async_write(rw, rnew") == 1
    order(e, "noc.async_write(rw, rnew", "hr_wait_flags(r.get_write_ptr()")  # the FAULT order is the reverse


def test_stats_core_reads_r_before_it_reports_to_the_reducer():
    s = active_lines((KERNELS / "hr_stats_dm.cpp").read_text(), {"HR_ABSORB"})
    order(s, "noc.async_read(residual, xr", "noc.async_read_barrier();", "hr_send(")
