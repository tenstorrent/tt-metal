# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Experiment hooks: internal, not part of the public API (README does not list them).

One hook table for the C++ op and the Python reference (_pyref, which imports this module as its own _debug). Every
hook forces a choice the planner already prices, adds profiling, or turns off a fast path so it can be checked against
the slow one. No hook is needed for speed or correctness. Names (values are strings); "C++" marks the hooks the C++ op
reads (the others only steer the Python reference):
  ARGTAB=0|alt        C++: per-core runtime args instead of the argument tables; alt: every other table placement
                      refused (tables and per-core args mixed in one program)
  ACT_FAST=0|3|4      C++: bf16-output epilogue form (_hw.act_variant): 4 (default) form H with SFPLOADMACRO co-issue,
                      3 form H (its bit reference), 0 tt-metal's fp32-accurate forms (the accuracy reference)
  ACT_ROWS=0          C++: the faces 0-1 epilogue instead of the rows form (the rows form's bit reference)
  AG_PATH=fused|split C++: force all_gather_matmul's path (priced otherwise)
  RS_PATH=split|fused|decoupled  C++: force matmul_reduce_scatter's path (priced otherwise)
  XRD_PLACE=row|rows, XRD_NOC=0|1  C++: force the decoupled RS workers' placement / sender NoC
  XRD_FIN=0           C++: the decoupled RS without finisher cores (the workers run stage 3 themselves)
  CCL_SWAP=0|1        C++: the gather workers' RISCs swapped (fabric sender on NoC0 / NoC1): the gate-race test
  CCL_LINE=1          C++ (GCL): a collective weight prepared under it runs its axis' groups as lines even where the
                      fabric closes them into rings (the line schedule's test on a torus-cabled Galaxy)
  CCL_MC=1            C++ (GCL): FusedAG on a Galaxy group gathers by fabric multicast instead of store-and-forward
  1D_ILQ=0            C++: the in-place interleaved weight's 1D read priced at CH_MED on one core's timeline (the price
                      before NTP, DESIGN.md 2.30) instead of the row groups and the request-merge rule (A / B only)
  1D_ILR=0            C++ and _pyref: the 1D il candidates priced by the fluid il read only, not refined by the
                      request-level read and its branch and bound (DESIGN.md 2.33, §4 IBW-1 round 11) (A / B only)
  1D_ILNOC1=1         C++: the 1D in-place interleaved read's cross-door bank on NoC1 from each receiver core's NoC1
                      RISC (in0r_il.cpp; DESIGN.md 2.33 round 12): an A/B switch, off by default (the program unchanged)
  CMO=0               C++ and _pyref: the compute priced as before CMO (math only per subblock, no 1D partials
                      handshake; DESIGN.md 2.32): the old pick on any die (A / B only)
  2D_SIM=1            C++: the 2D estimate by the block simulation (simulate, its rho loop and clock solve) instead of
                      the closed form (DESIGN.md 2.37; A / B only: the simulation is an offline analysis tool)
  IN0_PFWAIT=1        C++: the 2D in0 sender polls its own slot for the next block's prefetch through block k's read
                      barrier and the receivers' wait, instead of checking it at one instant (DESIGN.md 2.37; A / B only)
  K6=0                C++: the K5 / K6 / K7 broadcast checks off (BANDS candidate filter and launch check): only to
                      measure a plan the rule refuses (DESIGN.md §1.2 K6); such a plan can hang the NoC
  MEMO, NOCSWAP, ASIDE, COMPACT, IN0_SENDER, 2D_*, WDIST_RA, ROWS_RA, 1D_WVC, 1D_WFLUSH, 1D_WNOC, BANDS_SKIP,
  MLP_XZONE, MLP_ONLY, XRD_ACCT, XRD_*_DELAY, XRD_DEPTH, XRD_NSP, XRD_DBG, XRD_DBG_K, XRS_PZ, XRS_SKEW
                      the Python reference's (see _pyref/_debug's history in DESIGN.md)

Set them for a process with AMM_DEBUG="ACT_FAST=3,ARGTAB=0" (read once, at import), or inside one process with
`with _debug.force(ACT_FAST=3): ...` (None unsets a name; nests). force() starts a new plan / call-cache generation on
entry and exit (C++: automatmul_bump_generation), so forced and unforced calls never share a plan.

The AMM_1D* process-environment switches (AMM_1D, AMM_1D_IN0, _CORNER, _IBW, _PLACE, _NS1, _SUB) are read by the C++
planner when a call signature is planned: set them with os.environ (or `with _debug.switches(AMM_1D_IN0="amm"): ...`)
and call reset_caches() after changing one in a running process (a newly prepared weight plans afresh anyway).
"""
import os
import sys

KNOWN = frozenset({"BANDS_SKIP", "MEMO", "ARGTAB", "NOCSWAP", "ASIDE", "COMPACT", "IN0_SENDER", "2D_IBW", "2D_SUB",
                   "2D_TR", "2D_NOB", "2D_NOBW", "WDIST_RA", "ROWS_RA", "1D_WVC", "2D_WVC", "1D_WFLUSH", "1D_WNOC",
                   "ACT_FAST", "ACT_ROWS", "MLP_XZONE", "MLP_ONLY", "AG_PATH", "RS_PATH", "XRD_PLACE", "XRD_NOC",
                   "XRD_FIN", "XRD_ACCT", "XRD_RD_DELAY", "XRD_WR_DELAY", "XRD_ADD_DELAY", "XRD_DEPTH", "XRD_NSP",
                   "XRD_DBG", "XRD_DBG_K", "CCL_SWAP", "XRS_PZ", "XRS_SKEW", "CCL_LINE", "CCL_MC", "K6", "SKIPMM", "TOUT",
                   "1D_ILQ", "1D_ILR", "1D_ILNOC1", "CMO", "IN0_PFWAIT", "2D_SIM"})
# the AMM_1D* switches the 1D planner reads from the environment: part of key(), so they can be toggled in one process
ENV_KEYED = ("AMM_1D", "AMM_1D_IN0", "AMM_1D_CORNER", "AMM_1D_IBW", "AMM_1D_PLACE", "AMM_1D_NS1", "AMM_1D_SUB", "AMM_1D_PCN", "AMM_BATCHED")


def _check(names, where):
    bad = sorted(set(names) - KNOWN)
    if bad:
        raise ValueError(f"automatmul {where}: unknown debug hook(s) {bad}; known: {sorted(KNOWN)}")


def _parse(text):
    out = {}
    for kv in filter(None, (x.strip() for x in text.split(","))):
        k, sep, v = kv.partition("=")
        if not sep:
            raise ValueError(f"AMM_DEBUG entry {kv!r} is not NAME=value")
        out[k.strip()] = v.strip()
    _check(out, "AMM_DEBUG")
    return out


_BASE = _parse(os.environ.get("AMM_DEBUG", ""))
_STACK = []
_CUR = dict(_BASE)
_KEY = [tuple(sorted(_CUR.items()))]
_NATIVE = [None]  # the C++ module (set by the package's __init__); None: the Python reference alone


def _push():
    """Hand the hook table to the C++ op and start a new generation there (plans and call caches re-derive)."""
    n = _NATIVE[0]
    if n is not None:
        n.automatmul_debug_set(dict(_CUR))
        n.automatmul_bump_generation()


def get(name, default=None):
    """The hook's value (a string) or default."""
    return _CUR.get(name, default)


def key():
    """Part of every Python plan / program cache key: the hooks in effect, and the AMM_1D* switches (ENV_KEYED)."""
    env = os.environ
    return _KEY[0] + tuple(env.get(k) for k in ENV_KEYED)


def _update():
    cur = dict(_BASE)
    for d in _STACK:
        for k, v in d.items():
            if v is None:
                cur.pop(k, None)
            else:
                cur[k] = v
    _CUR.clear()
    _CUR.update(cur)
    _KEY[0] = tuple(sorted(_CUR.items()))


def reset_caches():
    """Forget every memoized call and plan of the C++ op (and the Python reference's memoized calls, if loaded). Call
    it after changing an AMM_* environment switch in a running process."""
    _push()
    pkg = __name__.rpartition(".")[0]
    for name in (pkg + "._pyref._dispatch", pkg + "._dispatch"):
        m = sys.modules.get(name)
        if m is not None and hasattr(m, "ENV_GEN"):
            m.ENV_GEN[0] += 1


class force:
    """with _debug.force(ACT_FAST=3, **{"2D_IBW": 8}): ... sets debug hooks for the block (None: unset), with
    reset_caches() on entry and exit."""

    def __init__(self, **kv):
        _check(kv, "force()")
        self.kv = {k: (None if v is None else str(v)) for k, v in kv.items()}

    def __enter__(self):
        _STACK.append(self.kv)
        _update()
        reset_caches()
        return self

    def __exit__(self, *exc):
        for i in range(len(_STACK) - 1, -1, -1):
            if _STACK[i] is self.kv:
                del _STACK[i]
                break
        _update()
        reset_caches()


class switches:
    """with _debug.switches(AMM_1D_IN0="amm", AMM_1D=None): ... sets (None: unsets) process-environment AMM_*
    switches for the block, with reset_caches() on entry and exit."""

    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        for k, v in self.kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        reset_caches()
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        reset_caches()
