# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What each health-check tier runs. The one file to edit to add a tier, or to
add, move or drop a step in one.

The phases always run in the same order, fixed in diag_runner.run_diag():

    snapshot -> resets -> tests -> retest -> busbar -> links -> post_test_resets -> tray_power -> triage -> eth_status -> qsfp_tests -> sys_triage
        -> erisc_debug -> pcie_aer

The order is load-bearing (the triage probes, the ETH status read, the QSFP
collector, sys-triage and the ERISC debug dump all open every chip, so they must
not overlap the tests, and must come after a discrete reset; see the comments on
each field below), so a tier does not reorder phases. It only picks what each
one does. A phase a tier leaves empty is still in the report, as a SKIP that
names the tier — except retest, post_test_resets and pcie_aer, whose phases are
left out of the report when there is nothing to run.

Where the steps a tier can name are defined:

    resets, post_test_resets,
    retest_reset              tt-smi flags: "-glx_reset"
    tests, retest             TESTS (gtest), BENCHES (mem_bench), PYTESTS (pytest) and DIDT_RUNNERS
                              (tests/didt/didt_runner.py) in diag/device_tests.py
    triage                    TRIAGE_TOOLS in diag/triage.py

A name that isn't defined there fails at import, so a typo stops
`diag_runner.py --help` (and the image's build-time smoke test) rather than a run.

Adding or renaming a tier also means updating, by hand, the tier lists in
run_diag.sh (its case statement and --help), run_diag_docker.sh (both case
statements, the sys-triage tier check and --help) and run_health_check.py's
--tier choices, plus the tier table in HEALTH_CHECK.md.
tools/scaleout/exabox/tests/test_diag_tiers.py fails until they agree with
TIERS.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from dataclasses import dataclass, replace
from typing import NamedTuple

from diag.busbar import GALAXY_DIR, LOADS, READBACKS, hook_load, part_ok
from diag.device_tests import BENCHES, DIDT_RUNNERS, PYTESTS, TESTS
from diag.links import CABLE_PORTS, FAMILY_PORTS
from diag.resets import RESET_FLAGS
from diag.triage import TRIAGE_TOOLS


@dataclass(frozen=True)
class Tier:
    # Pre-test reset loop, in order. Each reset is followed by a rescan, a chip recount and a revalidated snapshot.
    resets: tuple[str, ...] = ()

    # Device tests, in order: names from TESTS / BENCHES / PYTESTS, then DIDT_RUNNERS. The DIDT runner resets the
    # galaxy before each of its attempts, so it follows the gtests and pytests, which see the unit as the pre-test
    # resets left it.
    tests: tuple[str, ...] = ()

    # The firmware reads (diag/firmware.py), one check before the tests: SPI boot-fs checksums and ETH mailboxes.
    firmware_reads: bool = False

    # Rerun after retest_reset + snapshot: the GDDR ACT alias is boot-dependent,
    # and a DRAM or ETH fault that only shows from a fresh reset shows here.
    # -glx_reset matches the deployment runner's per-iteration reset.
    retest: tuple[str, ...] = ()
    retest_reset: str = "-glx_reset"

    # Boots a retest test runs on, counting the first run; a retest test not
    # listed gets 2. Each extra boot is a round: retest_reset + snapshot, then
    # every test that wants more boots runs again (see diag/retest.py).
    retest_boots: tuple[tuple[str, int], ...] = ()

    # Reset run between the tests and the triage phase. Two reasons it sits
    # there: the triage probes open every chip read-write, so they must not
    # overlap the tests, and the tools have no SIGBUS handler — tt-kmd zaps
    # every mapping on reset, so a reset concurrent with a probe kills it
    # outright rather than being reported. A discrete reset that completes
    # first rules both out. Bare: no revalidation snapshot (see
    # diag.resets.run_post_test_reset). Skipped by --skip-reset and --skip-triage.
    post_test_resets: tuple[str, ...] = ()

    # First-step triage tools: names from TRIAGE_TOOLS.
    triage: tuple[str, ...] = ()

    # Read every on-host ETH link twice with tt-triage's check_eth_status and
    # judge the two reads (diag/eth_status.py). It opens every chip, so it sits
    # after the post-test reset like the triage tools; it never resets, and
    # stops before opening a chip if one has dropped off PCIe.
    eth_status: bool = False

    # The same ETH status read after each pre-test reset: a link that
    # trains on one reset and not the next shows here, by reset.
    eth_after_reset: bool = False

    # Print the ETH link summary at the end of the run (diag/eth_summary.py), for
    # the person at the console rather than the dashboard: a verdict, what is
    # broken and where, and the cabling found. Kept as logs/eth_status_summary.txt
    # too. Needs eth_status.
    eth_summary: bool = False

    # Collect a tt-bh-glx-cluster-debug ETH dump and check it. A minutes-long
    # ETH sweep; it sits in the same slot as triage, after the post-test reset.
    qsfp_tests: bool = False

    # Collect the syseng sys-triage bundle. It is the record of a unit's state
    # taken before the BMC power cycles it, and its vuart and scratch reads are
    # worth most on a unit that has not been reset since it misbehaved.
    sys_triage: bool = False

    # Judge the new PCIe AER errors per chip: over the tests and the load before the post-test reset (pcie_aer_diff,
    # each chip's and its root port's counters, diag/aer.py read_aer), and over the whole run (pcie_aer_delta, diag/aer.py
    # AerWindow), from after the pre-test resets to the end, across each later reset. Both in one pcie_aer phase, after
    # the last one; left out of the report when there is no window to judge (a dry run).
    aer_diff: bool = False

    # The bus-bar stage (diag/busbar.py), BUSBAR_STEPS[load_mode], after the tests; "" runs none.
    load_mode: str = ""

    # The links stage (diag/links.py): the 2-chip all-gather of each linked pair, and the sweep after a link fault.
    links: bool = False

    # Dump the ETH base firmware's state on every ETH core (diag/erisc_debug.py):
    # FW sections against the release ELF, the ERISC0 top frame, the boot
    # postcodes. Read-only, and last, so it records the state every earlier step
    # left, whether or not they passed.
    erisc_debug: bool = False


class Step(NamedTuple):
    """One bus-bar step: a clock-checked quiet, then one load for load_s."""

    name: str
    quiet_s: int
    load: str  # a key of busbar.LOADS ("part": the argv program), or "hook:<name>" (run by --hook)
    load_s: int  # 0: the load's own length (pcie_bw)
    env: dict | None = None  # merged over the load's own env (e.g. a lower MAX_UTIL_FPU_UTILIZATION_PCT)
    argv: tuple = ()  # load "part": a galaxy/ program and its args; {out} is the step's own output directory


def _chunks(*mins: int) -> tuple[Step, ...]:
    return tuple(Step(f"chunk{m}m", 10, "max_util", 60 * m) for m in mins)


# Two bursts, max load in growing chunks, a step load, the CCL mix, the PCIe bandwidth reads, then the --hook power
# virus. Plain is under 1800 s of quiet + load; full is longer; smoke runs each load for seconds.
_BURSTS = (Step("burst1", 60, "didt", 30), Step("burst2", 60, "didt", 30))
_TAIL = (
    Step("step", 10, "didt", 90),
    Step("ccl", 10, "allgather", 120),
    Step("pcie_bw", 10, "pcie_bw", 0),
    Step("power_virus", 10, "power_virus", 240),
)
BUSBAR_STEPS: dict[str, tuple[Step, ...]] = {
    "smoke": tuple(Step(s.name, 1, s.load, 5 if s.load_s else 0) for s in (_BURSTS[0], *_chunks(1), *_TAIL)),
    "plain": (*_BURSTS, *_chunks(1, 2, 3, 4), *_TAIL),
    "full": (
        *_BURSTS,
        *_chunks(1, 2, 3),
        Step("chunk25m", 60, "max_util", 1500),
        Step("chunk1m_after", 60, "max_util", 60),
        *_TAIL,
    ),
}

DIDT_OPS = "16k_hifi2,16k_bf8_lofi"
DIDT_X_OPS = "16k_hifi4,16k_bfp4_lofi,16k_bf8_hifi2,16k_bfp4_hifi3,8k_fp32_hifi4,8k_int32_eltwise"
SMOKE_S = 2
PARTS = ("qb", "mix", "step", "heavy", "code")
# parts_plan()'s knobs (a caller's --stage-config busbar_parts object): name -> (type, what it sets). Unset: the plan as is.
PART_KNOBS = {
    "heavy_s": (int, "heavy: seconds of DIDT ops"),
    "ops": (str, "heavy: the DIDT ops, comma-separated"),
    "x_s": (int, "heavy: seconds at the end that also run the extra DIDT ops (0: none)"),
    "x_ops": (str, "heavy: the extra DIDT ops, comma-separated"),
    "heavy_n": (int, "mix, heavy: heavy ops per launch"),
    "gap_ms": (int, "qb, mix, step, heavy: pause after each burst of heavy ops, ms"),
    "trays": (str, "mix, heavy: load only these trays, 1-4 comma-separated"),
    "mm_throttle": (int, "qb, mix, step, heavy: matmul di/dt throttle, TT_MM_THROTTLE_PERF 1-5"),
    "order": (str, "the steps in order, comma-separated, each once; a name outside PARTS is a hook:<name> step"),
    "chunks": (str, "mix: chunk minutes, comma-separated (full: the last one is full's long chunk)"),
    "long_min": (int, "mix: minutes of full's last chunk (25)"),
    "qb_n": (int, "qb: clock-checked quiet + burst cycles (2)"),
    "shape": (str, "mix: a tray-drop load shape (galaxy/drop_shapes.py); needs trays"),
    "shape_tray": (int, "mix: the tray shape aims at (2)"),
    "pre_ramp_s": (
        int,
        "mix, heavy: seconds of full load before the first chunk, measured for the top-up, not counted (0: none)",
    ),
    "pre_warm_s": (int, "mix, heavy: more full load after the top-up is set, before the first chunk (0)"),
    "topup_telem": (
        str,
        "mix, heavy: the C8 telemetry file the load top-up reads over the pre-ramp; needs topup_limits",
    ),
    "topup_limits": (str, "mix, heavy: the C8 limits file the load top-up reads (read only); needs topup_telem"),
    "hook_s": (dict, "each hook:<name> step's length in seconds, by name (0 if unset)"),
}
_NAME = re.compile(r"[A-Za-z0-9_]+")


def _knobs(over: dict) -> dict:
    """parts_plan()'s set knobs, checked: a ValueError names the first bad one."""
    if unknown := set(over) - set(PART_KNOBS):
        raise ValueError(f"unknown knob {', '.join(sorted(unknown))}; expected: {', '.join(PART_KNOBS)}")
    ov = {k: v for k, v in over.items() if v is not None}
    for k, v in ov.items():
        if not isinstance(v, PART_KNOBS[k][0]) or isinstance(v, bool):
            raise ValueError(f"{k}: a {PART_KNOBS[k][0].__name__} (got {v!r})")
    for k, lo in (
        ("heavy_s", 1),
        ("heavy_n", 1),
        ("x_s", 0),
        ("gap_ms", 0),
        ("long_min", 1),
        ("qb_n", 1),
        ("pre_ramp_s", 0),
        ("pre_warm_s", 0),
    ):
        if k in ov and ov[k] < lo:
            raise ValueError(f"{k}: at least {lo} (got {ov[k]})")
    if ov.get("mm_throttle", 1) not in range(1, 6):
        raise ValueError(f"mm_throttle: 1-5 (got {ov['mm_throttle']})")
    if ov.get("shape_tray", 2) not in range(1, 5):
        raise ValueError(f"shape_tray: 1-4 (got {ov['shape_tray']})")
    for k in ("ops", "x_ops", "trays", "order", "chunks"):
        if k in ov:
            ov[k] = ov[k].replace(" ", "").strip(",")
            if not ov[k] and k != "x_ops":
                raise ValueError(f"{k}: empty")
    if ("topup_telem" in ov) != ("topup_limits" in ov) or ("topup_telem" in ov and not ov.get("pre_ramp_s")):
        raise ValueError("topup_telem and topup_limits come together and need a pre_ramp_s above 0")
    if ov.get("pre_warm_s") and not ov.get("pre_ramp_s"):
        raise ValueError("pre_warm_s is the warm-up of the pre-ramp: it needs a pre_ramp_s above 0")
    if "shape" in ov and "trays" not in ov:
        raise ValueError("shape runs parts on some trays only: it needs trays")
    if "trays" in ov and not all(t in ("1", "2", "3", "4") for t in ov["trays"].split(",")):
        raise ValueError(f"trays: tray numbers 1-4, comma-separated (got {ov['trays']!r})")
    for k in ("ops", "x_ops"):
        if k in ov and not all(_NAME.fullmatch(o) for o in ov[k].split(",") if o):
            raise ValueError(f"{k}: op names (letters, digits, _), comma-separated (got {ov[k]!r})")
    if "order" in ov:
        names = ov["order"].split(",")
        if not all(_NAME.fullmatch(n) for n in names) or len(set(names)) != len(names):
            raise ValueError(
                f"order: step names (letters, digits, _), each once, comma-separated (got {ov['order']!r})"
            )
    if "chunks" in ov:
        try:
            ok = all(float(m) > 0 for m in ov["chunks"].split(","))
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"chunks: minutes above 0, comma-separated (got {ov['chunks']!r})")
    hs = ov.get("hook_s", {})
    if not all(isinstance(n, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0 for n, v in hs.items()):
        raise ValueError(f"hook_s: step name to seconds >= 0 (got {hs!r})")
    hooks = {n for n in ov.get("order", "").split(",") if n not in PARTS}
    if set(hs) - hooks:
        raise ValueError(f"hook_s: {sorted(set(hs) - hooks)} not a hook step in order")
    return ov


def parts_plan(mode: str, **over) -> tuple[Step, ...]:
    """The bus-bar parts of the galaxy/ programs for *mode* (a key of BUSBAR_STEPS): qb (clock-checked quiet and burst
    cycles), mix (the chunked CCL, heavy, matmul, SFPU, DRAM and PCIe load with the walls after its chunks), step (one
    burst, its numeric read after it), heavy (DIDT ops, each output checked) and code (a code readback, no load).
    *over* is PART_KNOBS; its order may put hook:<name> steps among the parts."""
    if mode not in BUSBAR_STEPS:
        raise ValueError(f"unknown mode {mode!r}; expected one of: {', '.join(BUSBAR_STEPS)}")
    ov = _knobs(over)
    full = mode == "full"

    def s(plain: int, full_s: int | None = None) -> int:
        return min(SMOKE_S, plain) if mode == "smoke" else full_s if full and full_s is not None else plain

    qq, qb, gap, qn = s(60), s(30), s(10), ov.get("qb_n", 2)
    cm = [round(float(m) * 60) for m in ov["chunks"].split(",")] if "chunks" in ov else [60, 120, 180, 240]
    # a given chunk list already holds full's last chunk
    last = s(cm[-1]) if "chunks" in ov else s(cm[-1], 60 * ov.get("long_min", 25))
    chunks = (*(s(c) for c in cm[:-1]), last)
    dbi, l1, noc, rf, rw = s(10, 120), s(12, 60), s(5, 100), s(3, 15), s(35)
    sq, sb, hv = s(10), s(90), ov.get("heavy_s", s(90, 750))
    xs, code = min(ov.get("x_s", s(10, 750)), hv), {"smoke": 1, "plain": 5, "full": 60}[mode]
    ops, x_ops, n, gap_ms = (
        ov.get("ops", DIDT_OPS),
        ov.get("x_ops", DIDT_X_OPS),
        ov.get("heavy_n", 16),
        ov.get("gap_ms", 50),
    )
    env = {"TT_MM_THROTTLE_PERF": str(ov["mm_throttle"])} if "mm_throttle" in ov else None
    on_trays = ("--trays", ov["trays"]) if "trays" in ov else ()
    pre = (ov.get("pre_ramp_s", 0), ov.get("pre_warm_s", 0))
    # the load top-up retune of the pre-ramp: chunk_load.py runs it only with FLEET_TOPUP=1 in its environment
    topup = (("--pre-ramp-s", str(pre[0]), "--pre-warm-s", str(pre[1])) if any(pre) else ()) + (
        ("--topup-telem", ov["topup_telem"], "--topup-limits", ov["topup_limits"]) if "topup_telem" in ov else ()
    )
    shape = ("--shape", ov["shape"], "--shape-tray", str(ov.get("shape_tray", 2))) if "shape" in ov else ()
    burst = (
        "--heavy",
        "lofi_all",
        "--burst-gap-ms",
        str(gap_ms),
        "--burst-steps",
        "8",
        "--sfpu-par",
        "1",
        "--sfpu-act",
        "gelu:1",
    )
    rows = ("--gap-s", str(gap), "--rows", "{out}/rows.jsonl", "--beat", "{out}/beat")

    def load(parts: str) -> tuple[str, ...]:
        n_ = ("--heavy-n", str(n), "--heavy-pcie-mb", "16", "--pcie-every", "1")
        return ("--parts", parts, "--cqs", "2", *n_, *burst, *(("--calib-reps", "1") if mode == "smoke" else ()))

    def ub0(q: int, b: int, *extra: str) -> tuple[str, ...]:
        quiet = ("--wait-quiet-min", "0", "--idle-s", str(q), "--burst-s", str(b))
        out = ("--result", "{out}/result.json", "--telem", "{out}/telem.csv")
        return ("ub0_repro.py", "--load", "ub0", *burst, *extra, *quiet, *out)

    mins = ",".join(f"{c / 60:g}" for c in chunks)
    mix = ("chunk_load.py", "--chunk-min", mins, *load("heavy,h3,mm,sfpu,dram,pcie"), *on_trays, *shape, *topup)
    mix += ("--heavy-check-each", "1", "--heavy-cols-rotate", "512,511", "--rw-after", "1", "--rw-s", str(s(15)))
    mix += ("--rw-wall-s", str(rw), "--dbi-wall-s", str(dbi), "--l1-wall-s", str(l1), *(("--l1-full",) if full else ()))
    mix += ("--noc-wall-s", str(noc), "--rf-wall-s", str(rf), *rows)
    heavy = (
        "chunk_load.py",
        "--chunk-min",
        f"{hv / 60:g}",
        *load("heavy"),
        *on_trays,
        *topup,
        "--heavy",
        ops,
        "--sfpu-par",
        "0",
    )
    heavy += ("--heavy-check-each", "1", "--sfpu-vote", "1", "--heavy-x", x_ops, "--heavy-x-s", str(xs), *rows)
    codes = ("exalens_probe.py", "--code", "--budget-s", str(code), "--scope", mode)
    codes += ("--cursor-file", "{out}/cursor", "--out", "{out}/result.json")
    q = 1 if mode == "smoke" else 10
    by = {
        "qb": Step("qb", q, "part", qn * (qq + qb), env, ub0(qq, qb, "--numeric-every", "-1", "--cycles", str(qn))),
        "mix": Step("mix", q, "part", sum(pre) + sum(chunks) + gap * len(chunks) + rw + dbi + l1 + noc + rf, env, mix),
        "step": Step("step", q, "part", sq + sb, env, ub0(sq, sb, "--numeric-every", "500")),
        "heavy": Step("heavy", q, "part", sum(pre) + hv + gap, env, heavy),
        "code": Step("code", q, "part", code + 25, argv=codes),
    }
    order = ov["order"].split(",") if "order" in ov else PARTS
    if bad := [m for m in order if m not in by and not hook_load(f"hook:{m}")]:
        raise ValueError(f"order: {', '.join(bad)} neither a part nor a hook step name (a-z, 0-9, _)")
    return tuple(by.get(m) or Step(m, q, f"hook:{m}", ov.get("hook_s", {}).get(m, 0)) for m in order)


def default_steps(mode: str, **knobs) -> tuple[Step, ...]:
    """The bus-bar steps a tier runs by default: BUSBAR_STEPS[mode], then the galaxy programs' parts of
    parts_plan(mode, **knobs) (named part_<name>, as `step` is also a BUSBAR_STEPS name). A caller's stage config
    busbar_steps/busbar_parts replaces them."""
    return (*BUSBAR_STEPS[mode], *(s._replace(name=f"part_{s.name}") for s in parts_plan(mode, **knobs)))


_WEEKLY = Tier(
    resets=("-glx_reset", "-glx_reset", "-glx_reset"),
    tests=(
        "gddr_full",
        "gddr_retention",
        "gddr_act_c3",
        "eth_link_up",
        "eth_bandwidth",
        "eth_data_integrity",
        "noc_integrity",
        "pcie_read",
        "pcie_write",
        "fabric_all_gather_matmul_galaxy",
        "didt_runner_weekly",
    ),
    retest=("gddr_full", "gddr_act_c3", "eth_link_up", "eth_bandwidth", "eth_data_integrity", "gddr_retention"),
    eth_after_reset=True,
    # Each boot trains GDDR afresh. gddr_retention gets 5, 5.5 min of weekly on a
    # galaxy: ~42 s a run, and boots 3 to 5 each add a reset and a snapshot
    # (~1.4 min a round; the snapshot is slower when a link to another galaxy
    # can't finish training, see HEALTH_CHECK.md). gddr_act_c3 (~10 min) gets 2.
    retest_boots=(("gddr_retention", 5),),
    post_test_resets=("-glx_reset",),
    triage=("host_side", "device_side"),
    qsfp_tests=True,
    aer_diff=True,
    load_mode="plain",
    links=True,
    firmware_reads=True,
    erisc_debug=True,
)

TIERS: dict[str, Tier] = {
    # Quick ETH link health, based on Veljko Cankovic's script: the unit read as
    # found, the snapshot and two ETH status reads 30 s apart. No resets and no
    # tests, so nothing changes the state being read, and a fault is still
    # there for whoever picks it up. The sys-triage bundle comes last, with the
    # unit still as found. The one tier anyone may run by hand, so it ends with
    # the ETH link summary.
    "flash": Tier(
        eth_status=True,
        eth_summary=True,
        sys_triage=True,
        erisc_debug=True,
    ),
    # The scheduled run. The DIDT runner goes last: it resets the galaxy before each of its attempts, so the gtests
    # still see the unit as the pre-test resets left it.
    "daily": Tier(
        resets=("-glx_reset", "-glx_reset"),
        tests=("gddr_fast", "eth_link_up", "eth_bandwidth", "pcie_read", "pcie_write", "didt_runner_daily"),
        eth_after_reset=True,
        post_test_resets=("-glx_reset",),
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        load_mode="smoke",
        links=True,
        firmware_reads=True,
        erisc_debug=True,
    ),
    # daily, with every test, the full GDDR pattern set, the DIDT runner's weekly
    # config and the galaxy load at plain length.
    "weekly": _WEEKLY,
    # weekly with gddr_act_all (superset of gddr_act_c3) and the galaxy load at
    # full length, plus the AER errors over the run, the ETH status read and the
    # sys-triage bundle: everything, for a unit with an issue, so the run's logs
    # can go straight on its bug report.
    "full": replace(
        _WEEKLY,
        tests=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.tests),
        retest=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.retest),
        sys_triage=True,
        eth_status=True,
        load_mode="full",
    ),
    # Data collection before a BMC reboot. No resets and no tests: a reset
    # would wipe the state the triage, QSFP and sys-triage phases are there to
    # record, and a stress test on a unit already headed for a power cycle only
    # disturbs it. With no tests there is nothing for triage to overlap, so no
    # post-test reset either.
    "pre_bmc_reboot": Tier(
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        sys_triage=True,
        erisc_debug=True,
    ),
    # Data collection after a BMC reboot. The same steps as pre_bmc_reboot for
    # now, as its own entry so the two can change independently.
    "post_bmc_reboot": Tier(
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        sys_triage=True,
        erisc_debug=True,
    ),
}

# Old names, accepted until the exabox-infra and tt-orchestration callers move
# over. The report records the new name.
DEPRECATED_TIER_ALIASES: dict[str, str] = {
    "light": "daily",
    "medium": "daily",
    "deploy": "weekly",
    "pre_reboot": "pre_bmc_reboot",
}

# every bus-bar step name the tiers can run (the union of BUSBAR_STEPS' Step names)
STEPS = tuple(dict.fromkeys(s.name for m in BUSBAR_STEPS for s in default_steps(m)))


def select_tests(tier: Tier, only: str, steps: tuple[Step, ...] | None = None) -> tuple[Tier, tuple[str, ...]]:
    """*tier* cut down to the tests named in *only* (comma-separated; --tests), and the bus-bar steps to run.

    A name is one of the tier's tests, "links" (its links stage) or, when the tier loads the chips (load_mode), one
    bus-bar step as its check is named (busbar_<step>, e.g. busbar_burst1, or busbar_heavy of a stage config's parts); "busbar" is every step. The
    steps are the tier's own unless the caller's *steps* (stage config busbar_steps) replace them. A name the tier does
    not run is a ValueError that lists what it does run. Naming no bus-bar step turns the bus-bar stage off (load_mode
    ""). The retest keeps only the picked tests' runs."""
    names = [n for n in only.replace(" ", "").split(",") if n]
    own = tuple(s.name for s in (steps or default_steps(tier.load_mode))) if tier.load_mode else ()
    named = ("busbar", *(f"busbar_{s}" for s in own)) if own else ()
    fw = ("firmware_reads",) if tier.firmware_reads else ()
    pairs = ("links",) if tier.links else ()
    bad = [n for n in names if n not in tier.tests and n not in named and n not in fw and n not in pairs]
    if bad or not names:
        raise ValueError(
            f"--tests {only!r}: {', '.join(bad) or 'no test named'} not in this tier; "
            f"it runs: {', '.join((*fw, *tier.tests, *named, *pairs)) or 'no tests'}"
        )
    picked = tuple(s for s in own if "busbar" in names or f"busbar_{s}" in names)
    tests = tuple(t for t in tier.tests if t in names)
    retest = tuple(t for t in tier.retest if t in tests)
    return (
        replace(
            tier,
            tests=tests,
            retest=retest,
            retest_boots=tuple((t, n) for t, n in tier.retest_boots if t in retest),
            load_mode=tier.load_mode if picked else "",
            links=tier.links and "links" in names,
            firmware_reads="firmware_reads" in names,
        ),
        picked,
    )


STAGES = ("reset", "busbar", "links", "end", "eth")


def select_stages(tier: Tier, order: str) -> Tier:
    """*tier* cut down to the stages named in *order* (comma-separated; --stage-order): "reset", the tier's tests by
    name, "busbar", "links", "end" (post-test reset) and "eth". Unnamed stages do not run. A name that is neither a
    stage nor a test of the tier, or names out of run order, is a ValueError."""
    names = [n for n in order.replace(" ", "").split(",") if n]
    runs = (*(("firmware_reads",) if tier.firmware_reads else ()), *tier.tests)
    unknown = [n for n in names if n not in STAGES and n not in runs]
    if unknown:
        raise ValueError(f"--stage-order {order!r}: {', '.join(unknown)} is neither a stage nor a test of the tier")
    rank = {n: i for i, n in enumerate((STAGES[0], *runs, *STAGES[1:]))}  # the tests run after the resets
    if names != sorted(names, key=rank.get):
        raise ValueError(
            f"--stage-order {order!r}: the stages run in the order {','.join(sorted(names, key=rank.get))}"
        )
    tests = tuple(t for t in tier.tests if t in names)
    return replace(
        tier,
        resets=tier.resets if "reset" in names else (),
        eth_after_reset=tier.eth_after_reset and "reset" in names,
        tests=tests,
        firmware_reads="firmware_reads" in names,
        retest=tuple(t for t in tier.retest if t in tests),
        post_test_resets=(tier.post_test_resets or RESET_FLAGS) if "end" in names else (),
        eth_status="eth" in names,
        eth_summary=tier.eth_summary and "eth" in names,
        load_mode=tier.load_mode if "busbar" in names else "",
        links=tier.links and "links" in names,
    )


def _validate() -> None:
    problems = []
    for name, tier in TIERS.items():
        problems += [f"{name}: unknown reset flag {f!r}" for f in tier.resets if f not in RESET_FLAGS]
        problems += [
            f"{name}: unknown post-test reset flag {f!r}" for f in tier.post_test_resets if f not in RESET_FLAGS
        ]
        problems += [
            f"{name}: unknown test {t!r}"
            for t in tier.tests
            if t not in {**TESTS, **BENCHES, **PYTESTS, **DIDT_RUNNERS}
        ]
        didt = tuple(t for t in tier.tests if t in DIDT_RUNNERS)
        if didt and tier.tests[-len(didt) :] != didt:
            problems.append(f"{name}: the DIDT runner follows the other device tests")
        problems += [f"{name}: retest {t!r} is not in its tests" for t in tier.retest if t not in tier.tests]
        problems += [
            f"{name}: retest_boots {t!r} is not in its retest" for t, _ in tier.retest_boots if t not in tier.retest
        ]
        problems += [f"{name}: retest_boots {t!r} needs at least 2 boots" for t, n in tier.retest_boots if n < 2]
        if tier.retest_reset not in RESET_FLAGS:
            problems.append(f"{name}: unknown retest reset flag {tier.retest_reset!r}")
        problems += [f"{name}: unknown triage tool {t!r}" for t in tier.triage if t not in TRIAGE_TOOLS]
        if tier.eth_summary and not tier.eth_status:
            problems.append(f"{name}: eth_summary needs eth_status")
        if tier.load_mode not in ("", *BUSBAR_STEPS):
            problems.append(f"{name}: unknown load_mode {tier.load_mode!r}")
    problems += [
        f"{old}: alias for unknown tier {new!r}" for old, new in DEPRECATED_TIER_ALIASES.items() if new not in TIERS
    ]
    if problems:
        raise ValueError("tiers.py: " + "; ".join(problems))


def smoke_cut(tier: Tier) -> Tier:
    """*tier* as a smoke run takes it: its first pre-test reset only (every reset the tier lists is the same
    tt-smi call, so the tier's three glx_resets and the retest reset repeat one code path), and no retest. The tests,
    the bus-bar stage, the links stage and the post-test reset stay."""
    return replace(tier, resets=tier.resets[:1], retest=())


STAGE_CONFIG_KEYS = (
    "busbar_steps",
    "busbar_parts",
    "pair_s",
    "sweep_s",
    "cable_layouts",
    "end_delay_s",
    "end_dbi_wall_s",
    "end_noc_wall_s",
    "known_dropped_tray",
    "i2c_lock",
    "start_clear_faults",
    "ipmitool",
    "site_data",
    "brick_mux",
    "cpld_dump",
    "galaxy_dir",
    "smoke",
)


def _cable_layouts_ok(v) -> bool:
    """cable_layouts: a list of {"name": str, "cables": {port: [[tray, tray], ...]}, optional "ring": [port, ...], optional
    "confirmed": bool, optional "family": {port: [[tray, tray], ...]} of ports 1-6}."""
    pair = lambda p: isinstance(p, list) and len(p) == 2 and all(t in (1, 2, 3, 4) for t in p)  # noqa: E731
    cabled = lambda c, ports: isinstance(c, dict) and all(  # noqa: E731
        isinstance(p, str) and p.isdigit() and int(p) in ports and isinstance(ps, list) and all(map(pair, ps))
        for p, ps in c.items()
    )
    return isinstance(v, list) and all(
        isinstance(x, dict)
        and isinstance(x.get("name"), str)
        and cabled(x.get("cables"), CABLE_PORTS)
        and cabled(x.get("family", {}), FAMILY_PORTS)
        and isinstance(x.get("ring", []), list)
        and all(r in CABLE_PORTS for r in x.get("ring", []))
        and isinstance(x.get("confirmed", True), bool)
        for x in v
    )


def stage_config(text: str) -> dict:
    """--stage-config's JSON object: a caller's knobs as data, each key optional (HEALTH_CHECK.md, "Stage config").
    busbar_steps (a list of Step fields) replaces the tier's bus-bar steps; busbar_parts ("smoke", "plain" or "full",
    or an object of that "mode" and parts_plan()'s PART_KNOBS) replaces them with parts_plan() of that mode; galaxy_dir
    (a directory) holds the part programs in place of galaxy/, for a caller that keeps its own copies. smoke (true or
    false; true whenever busbar_parts' mode is "smoke") is the smoke knob: run_diag then takes the tier through
    smoke_cut(), caps each bus-bar quiet at SMOKE_S, and runs the links stage's tests for their first round only.
    A key or value it does not know is a ValueError, so a typo stops the run before any stage."""
    cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError("--stage-config: not a JSON object")
    bad = [k for k in cfg if k not in STAGE_CONFIG_KEYS]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0  # noqa: E731
    gdir = cfg.get("galaxy_dir")
    if gdir is not None:
        if isinstance(gdir, str) and all((Path(gdir) / f).is_file() for f in READBACKS):
            # absolute: the parts and the readbacks run from here
            gdir = cfg["galaxy_dir"] = str(Path(gdir).resolve())
        else:
            bad.append(f"galaxy_dir (a directory of the part programs, with {', '.join(READBACKS)})")
            gdir = None
    if "busbar_steps" in cfg:
        if not cfg["busbar_steps"] or not isinstance(cfg["busbar_steps"], list):
            raise ValueError("--stage-config busbar_steps: not a non-empty list of steps")
        try:
            cfg["busbar_steps"] = tuple(Step(**{**d, "argv": tuple(d.get("argv", ()))}) for d in cfg["busbar_steps"])
        except (TypeError, AttributeError) as e:
            raise ValueError(f"--stage-config busbar_steps: {e}") from None
        names = [st.name for st in cfg["busbar_steps"]]
        for st in cfg["busbar_steps"]:
            if not (isinstance(st.name, str) and isinstance(st.load, str) and (st.load in LOADS or hook_load(st.load))):
                bad.append(f"busbar_steps name/load {st[:3]!r}")
            if (st.load == "part") != bool(st.argv) or not part_ok(st.argv, gdir):
                bad.append(f"busbar_steps {st.name} argv (a galaxy_dir program and its args, for the part load only)")
            if not (num(st.quiet_s) and num(st.load_s)):
                bad.append(f"busbar_steps {st.name} times (numbers >= 0)")
            env = st.env or {}
            if not (isinstance(env, dict) and all(isinstance(x, str) for kv in env.items() for x in kv)):
                bad.append(f"busbar_steps {st.name} env (str to str)")
        bad += [f"busbar_steps names repeat: {names}"] if len(set(map(str, names))) < len(names) else []
    if "busbar_parts" in cfg:
        bp = cfg.pop("busbar_parts")
        mode, knobs = (bp, {}) if isinstance(bp, str) else (bp.get("mode"), bp) if isinstance(bp, dict) else (None, {})
        if mode == "smoke":
            cfg.setdefault("smoke", True)
        if "busbar_steps" in cfg or not isinstance(mode, str) or mode not in BUSBAR_STEPS:
            bad.append(
                f"busbar_parts (one of {', '.join(BUSBAR_STEPS)}, or an object of its mode and knobs; not with busbar_steps)"
            )
        else:
            try:
                cfg["busbar_steps"] = parts_plan(mode, **{k: v for k, v in knobs.items() if k != "mode"})
                steps = cfg["busbar_steps"]
                bad += [
                    f"busbar_parts {st.name}: {st.argv[0]} not in galaxy_dir"
                    for st in steps
                    if not part_ok(st.argv, gdir)
                ]
                if "shape" in knobs and not (Path(gdir or GALAXY_DIR) / "drop_shapes.py").is_file():
                    bad.append(
                        "busbar_parts shape (a galaxy_dir whose chunk_load.py runs --shape, with drop_shapes.py)"
                    )
            except ValueError as e:
                bad.append(f"busbar_parts {e}")
    bad += [] if cfg.get("known_dropped_tray") in (None, 1, 2, 3, 4) else ["known_dropped_tray (1-4)"]
    for k in ("pair_s", "sweep_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if _cable_layouts_ok(cfg.get("cable_layouts", [])) else ["cable_layouts (HEALTH_CHECK.md)"]
    bad += [] if num(cfg.get("end_delay_s", 0)) else ["end_delay_s (a number >= 0)"]
    for k in ("end_dbi_wall_s", "end_noc_wall_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if isinstance(cfg.get("i2c_lock", ""), str) else ["i2c_lock (a path)"]
    bad += [] if isinstance(cfg.get("start_clear_faults", False), bool) else ["start_clear_faults (true or false)"]
    bad += [] if isinstance(cfg.get("ipmitool", ""), str) else ["ipmitool (a command)"]
    bad += [] if isinstance(cfg.get("site_data", ""), str) else ["site_data (a path)"]
    bad += [] if isinstance(cfg.get("smoke", False), bool) else ["smoke (true or false)"]
    bad += [] if isinstance(cfg.get("brick_mux", False), bool) else ["brick_mux (true or false)"]
    bad += [] if isinstance(cfg.get("cpld_dump", ""), str) else ["cpld_dump (a path)"]
    if bad:
        raise ValueError(f"--stage-config: {'; '.join(map(str, bad))}")
    return cfg


_validate()
