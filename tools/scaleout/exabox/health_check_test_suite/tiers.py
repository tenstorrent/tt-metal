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
from pathlib import Path
from dataclasses import dataclass, replace
from typing import NamedTuple

from diag.busbar import GALAXY_DIR, LOADS, hook_load, part_ok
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


# The bus-bar load. Weekly and full run all of it: two DIDT bursts, max-util chunks of growing length (their output
# hashes voted across chips), a DIDT step, the CCL mix, the PCIe bandwidth reads, then the galaxy/ programs (parts):
# qb (two quiet-then-burst cycles), mix (chunks of CCL, matmul, SFPU, DRAM and PCIe load, a math check on every chip
# in every chunk), step (a quiet then 8-step load bursts, a math check every 500 iterations) and heavy (DIDT ops,
# then extra ops). Daily runs the parts alone, with mix's chunks at 1, 2 and 3 min: that set holds every step that
# has caught a known fault (tests/test_diag_tiers.py's catch table). Each step starts from a quiet with every chip's
# AICLK at or under 800 MHz, the HSCs are read every 2 s through the stage, and the chips are recounted after each
# step. A caller's own loads come through its stage config: busbar_steps in place of these, busbar_extra after them.
SMOKE_S = 2
# A part runs through galaxy/part.py (its readbacks and FAIL lines), by its full path: a caller's galaxy_dir holds
# only the caller's own part programs.
PART_WRAPPER = (str(GALAXY_DIR / "part.py"), "--out", "{out}", "--")
DIDT_OPS = "16k_hifi2,16k_bf8_lofi"
DIDT_X_OPS = "16k_hifi4,16k_bfp4_lofi,16k_bf8_hifi2,16k_bfp4_hifi3,8k_fp32_hifi4,8k_int32_eltwise"
_BURST = (
    "--heavy",
    "lofi_all",
    "--burst-gap-ms",
    "50",
    "--burst-steps",
    "8",
    "--sfpu-par",
    "1",
    "--sfpu-act",
    "gelu:1",
)


def _max_util_chunks(*mins: int) -> tuple[Step, ...]:
    return tuple(Step(f"chunk{m}m", 10, "max_util", 60 * m) for m in mins)


def _loads(mode: str) -> tuple[Step, ...]:
    """The metal loads of *mode* (weekly, full or smoke): bursts, max-util chunks, the DIDT step, ccl and pcie_bw."""
    bursts = (Step("burst1", 60, "didt", 30), Step("burst2", 60, "didt", 30))
    tail = (Step("step", 10, "didt", 90), Step("ccl", 10, "allgather", 120), Step("pcie_bw", 10, "pcie_bw", 0))
    if mode == "smoke":
        return tuple(Step(s.name, 1, s.load, 5 if s.load_s else 0) for s in (*bursts, *_max_util_chunks(1), *tail))
    if mode == "full":
        long = (Step("chunk25m", 60, "max_util", 1500), Step("chunk1m_after", 60, "max_util", 60))
        return (*bursts, *_max_util_chunks(1, 2, 3), *long, *tail)
    return (*bursts, *_max_util_chunks(1, 2, 3, 4), *tail)


def _parts(mode: str, chunks_s: tuple[int, ...]) -> tuple[Step, ...]:
    """The galaxy/ program steps of *mode*: qb, mix (its chunks *chunks_s* long), step and heavy. Smoke runs each
    for SMOKE_S; full runs heavy and its extra ops 750 s each."""
    s = (
        lambda plain, full=None: min(SMOKE_S, plain) if mode == "smoke" else full if mode == "full" and full else plain
    )  # noqa: E731
    qq, qb, gap, sq, sb, hv = s(60), s(30), s(10), s(10), s(90), s(90, 750)
    xs, q = min(s(10, 750), hv), 1 if mode == "smoke" else 10
    chunks = tuple(s(c) for c in chunks_s)
    rows = ("--gap-s", str(gap), "--rows", "{out}/rows.jsonl", "--beat", "{out}/beat")

    def load(parts: str) -> tuple[str, ...]:
        n = ("--heavy-n", "16", "--heavy-pcie-mb", "16", "--pcie-every", "1")
        return ("--parts", parts, "--cqs", "2", *n, *_BURST, *(("--calib-reps", "1") if mode == "smoke" else ()))

    def ub0(idle: int, burst: int, *extra: str) -> tuple[str, ...]:
        quiet = ("--idle-s", str(idle), "--burst-s", str(burst))
        return (
            "ub0_repro.py",
            *_BURST,
            *extra,
            *quiet,
            "--result",
            "{out}/result.json",
            "--telem",
            "{out}/telem.csv",
        )

    mins = ",".join(f"{c / 60:g}" for c in chunks)
    mix = ("chunk_load.py", "--chunk-min", mins, *load("heavy,h3,mm,sfpu,dram,pcie"), "--heavy-check-each", "1")
    mix += ("--heavy-cols-rotate", "512,511", *rows)
    heavy = ("chunk_load.py", "--chunk-min", f"{hv / 60:g}", *load("heavy"), "--heavy", DIDT_OPS, "--sfpu-par", "0")
    heavy += ("--heavy-check-each", "1", "--sfpu-vote", "1", "--heavy-x", DIDT_X_OPS, "--heavy-x-s", str(xs), *rows)
    steps = (
        Step("part_qb", q, "part", 2 * (qq + qb), argv=ub0(qq, qb, "--numeric-every", "-1", "--cycles", "2")),
        Step("part_mix", q, "part", sum(chunks) + gap * len(chunks), argv=mix),
        Step("part_step", q, "part", sq + sb, argv=ub0(sq, sb, "--numeric-every", "500")),
        Step("part_heavy", q, "part", hv + xs + gap, argv=heavy),
    )
    return tuple(st._replace(argv=(*PART_WRAPPER, *st.argv)) for st in steps)


BUSBAR_STEPS: dict[str, tuple[Step, ...]] = {
    "smoke": (*_loads("smoke"), *_parts("smoke", (60,))),
    "daily": _parts("daily", (60, 120, 180)),
    "weekly": (*_loads("weekly"), *_parts("weekly", (60, 120, 180, 240))),
    "full": (*_loads("full"), *_parts("full", (60, 120, 180, 1500))),
}


def busbar_plan(load_mode: str, cfg: dict, smoke: bool) -> tuple[Step, ...]:
    """The bus-bar steps a run takes: the stage config's busbar_steps, else BUSBAR_STEPS of its load_mode, else of the
    tier's (of "smoke" in a smoke run), then the stage config's busbar_extra."""
    mode = "smoke" if smoke else cfg.get("load_mode", load_mode)
    return (*(cfg.get("busbar_steps") or BUSBAR_STEPS[mode]), *cfg.get("busbar_extra", ()))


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
    load_mode="weekly",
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
        aer_diff=True,
        load_mode="daily",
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
    "busbar_extra",
    "load_mode",
    "pair_s",
    "sweep_s",
    "cable_layouts",
    "end_delay_s",
    "end_dbi_wall_s",
    "end_noc_wall_s",
    "known_dropped_tray",
    "i2c_lock",
    "start_clear_faults",
    "hang_guard",
    "cpld_dump",
    "ipmitool",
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


def _busbar_steps(cfg: dict, key: str, gdir, num) -> list[str]:
    """Stage config *key* (busbar_steps or busbar_extra) as Steps in place; what is wrong with them."""
    if not cfg[key] or not isinstance(cfg[key], list):
        raise ValueError(f"--stage-config {key}: not a non-empty list of steps")
    try:
        cfg[key] = tuple(Step(**{**d, "argv": tuple(d.get("argv", ()))}) for d in cfg[key])
    except (TypeError, AttributeError) as e:
        raise ValueError(f"--stage-config {key}: {e}") from None
    bad = []
    for st in cfg[key]:
        if not (isinstance(st.name, str) and isinstance(st.load, str) and (st.load in LOADS or hook_load(st.load))):
            bad.append(f"{key} name/load {st[:3]!r}")
        if (st.load == "part") != bool(st.argv) or not part_ok(st.argv, gdir):
            bad.append(f"{key} {st.name} argv (a galaxy_dir program and its args, for the part load only)")
        if not (num(st.quiet_s) and num(st.load_s)):
            bad.append(f"{key} {st.name} times (numbers >= 0)")
        env = st.env or {}
        if not (isinstance(env, dict) and all(isinstance(x, str) for kv in env.items() for x in kv)):
            bad.append(f"{key} {st.name} env (str to str)")
    return bad


def stage_config(text: str) -> dict:
    """--stage-config's JSON object: a caller's knobs as data, each key optional (HEALTH_CHECK.md, "Stage config").
    busbar_steps (a list of Step fields) replaces the tier's bus-bar steps; a step of load "part" runs its argv, a
    program in galaxy_dir and its args; galaxy_dir (a directory) holds the caller's part programs in place of galaxy/.
    busbar_extra (the same fields) adds steps after the tier's own, or after busbar_steps.
    load_mode (a key of BUSBAR_STEPS) runs the bus-bar steps of that length in place of the tier's own.
    smoke (true or false) is the smoke knob: run_diag then takes the tier through
    smoke_cut(), caps each bus-bar quiet at SMOKE_S, and runs the links stage's tests for their first round only.
    A key or value it does not know is a ValueError, so a typo stops the run before any stage."""
    cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError("--stage-config: not a JSON object")
    bad = [k for k in cfg if k not in STAGE_CONFIG_KEYS]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0  # noqa: E731
    gdir = cfg.get("galaxy_dir")
    if gdir is not None:
        if isinstance(gdir, str) and Path(gdir).is_dir():  # absolute: the parts run from here
            gdir = cfg["galaxy_dir"] = str(Path(gdir).resolve())
        else:
            bad.append("galaxy_dir (a directory of the part programs)")
            gdir = None
    lm = cfg.get("load_mode", "smoke")
    bad += [] if isinstance(lm, str) and lm in BUSBAR_STEPS else [f"load_mode (one of {', '.join(BUSBAR_STEPS)})"]
    for key in ("busbar_steps", "busbar_extra"):
        if key in cfg:
            bad += _busbar_steps(cfg, key, gdir, num)
    for mode in BUSBAR_STEPS if not bad else ():  # full has names weekly lacks
        names = [str(st.name) for st in busbar_plan(mode, cfg, mode == "smoke")]
        if len(set(names)) < len(names):
            bad.append(f"busbar_steps/busbar_extra names repeat in {mode}: {names}")
            break
    bad += [] if cfg.get("known_dropped_tray") in (None, 1, 2, 3, 4) else ["known_dropped_tray (1-4)"]
    for k in ("pair_s", "sweep_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if _cable_layouts_ok(cfg.get("cable_layouts", [])) else ["cable_layouts (HEALTH_CHECK.md)"]
    bad += [] if num(cfg.get("end_delay_s", 0)) else ["end_delay_s (a number >= 0)"]
    for k in ("end_dbi_wall_s", "end_noc_wall_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if isinstance(cfg.get("i2c_lock", ""), str) else ["i2c_lock (a path)"]
    bad += [] if isinstance(cfg.get("start_clear_faults", False), bool) else ["start_clear_faults (true or false)"]
    bad += [] if isinstance(cfg.get("hang_guard", False), bool) else ["hang_guard (true or false)"]
    bad += [] if isinstance(cfg.get("cpld_dump", ""), str) else ["cpld_dump (a path)"]
    bad += [] if isinstance(cfg.get("ipmitool", ""), str) else ["ipmitool (a command)"]
    bad += [] if isinstance(cfg.get("smoke", False), bool) else ["smoke (true or false)"]
    if bad:
        raise ValueError(f"--stage-config: {'; '.join(map(str, bad))}")
    return cfg


_validate()
