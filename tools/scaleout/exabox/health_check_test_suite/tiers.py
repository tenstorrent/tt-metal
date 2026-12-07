# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What each health-check tier runs. The one file to edit to add a tier, or to
add, move or drop a step in one.

The phases always run in the same order, fixed in diag_runner.run_diag():

    snapshot -> resets -> tests -> retest -> post_test_resets -> triage -> eth_status -> qsfp_tests -> sys_triage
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
    retest_reset              tt-smi flags: "-r" or "-glx_reset"
    tests, retest             TESTS (gtest), PYTESTS (pytest) and DIDT_RUNNERS (tests/didt/didt_runner.py)
                              in diag/device_tests.py; tests then LOAD_TESTS (the galaxy load) in diag/busbar.py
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

from dataclasses import dataclass, replace

from diag.busbar import LOAD_TESTS, MODES, STEPS
from diag.device_tests import DIDT_RUNNERS, PYTESTS, TESTS
from diag.resets import RESET_FLAGS
from diag.triage import TRIAGE_TOOLS


@dataclass(frozen=True)
class Tier:
    # Pre-test reset loop, in order. Per SYS-4365 the first reset is -r, then
    # stick to -glx_reset. Each is followed by a fresh snapshot, revalidated.
    resets: tuple[str, ...] = ()

    # Device tests, in order: names from TESTS / PYTESTS, then DIDT_RUNNERS, then
    # the galaxy load (LOAD_TESTS: the bus-bar steps, then the links test), which
    # runs last. The DIDT runner resets the galaxy before each of its attempts, so
    # it follows the gtests and pytests, which see the unit as the pre-test resets
    # left it.
    tests: tuple[str, ...] = ()

    # The galaxy load's length, one of busbar.MODES: smoke, plain or full. Set
    # exactly when the tests include the galaxy load.
    load_mode: str | None = None

    # Rerun after retest_reset + snapshot: the GDDR ACT alias is boot-dependent.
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

    # Print the ETH link summary at the end of the run (diag/eth_summary.py), for
    # the person at the console rather than the dashboard: a verdict, what is
    # broken and where, and the cabling found. Kept as logs/eth_status_summary.txt
    # too. Needs eth_status.
    eth_summary: bool = False

    # Collect a tt-bh-glx-cluster-debug ETH dump and check it. A minutes-long
    # ETH sweep; it sits in the same slot as triage, after the post-test reset.
    qsfp_tests: bool = False

    # Judge the new PCIe AER errors per chip over the whole run (diag/aer.py
    # AerWindow), from after the pre-test resets to the end, across each later
    # reset, in a pcie_aer phase of its own after the last one. Left out of the
    # report when there is no window to judge (a dry run).
    aer_diff: bool = False

    # Collect the syseng sys-triage bundle. It is the record of a unit's state
    # taken before the BMC power cycles it, and its vuart and scratch reads are
    # worth most on a unit that has not been reset since it misbehaved.
    sys_triage: bool = False

    # Dump the ETH base firmware's state on every ETH core (diag/erisc_debug.py):
    # FW sections against the release ELF, the ERISC0 top frame, the boot
    # postcodes. Read-only, and last, so it records the state every earlier step
    # left, whether or not they passed.
    erisc_debug: bool = False

    @property
    def galaxy_load(self) -> bool:
        """Whether the tests include the galaxy load, the only tests the bus-bar overrides set."""
        return any(t in LOAD_TESTS for t in self.tests)


_WEEKLY = Tier(
    resets=("-r", "-glx_reset", "-glx_reset"),
    tests=(
        "gddr_full",
        "gddr_retention",
        "gddr_act_c3",
        "eth_link_up",
        "eth_bandwidth",
        "fabric_all_gather_matmul_galaxy",
        "didt_runner_weekly",
        *LOAD_TESTS,
    ),
    load_mode="plain",
    retest=("gddr_act_c3", "gddr_retention"),
    # Each boot trains GDDR afresh. gddr_retention gets 5, 5.5 min of weekly on a
    # galaxy: ~42 s a run, and boots 3 to 5 each add a reset and a snapshot
    # (~1.4 min a round; the snapshot is slower when a link to another galaxy
    # can't finish training, see HEALTH_CHECK.md). gddr_act_c3 (~10 min) gets 2.
    retest_boots=(("gddr_retention", 5),),
    post_test_resets=("-glx_reset",),
    triage=("host_side", "device_side"),
    qsfp_tests=True,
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
    # The scheduled run. The DIDT runner's daily config, then the galaxy load at
    # smoke length: every bus-bar step, each cut to a few seconds, and the links
    # test.
    "daily": Tier(
        resets=("-r", "-glx_reset"),
        tests=("gddr_fast", "eth_link_up", "eth_bandwidth", "didt_runner_daily", *LOAD_TESTS),
        load_mode="smoke",
        post_test_resets=("-glx_reset",),
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        erisc_debug=True,
    ),
    # daily, with every test, the full GDDR pattern set, the DIDT runner's weekly
    # config and the galaxy load at plain length.
    "weekly": _WEEKLY,
    # weekly with gddr_act_all (superset of gddr_act_c3) and the galaxy load at
    # full length, plus the AER errors over the run, the ETH status read and the
    # sys-triage bundle: everything, for a unit with an issue, so the run's logs
    # can go straight on its DIIM ticket.
    "full": replace(
        _WEEKLY,
        tests=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.tests),
        retest=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.retest),
        load_mode="full",
        aer_diff=True,
        eth_status=True,
        sys_triage=True,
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


def select_tests(tier: Tier, only: str) -> tuple[Tier, tuple[str, ...]]:
    """*tier* cut down to the tests named in *only* (comma-separated; --tests), and the bus-bar steps to run.

    A name is one of the tier's tests or, when the tier runs the bus-bar test, one bus-bar step as its check is named
    (busbar_<step>, e.g. busbar_heavy); "busbar" is every step. The tier's order and load_mode stay, and its retest
    keeps only the tests picked. A name the tier does not run is a ValueError that lists what it does run."""
    names = [n for n in only.replace(" ", "").split(",") if n]
    steps = (*(f"busbar_{s}" for s in STEPS),) if "busbar" in tier.tests else ()
    bad = [n for n in names if n not in tier.tests and n not in steps]
    if bad or not names:
        raise ValueError(
            f"--tests {only!r}: {', '.join(bad) or 'no test named'} not in this tier; "
            f"it runs: {', '.join((*tier.tests, *steps)) or 'no tests'}"
        )
    picked = tuple(s for s in STEPS if "busbar" in names or f"busbar_{s}" in names)
    tests = tuple(t for t in tier.tests if t in names or (t == "busbar" and picked))
    retest = tuple(t for t in tier.retest if t in tests)
    boots = tuple((t, n) for t, n in tier.retest_boots if t in retest)
    return replace(tier, tests=tests, retest=retest, retest_boots=boots), picked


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
            if t not in TESTS and t not in PYTESTS and t not in DIDT_RUNNERS and t not in LOAD_TESTS
        ]
        device = tuple(t for t in tier.tests if t not in LOAD_TESTS)
        didt = tuple(t for t in device if t in DIDT_RUNNERS)
        if didt and device[-len(didt) :] != didt:
            problems.append(f"{name}: the DIDT runner follows the other device tests")
        load = tuple(t for t in tier.tests if t in LOAD_TESTS)
        if load and (tier.tests[-len(load) :] != load or load != tuple(t for t in LOAD_TESTS if t in load)):
            problems.append(f"{name}: the galaxy load runs last, in the order {', '.join(LOAD_TESTS)}")
        if load and tier.load_mode not in MODES:
            problems.append(f"{name}: the galaxy load needs a load_mode, one of {', '.join(MODES)}")
        if not load and tier.load_mode is not None:
            problems.append(f"{name}: load_mode without the galaxy load")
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
    problems += [
        f"{old}: alias for unknown tier {new!r}" for old, new in DEPRECATED_TIER_ALIASES.items() if new not in TIERS
    ]
    if problems:
        raise ValueError("tiers.py: " + "; ".join(problems))


_validate()
