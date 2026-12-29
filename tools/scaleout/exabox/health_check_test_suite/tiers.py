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
    load_mode                 BUSBAR_STEPS in diag/busbar_plan.py
    triage                    TRIAGE_TOOLS in diag/triage.py

A name that isn't defined there fails at import, so a typo stops
`diag_runner.py --help` (and the image's build-time smoke test) rather than a run.

Adding or renaming a tier also means updating, by hand, the tier lists in
run_diag.sh (its case statement and --help), run_diag_docker.sh (both case
statements, the sys-triage tier check and --help) and run_health_check.py's
--tier choices (less MANUAL_ONLY_TIERS), plus the tier table in HEALTH_CHECK.md.
tools/scaleout/exabox/tests/test_diag_tiers.py fails until they agree with
TIERS.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from diag.busbar_plan import BUSBAR_STEPS
from diag.device_tests import BENCHES, DIDT_RUNNERS, PYTESTS, TESTS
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

    # The bus-bar stage (diag/busbar.py): the steps BUSBAR_STEPS[load_mode] (diag/busbar_plan.py), after the tests;
    # "" runs none.
    load_mode: str = ""

    # The links stage (diag/links.py): the 2-chip all-gather of each linked pair, and the sweep after a link fault.
    links: bool = False

    # Dump the ETH base firmware's state on every ETH core (diag/erisc_debug.py):
    # FW sections against the release ELF, the ERISC0 top frame, the boot
    # postcodes. Read-only, and last, so it records the state every earlier step
    # left, whether or not they passed.
    erisc_debug: bool = False

    # Ethernet links each chip must have up in the ETH tests (ETH_TEST_EXPECTED_LINKS); None leaves them uncounted.
    # --eth-expected-links, then a count the caller exported, override it.
    eth_expected_links: int | None = None

    # FAIL a gtest step with any skipped testcase, as the deployment test does. Otherwise only a step where nothing
    # ran FAILs.
    skipped_fails: bool = False

    # Any FAIL on the first boot (its pre-test resets or tests) ends the boots: no retest round runs, as the deployment
    # test stops at its first failing iteration. Otherwise the tests that passed still rerun. A failing round ends them
    # either way.
    stop_at_failure: bool = False

    # Run the DIDT runner once after the last boot (its own didt phase, after the retest rounds), whatever the boots
    # found, as the deployment test ran it after all its iterations. Otherwise it runs last on the first boot.
    didt_last: bool = False

    # A test that could not run (a setup error: a missing binary, a DIDT step that does not collect) fails the run and,
    # with stop_at_failure, ends the boots: a qualification must run every test. The check stays a setup error, not a
    # fault of the unit. Intended skips (--skip-reset, --skip-tests) are not setup errors. Otherwise it is a WARN.
    incomplete_fails: bool = False


_WEEKLY = Tier(
    resets=("-glx_reset", "-glx_reset", "-glx_reset"),
    tests=(
        "gddr_full",
        "gddr_retention",
        "gddr_act_c3",
        "eth_link_up",
        "eth_bandwidth",
        "eth_data_integrity",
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

# The deployment test's per-iteration tests, in its order; each runs on every boot of an install run.
_INSTALL_BOOT_TESTS = (
    "gddr_full",
    "gddr_retention",
    "gddr_act_c3",
    "eth_link_up",
    "eth_bandwidth",
    "pcie_read_all",
    "pcie_write_all",
)
INSTALL_BOOTS = 5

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
    # The deployment qualification, run by hand: it replaces tests/tt_metal/tt_metal/deployment/test_runner.sh, now a
    # shim onto it. Tests only: no load, links, post-test reset, triage, ETH status, QSFP, firmware, AER or ERISC debug
    # steps. Every per-boot test runs on INSTALL_BOOTS boots (the first run, then a retest round per boot, each after
    # -glx_reset and a snapshot); a failure ends the rounds. DIDT runs once, after the last boot (didt_last), as the
    # deployment test ran it, and resets before each of its attempts; its install config carries the NOC data
    # integrity screens (nd:noc-from-*, tools/diagnostics/noc_integrity), which replaced the deployment C++ NOC test.
    # PCIe is measured on every MMIO chip, and every chip must have its 10 ETH links up.
    "install": Tier(
        resets=("-glx_reset",),
        tests=(*_INSTALL_BOOT_TESTS, "didt_runner_install"),
        retest=_INSTALL_BOOT_TESTS,
        retest_boots=tuple((t, INSTALL_BOOTS) for t in _INSTALL_BOOT_TESTS),
        eth_expected_links=10,
        skipped_fails=True,
        stop_at_failure=True,
        didt_last=True,
        incomplete_fails=True,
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

# Tiers the fleet harness (run_health_check.py) does not offer: run by hand with run_diag.sh.
MANUAL_ONLY_TIERS = frozenset({"install"})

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
        if tier.didt_last and not didt:
            problems.append(f"{name}: didt_last needs a DIDT runner in its tests")
        problems += [f"{name}: DIDT runner {t!r} is in its retest" for t in tier.retest if t in DIDT_RUNNERS]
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
        if tier.eth_expected_links is not None and tier.eth_expected_links < 0:
            problems.append(f"{name}: eth_expected_links {tier.eth_expected_links} is negative")
    problems += [
        f"{old}: alias for unknown tier {new!r}" for old, new in DEPRECATED_TIER_ALIASES.items() if new not in TIERS
    ]
    problems += [f"{t}: manual-only tier is not in TIERS" for t in MANUAL_ONLY_TIERS if t not in TIERS]
    if problems:
        raise ValueError("tiers.py: " + "; ".join(problems))


def smoke_cut(tier: Tier) -> Tier:
    """*tier* as a smoke run takes it: its first pre-test reset only (every reset the tier lists is the same
    tt-smi call, so the tier's three glx_resets and the retest reset repeat one code path), and no retest. The tests,
    the bus-bar stage, the links stage and the post-test reset stay."""
    return replace(tier, resets=tier.resets[:1], retest=())


_validate()
