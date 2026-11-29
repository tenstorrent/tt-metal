# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What each health-check tier runs. The one file to edit to add a tier, or to
add, move or drop a step in one.

The phases always run in the same order, fixed in diag_runner.run_diag():

    snapshot -> resets -> tests -> retest -> busbar -> pcie_aer -> post_test_resets -> tray_power -> triage -> eth_status -> qsfp_tests -> sys_triage

The order is load-bearing (the triage probes, the ETH status read, the QSFP
collector and sys-triage all open every chip, so they must not overlap the tests,
and must come after a discrete reset; see the comments on each field below), so a tier does not
reorder phases. It only picks what each one does. A phase a tier leaves empty is
still in the report, as a SKIP that names the tier — except retest and
post_test_resets, whose phases are left out of the report when there is nothing
to run.

Where the steps a tier can name are defined:

    resets, post_test_resets,
    retest_reset              tt-smi flags: "-glx_reset"
    tests, retest             TESTS (gtest), BENCHES (mem_bench) and PYTESTS (pytest) in diag/device_tests.py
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
from dataclasses import dataclass, replace
from typing import NamedTuple

from diag.busbar import LOADS, hook_load, part_ok
from diag.device_tests import BENCHES, PYTESTS, TESTS
from diag.resets import RESET_FLAGS
from diag.triage import TRIAGE_TOOLS


@dataclass(frozen=True)
class Tier:
    # Pre-test reset loop, in order. Each reset is followed by a rescan, a chip recount and a revalidated snapshot.
    resets: tuple[str, ...] = ()

    # Device tests, in order: names from TESTS / BENCHES / PYTESTS.
    tests: tuple[str, ...] = ()

    # Rerun after retest_reset + snapshot: the GDDR ACT alias is boot-dependent,
    # and a DRAM or ETH fault that only shows from a fresh reset shows here.
    # -glx_reset matches the deployment runner's per-iteration reset.
    retest: tuple[str, ...] = ()
    retest_reset: str = "-glx_reset"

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

    # Diff each chip's and its root port's PCIe AER counters across the run.
    aer_diff: bool = False

    # The bus-bar stage (diag/busbar.py), BUSBAR_STEPS[load_mode], after the tests; "" runs none.
    load_mode: str = ""

    # The links stage (diag/links.py): the 2-chip all-gather of each linked pair, and the sweep after a link fault.
    links: bool = False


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


def parts_plan(mode: str) -> tuple[Step, ...]:
    """The bus-bar parts of the galaxy/ programs for *mode* (a key of BUSBAR_STEPS): qb (clock-checked quiet and burst
    cycles), mix (the chunked CCL, heavy, matmul, SFPU, DRAM and PCIe load with the walls after its chunks), step (one
    burst, its numeric read after it), heavy (DIDT ops, each output checked) and code (a code readback, no load)."""
    if mode not in BUSBAR_STEPS:
        raise ValueError(f"unknown mode {mode!r}; expected one of: {', '.join(BUSBAR_STEPS)}")
    full = mode == "full"

    def s(plain: int, full_s: int | None = None) -> int:
        return min(SMOKE_S, plain) if mode == "smoke" else full_s if full and full_s is not None else plain

    qq, qb, gap, qn = s(60), s(30), s(10), 2
    chunks = (s(60), s(120), s(180), s(240, 60 * 25))
    dbi, l1, noc, rf, rw = s(10, 120), s(12, 60), s(5, 100), s(3, 15), s(35)
    sq, sb, hv = s(10), s(90), s(90, 750)
    xs, code = min(s(10, 750), hv), {"smoke": 1, "plain": 5, "full": 60}[mode]
    burst = (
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
    rows = ("--gap-s", str(gap), "--rows", "{out}/rows.jsonl", "--beat", "{out}/beat")

    def load(parts: str) -> tuple[str, ...]:
        n = ("--heavy-n", "16", "--heavy-pcie-mb", "16", "--pcie-every", "1")
        return ("--parts", parts, "--cqs", "2", *n, *burst)

    def ub0(q: int, b: int, *extra: str) -> tuple[str, ...]:
        quiet = ("--wait-quiet-min", "0", "--idle-s", str(q), "--burst-s", str(b))
        out = ("--result", "{out}/result.json", "--telem", "{out}/telem.csv")
        return ("ub0_repro.py", "--load", "ub0", *burst, *extra, *quiet, *out)

    mins = ",".join(f"{c / 60:g}" for c in chunks)
    mix = ("chunk_load.py", "--chunk-min", mins, *load("heavy,h3,mm,sfpu,dram,pcie"), "--heavy-check-each", "1")
    mix += ("--heavy-cols-rotate", "512,511", "--rw-after", "1", "--rw-s", str(s(15)), "--rw-wall-s", str(rw))
    mix += ("--dbi-wall-s", str(dbi), "--l1-wall-s", str(l1), *(("--l1-full",) if full else ()))
    mix += ("--noc-wall-s", str(noc), "--rf-wall-s", str(rf), *rows)
    heavy = ("chunk_load.py", "--chunk-min", f"{hv / 60:g}", *load("heavy"), "--heavy", DIDT_OPS, "--sfpu-par", "0")
    heavy += ("--heavy-check-each", "1", "--sfpu-vote", "1", "--heavy-x", DIDT_X_OPS, "--heavy-x-s", str(xs), *rows)
    codes = ("exalens_probe.py", "--code", "--budget-s", str(code), "--scope", mode)
    codes += ("--cursor-file", "{out}/cursor", "--out", "{out}/result.json")
    q = 1 if mode == "smoke" else 10
    return (
        Step("qb", q, "part", qn * (qq + qb), argv=ub0(qq, qb, "--numeric-every", "-1", "--cycles", str(qn))),
        Step("mix", q, "part", sum(chunks) + gap * len(chunks) + rw + dbi + l1 + noc + rf, argv=mix),
        Step("step", q, "part", sq + sb, argv=ub0(sq, sb, "--numeric-every", "500")),
        Step("heavy", q, "part", hv + gap, argv=heavy),
        Step("code", q, "part", code + 25, argv=codes),
    )


_WEEKLY = Tier(
    resets=("-glx_reset", "-glx_reset", "-glx_reset"),
    tests=(
        "gddr_full",
        "gddr_act_c3",
        "eth_link_up",
        "eth_bandwidth",
        "eth_data_integrity",
        "noc_integrity",
        "pcie_read",
        "pcie_write",
        "didt_matmul_galaxy",
    ),
    retest=("gddr_full", "gddr_act_c3", "eth_link_up", "eth_bandwidth", "eth_data_integrity"),
    eth_after_reset=True,
    post_test_resets=("-glx_reset",),
    triage=("host_side", "device_side"),
    qsfp_tests=True,
    aer_diff=True,
    load_mode="plain",
    links=True,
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
    ),
    # The scheduled run.
    "daily": Tier(
        resets=("-glx_reset", "-glx_reset"),
        tests=("gddr_fast", "eth_link_up", "eth_bandwidth", "pcie_read", "pcie_write"),
        eth_after_reset=True,
        post_test_resets=("-glx_reset",),
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        load_mode="smoke",
        links=True,
    ),
    # daily, with every test and the full GDDR pattern set.
    "weekly": _WEEKLY,
    # weekly with gddr_act_all (superset of gddr_act_c3) + sys-triage, for a unit
    # with an issue: its logs go straight on the DIIM ticket.
    "full": replace(
        _WEEKLY,
        tests=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.tests),
        retest=tuple("gddr_act_all" if t == "gddr_act_c3" else t for t in _WEEKLY.retest),
        sys_triage=True,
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
    ),
    # Data collection after a BMC reboot. The same steps as pre_bmc_reboot for
    # now, as its own entry so the two can change independently.
    "post_bmc_reboot": Tier(
        triage=("host_side", "device_side"),
        qsfp_tests=True,
        sys_triage=True,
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
    unknown = [n for n in names if n not in STAGES and n not in tier.tests]
    if unknown:
        raise ValueError(f"--stage-order {order!r}: {', '.join(unknown)} is neither a stage nor a test of the tier")
    rank = {n: i for i, n in enumerate((STAGES[0], *tier.tests, *STAGES[1:]))}  # the tests run after the resets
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
        problems += [f"{name}: unknown test {t!r}" for t in tier.tests if t not in {**TESTS, **BENCHES, **PYTESTS}]
        problems += [f"{name}: retest {t!r} is not in its tests" for t in tier.retest if t not in tier.tests]
        if tier.retest_reset not in RESET_FLAGS:
            problems.append(f"{name}: unknown retest reset flag {tier.retest_reset!r}")
        problems += [f"{name}: unknown triage tool {t!r}" for t in tier.triage if t not in TRIAGE_TOOLS]
        if tier.eth_summary and not tier.eth_status:
            problems.append(f"{name}: eth_summary needs eth_status")
        if tier.load_mode and tier.load_mode not in BUSBAR_STEPS:
            problems.append(f"{name}: unknown load_mode {tier.load_mode!r}")
    problems += [
        f"{old}: alias for unknown tier {new!r}" for old, new in DEPRECATED_TIER_ALIASES.items() if new not in TIERS
    ]
    if problems:
        raise ValueError("tiers.py: " + "; ".join(problems))


STAGE_CONFIG_KEYS = (
    "busbar_steps",
    "busbar_parts",
    "pair_s",
    "sweep_s",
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
)


def stage_config(text: str) -> dict:
    """--stage-config's JSON object: a caller's knobs as data, each key optional (HEALTH_CHECK.md, "Stage config").
    busbar_steps (a list of Step fields) replaces the tier's bus-bar steps; busbar_parts ("smoke", "plain" or "full")
    replaces them with parts_plan() of that mode. A key or value it does not know is a
    ValueError, so a typo stops the run before any stage."""
    cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError("--stage-config: not a JSON object")
    bad = [k for k in cfg if k not in STAGE_CONFIG_KEYS]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0  # noqa: E731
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
            if (st.load == "part") != bool(st.argv) or not part_ok(st.argv):
                bad.append(f"busbar_steps {st.name} argv (a galaxy/ program and its args, for the part load only)")
            if not (num(st.quiet_s) and num(st.load_s)):
                bad.append(f"busbar_steps {st.name} times (numbers >= 0)")
            env = st.env or {}
            if not (isinstance(env, dict) and all(isinstance(x, str) for kv in env.items() for x in kv)):
                bad.append(f"busbar_steps {st.name} env (str to str)")
        bad += [f"busbar_steps names repeat: {names}"] if len(set(map(str, names))) < len(names) else []
    if "busbar_parts" in cfg:
        if "busbar_steps" in cfg or not isinstance(cfg["busbar_parts"], str) or cfg["busbar_parts"] not in BUSBAR_STEPS:
            bad.append(f"busbar_parts (one of {', '.join(BUSBAR_STEPS)}, and not with busbar_steps)")
        else:
            cfg["busbar_steps"] = parts_plan(cfg.pop("busbar_parts"))
    bad += [] if cfg.get("known_dropped_tray") in (None, 1, 2, 3, 4) else ["known_dropped_tray (1-4)"]
    for k in ("pair_s", "sweep_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if num(cfg.get("end_delay_s", 0)) else ["end_delay_s (a number >= 0)"]
    for k in ("end_dbi_wall_s", "end_noc_wall_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if isinstance(cfg.get("i2c_lock", ""), str) else ["i2c_lock (a path)"]
    bad += [] if isinstance(cfg.get("start_clear_faults", False), bool) else ["start_clear_faults (true or false)"]
    bad += [] if isinstance(cfg.get("ipmitool", ""), str) else ["ipmitool (a command)"]
    bad += [] if isinstance(cfg.get("site_data", ""), str) else ["site_data (a path)"]
    bad += [] if isinstance(cfg.get("brick_mux", False), bool) else ["brick_mux (true or false)"]
    bad += [] if isinstance(cfg.get("cpld_dump", ""), str) else ["cpld_dump (a path)"]
    if bad:
        raise ValueError(f"--stage-config: {'; '.join(map(str, bad))}")
    return cfg


_validate()
