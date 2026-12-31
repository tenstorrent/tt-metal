# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The bus-bar stage's plan: the steps each load_mode runs (BUSBAR_STEPS) and the galaxy/ programs' arguments.

tiers.py picks a load_mode per tier; diag/busbar.py runs the steps; this module says what they are.
"""
from __future__ import annotations

from typing import NamedTuple

from .busbar import GALAXY_DIR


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
# then extra ops), and two short checks of every core: l1_read (its whole L1, over and over, for ECC errors) and
# math_same (the same matmul on all of them). Daily runs the parts alone, with mix's chunks at 1, 2 and 3 min: that set
# holds every step that has caught a known fault (tests/test_diag_busbar_plan.py's catch table). Each step starts from a
# quiet with every chip's AICLK at or under 800 MHz, the HSCs are read every 2 s through the stage, and the chips are
# recounted after each step. A caller's own loads come through its stage config: busbar_steps in place of these,
# busbar_extra after them.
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
    """The galaxy/ program steps of *mode*: qb, mix (its chunks *chunks_s* long), step, heavy, l1_read and
    math_same. Smoke runs each for SMOKE_S; full runs heavy and its extra ops 750 s each, and math_same 60 s."""
    s = (
        lambda plain, full=None: min(SMOKE_S, plain) if mode == "smoke" else full if mode == "full" and full else plain
    )  # noqa: E731
    qq, qb, gap, sq, sb, hv = s(60), s(30), s(10), s(10), s(90), s(90, 750)
    l1, same = s(8), s(10, 60)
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

    def cores(prog: str, wall_s: int) -> tuple[str, ...]:
        return (prog, "--wall-s", str(wall_s), "--beat", "{out}/beat")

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
        Step("part_l1_read", q, "part", l1, argv=cores("l1_read.py", l1)),
        Step("part_math_same", q, "part", same, argv=cores("math_same.py", same)),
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
