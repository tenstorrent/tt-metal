# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused "started" handshake without a device: a model of back-to-back launches with random timing shows that the
global started count + call count never lets a write reach a core still in an earlier launch and never deadlocks, while
the same handshake on a program semaphore (re-initialised by each launch) can lose a raise; plus the header contract."""

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "ttnn" / "fused"
HEADER = ROOT / "kernels" / "started.h"


def simulate(cores: int, launches: int, seed: int, program_semaphore: bool) -> str:
    """Each core runs `launches` invocations of one program in order: raise every peer, begin + wait, write every peer
    (checked: the peer must already run this launch), finish once every peer's write arrived; then its next launch.
    Raises travel with random delay. Each step takes one random enabled action (deliver a raise, or advance a core).
    Returns "ok", "early write" or "deadlock" (no action enabled before everyone finished)."""

    rng = random.Random(seed)
    launch = [0] * cores
    stage = ["idle"] * cores
    started = [0] * cores  # the started count (global: survives launches, unless program_semaphore)
    calls = [0] * cores
    arrivals = [0] * cores  # program semaphore: reset when a launch starts (writes come only after the raise)
    pending = []  # raises in flight: target core

    def enabled(c):
        if stage[c] == "idle":
            return launch[c] < launches
        if stage[c] == "wait":
            return started[c] >= (calls[c] if not program_semaphore else 1) * (cores - 1)
        return arrivals[c] >= cores - 1

    while True:
        actions = [("deliver", i) for i in range(len(pending))] + [("core", c) for c in range(cores) if enabled(c)]
        if not actions:
            done = all(l == launches and s == "idle" for l, s in zip(launch, stage))
            return "ok" if done else "deadlock"
        kind, i = rng.choice(actions)
        if kind == "deliver":
            started[pending.pop(i)] += 1
            continue
        c = i
        if stage[c] == "idle":
            launch[c] += 1
            arrivals[c] = 0
            if program_semaphore:
                started[c] = 0  # the launch writes the semaphore's initial value, wiping early raises
            pending += [o for o in range(cores) if o != c]
            calls[c] += 1
            stage[c] = "wait"
        elif stage[c] == "wait":
            for o in range(cores):
                if o != c:
                    if launch[o] != launch[c]:
                        return "early write"
                    arrivals[o] += 1
            stage[c] = "collect"
        else:
            stage[c] = "idle"


def test_global_started_never_writes_early_or_deadlocks():
    for seed in range(300):
        assert simulate(cores=6, launches=8, seed=seed, program_semaphore=False) == "ok", seed


def test_program_semaphore_started_can_fail():
    outcomes = {simulate(cores=6, launches=8, seed=seed, program_semaphore=True) for seed in range(300)}
    assert outcomes != {"ok"}, "the model should show the program-semaphore form losing raises"


def test_header_contract():
    header = HEADER.read_text()
    assert "call * raisers" in header
    assert "noc_semaphore_inc(get_noc_addr(x, y, started_addr), 1)" in header
    begin = header[header.index("FORCE_INLINE uint32_t begin()") :]
    assert "*calls = call" in begin.split("}")[0]
