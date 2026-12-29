# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 pipeline visits (tt/glm54/visits.md). Positions count layer executions, stages own physical blocks.

A chunk is admitted every ``interval`` rounds, and visit i of chunk c runs in round
``c * interval + starts[i]`` (``stream``). That order is fixed, so every host of a stage takes the
same steps from its own links, with no agreement between ranks.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import count, groupby
from typing import Iterator, Mapping

from models.demos.common.prefill.runners.pass_schedule import PassSchedule, RankSlice


@dataclass(frozen=True)
class Visit:
    stage: int
    start: int
    stop: int  # exclusive pass position
    seed: int | None = None  # global layer that produced inherited top-k
    gate_input: bool = False  # original pass input comes alongside hidden state

    @property
    def num_extras(self) -> int:
        """Segments that arrive beside the activation and the MTP ids."""
        return (self.seed is not None) + self.gate_input


@dataclass(frozen=True)
class VisitPlan:
    schedule: PassSchedule
    visits: tuple[Visit, ...]
    depth: int = 1  # retention lanes per owner
    interval: int = 0  # rounds between admissions
    starts: tuple[int, ...] = ()  # round of each visit relative to its chunk's admission
    host_return: bool = False  # the loop return goes through host memory instead of the fabric

    @property
    def num_stages(self) -> int:
        return 1 + max(v.stage for v in self.visits)

    @property
    def links(self) -> tuple[tuple[int, int], ...]:
        """Directed fabric links in order of first use."""
        return tuple(
            dict.fromkeys(
                (a.stage, b.stage)
                for i, (a, b) in enumerate(zip(self.visits, self.visits[1:]))
                if i + 1 != self.host_visit
            )
        )

    @property
    def host_visit(self) -> int | None:
        """The visit whose input arrives through host memory."""
        if not self.host_return:
            return None
        return next(i for i, (a, b) in enumerate(zip(self.visits, self.visits[1:]), 1) if b.stage < a.stage)

    def local(self, stage: int) -> tuple[Visit, ...]:
        return tuple(v for v in self.visits if v.stage == stage)

    def rank_slice(self, stage: int) -> RankSlice:
        calls = [p for v in self.local(stage) for p in self.schedule.passes[v.start : v.stop]]
        layers = sorted({layer for layer, _ in calls})
        if not layers or layers != list(range(layers[0], layers[-1] + 1)):
            raise ValueError(f"stage {stage} must own a nonempty contiguous block range")
        return RankSlice(layers[0], len(layers), tuple(sorted({k for _, k in calls if k})))

    def ack_ids(self, stage: int) -> list[int]:
        return [pos for v in self.local(stage) for pos in range(v.start, v.stop)]

    def link_extras(self, link: tuple[int, int]) -> tuple[bool, bool]:
        """(top-k, gate input). A directed link has one fixed segment layout, including on return visits."""
        arrivals = [b for a, b in zip(self.visits, self.visits[1:]) if (a.stage, b.stage) == link]
        if not arrivals:
            raise ValueError(f"unknown link {link}")
        return any(v.seed is not None for v in arrivals), any(v.gate_input for v in arrivals)

    def stream(self, stage: int) -> Iterator[tuple[tuple[int, int] | None, tuple[int, int] | None]]:
        """Endless (visit to run and send, visit to receive) steps of one stage, as (visit index, chunk) pairs.

        A step runs before it receives. Both transfers finish before the next step computes.
        """
        runs, takes = {}, {}
        for i, v in enumerate(self.visits):
            if v.stage == stage:
                runs[self.starts[i] % self.interval] = i, self.starts[i]
                if i and i != self.host_visit:
                    takes[self.starts[i - 1] % self.interval] = i, self.starts[i - 1]

        def due(table, now):
            i, start = table.get(now % self.interval, (0, now + 1))
            return (i, (now - start) // self.interval) if now >= start else None

        for now in count():
            step = due(runs, now), due(takes, now)
            if step != (None, None):
                yield step


def streamed(plan: VisitPlan, interval: int, starts: tuple[int, ...]) -> VisitPlan:
    """Check a periodic schedule and size its retention lanes.

    In every period a stage runs at most one visit and accepts at most one transfer per round. A return through host
    memory is no transfer. Each visit follows its predecessor, so replaying the rounds in order never needs a later
    input.
    """
    if len(starts) != len(plan.visits) or starts[0] != 0 or any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError(f"expected {len(plan.visits)} increasing rounds from 0, got {starts}")
    received = [(i, t) for i, t in enumerate(starts, 1) if i < len(starts) and i != plan.host_visit]
    for what, rounds in (("run", enumerate(starts)), ("receive", received)):
        slots = [(plan.visits[i].stage, t % interval) for i, t in rounds]
        if len(set(slots)) != len(slots):
            raise ValueError(f"a stage would {what} two visits in one round at interval {interval}: {starts}")
    if any(starts[i] - t > interval for i, t in received):
        raise ValueError(f"the next chunk would overwrite a waiting visit input at interval {interval}: {starts}")
    # A staged input is freed before the same round's receive. Saved loop state must be restored in an earlier round.
    lanes = max(-(-(b - a) // interval) for a, b in zip(starts, starts[1:]))
    for stage in range(plan.num_stages):
        own = [t for v, t in zip(plan.visits, starts) if v.stage == stage]
        lanes = max(lanes, (own[-1] - own[0]) // interval + 1)
    return replace(plan, depth=lanes, interval=interval, starts=starts)


def owner_visits(schedule: PassSchedule, indexer_types: list, cuts: tuple[int, ...]) -> VisitPlan:
    """Cut before each of the physical layers ``cuts``. A loop layer's owner runs it in both passes."""
    visits = []
    for stage, positions in groupby(range(len(schedule)), lambda pos: bisect_right(cuts, schedule.passes[pos][0])):
        span = list(positions)
        start, stop = span[0], span[-1] + 1
        layer, loop_pass = schedule.passes[start]
        seed = None
        if loop_pass < 2 and indexer_types[layer] == "shared":
            seed = max(i for i in range(layer) if indexer_types[i] == "full")
        inside = loop_pass == 1 and start > 0 and schedule.passes[start - 1][1] == 1
        visits.append(Visit(stage, start, stop, seed, inside))
    return VisitPlan(schedule, tuple(visits))


# GLM-5.4's plans by PREFILL_VISIT_PLAN. ``cuts`` is owner_visits' argument. Both admit a chunk every INTERVAL rounds and
# give a loop stage its two passes in alternate rounds. glm54_pp8's loop return through host
# memory has one round to arrive.
INTERVAL = 2
_PLANS = {
    "glm54_pp2": dict(cuts=(40,), starts=(0, 1, 3, 4), host_return=False),
    "glm54_pp8": dict(
        cuts=(13, 26, 33, 40, 47, 54, 66),
        starts=(0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12),
        host_return=True,
    ),
}


def configured_plan(env: Mapping[str, str], model: str, stages: int | None = None) -> VisitPlan | None:
    """Resolve the same visit plan in the launcher, runner and producer."""
    name = env.get("PREFILL_VISIT_PLAN", "")
    if not name:
        return None
    placement = _PLANS.get(name)
    if placement is None or model != "glm_5_4" or (stages is not None and len(placement["cuts"]) + 1 != stages):
        raise ValueError(f"invalid PREFILL_VISIT_PLAN={name!r} for {model} on {stages} stages")
    for key in ("PREFILL_PP_LAYER_COUNTS", "PREFILL_PP_LAYER_OFFSET"):
        if env.get(key):
            raise ValueError(f"{key} conflicts with PREFILL_VISIT_PLAN")
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config

    config = glm_5_4_hf_config()
    schedule = pass_schedule(config)
    if int(env.get("PREFILL_NUM_LAYERS", len(schedule))) != len(schedule):
        raise ValueError("PREFILL_NUM_LAYERS: a visit plan requires the complete pass schedule")
    plan = owner_visits(schedule, config.indexer_types, placement["cuts"])
    return streamed(replace(plan, host_return=placement["host_return"]), INTERVAL, placement["starts"])
