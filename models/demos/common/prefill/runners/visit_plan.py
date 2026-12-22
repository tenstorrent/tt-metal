# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 pipeline visits. Positions count layer executions, stages own physical blocks.

The global order of one chunk comes from the reference schedule. Each rank executes the same
rounds, filtering for its own compute and receives. A directed link has one receiver backing
buffer. Drain it to a chunk's destination and reclaim both leases before the next round.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Mapping

from models.demos.common.prefill.runners.pass_schedule import PassSchedule, RankSlice


@dataclass(frozen=True)
class Visit:
    stage: int
    start: int
    stop: int  # exclusive pass position, equal to start on a transit hop
    seed: int | None = None  # global layer that produced inherited top-k
    gate_input: bool = False  # original pass input comes alongside hidden state
    handoff: bool = False  # unrolled placement only

    @property
    def transit(self) -> bool:
        return self.start == self.stop


@dataclass(frozen=True)
class VisitPlan:
    schedule: PassSchedule
    visits: tuple[Visit, ...]
    depth: int

    @property
    def num_stages(self) -> int:
        return 1 + max(v.stage for v in self.visits)

    @property
    def links(self) -> tuple[tuple[int, int], ...]:
        return tuple(dict.fromkeys((a.stage, b.stage) for a, b in zip(self.visits, self.visits[1:])))

    def local(self, stage: int) -> tuple[Visit, ...]:
        return tuple(v for v in self.visits if v.stage == stage and not v.transit)

    def rank_slice(self, stage: int) -> RankSlice:
        calls = [p for v in self.local(stage) for p in self.schedule.passes[v.start : v.stop]]
        layers = sorted({layer for layer, _ in calls})
        if not layers or layers != list(range(layers[0], layers[-1] + 1)):
            raise ValueError(f"stage {stage} must own a nonempty contiguous block range")
        return RankSlice(layers[0], len(layers), tuple(sorted({k for _, k in calls if k})))

    def ack_ids(self, stage: int) -> list[int]:
        return [ack for v in self.local(stage) for ack in self.schedule.ack_ids(v.start, v.stop - v.start)]

    @property
    def revisits(self) -> bool:
        return len(self.visits) > self.num_stages

    def link_extras(self, link: tuple[int, int]) -> tuple[bool, bool]:
        """Each directed link has one fixed segment layout, including on return visits."""
        arrivals = [b for a, b in zip(self.visits, self.visits[1:]) if (a.stage, b.stage) == link]
        if not arrivals:
            raise ValueError(f"unknown link {link}")
        return any(v.seed is not None for v in arrivals), any(v.gate_input for v in arrivals)

    def rounds(self, count: int) -> list[list[tuple[int, int]]]:
        """(visit index, group slot) per operation. One sender and one receiver per stage per round.

        An input arrives at the end of a round. Prefer earlier visits, and maintain chunk order
        at every visit, including transit. This permits opposing transfers without two grants in
        one lease group. Closing a partial group never depends on the next group's inputs.
        """
        if not 1 <= count <= self.depth:
            raise ValueError(f"group of {count} outside depth {self.depth}")
        done = [0] * len(self.visits)
        result = []
        while done[-1] != count:
            busy, receiving, operations = set(), set(), []
            for i, v in enumerate(self.visits):
                if done[i] == (done[i - 1] if i else count) or v.stage in busy:
                    continue
                if i + 1 < len(done):
                    dst = self.visits[i + 1].stage
                    if dst in receiving:
                        continue
                    receiving.add(dst)
                busy.add(v.stage)
                operations.append((i, done[i]))
            if not operations:
                raise RuntimeError(f"stalled visit order at {done}")
            for i, _ in operations:
                done[i] += 1
            result.append(operations)
        return result


def owner_visits(schedule: PassSchedule, indexer_types: list, cuts: tuple[int, ...], depth: int) -> VisitPlan:
    """Cut after the specified exclusive physical layer boundaries. Return by adjacent hops."""
    from bisect import bisect_right

    if not 1 <= depth <= 4:
        raise ValueError("PREFILL_INFLIGHT_DEPTH must be in 1..4")
    if not cuts or tuple(sorted(set(cuts))) != cuts or cuts[0] <= 0 or cuts[-1] >= schedule.num_layers:
        raise ValueError(f"invalid stage cuts {cuts}")
    if len(indexer_types) != schedule.num_layers or indexer_types[0] != "full":
        raise ValueError("expected one indexer type per layer and an initial full indexer")
    owners = [bisect_right(cuts, layer) for layer, _ in schedule.passes]
    visits = []
    for stage, positions in groupby(range(len(schedule)), owners.__getitem__):
        span = list(positions)
        start, stop = span[0], span[-1] + 1
        if visits:
            for hop in range(visits[-1].stage - 1, stage, -1):
                visits.append(Visit(hop, start, start))
        layer, loop_pass = schedule.passes[start]
        seed = None
        if loop_pass < 2 and indexer_types[layer] == "shared":
            seed = max(i for i in range(layer) if indexer_types[i] == "full")
        inside = loop_pass == 1 and start > 0 and schedule.passes[start - 1][1] == 1
        visits.append(Visit(stage, start, stop, seed, inside))
    plan = VisitPlan(schedule, tuple(visits), depth)
    if not any(len(plan.local(rank)) == 2 for rank in range(plan.num_stages)):
        raise ValueError("ping-pong needs a stage boundary inside the loop")
    return plan


def configured_plan(env: Mapping[str, str], model: str, stages: int | None = None) -> VisitPlan | None:
    """Resolve the same visit and depth contract in the launcher, runner and producer."""
    name = env.get("PREFILL_VISIT_PLAN", "")
    if not name:
        if "PREFILL_INFLIGHT_DEPTH" in env:
            raise ValueError("PREFILL_INFLIGHT_DEPTH requires PREFILL_VISIT_PLAN")
        return None
    sizes = {"glm54_pp2": 2, "glm54_pp8": 8, "glm54_u4": 4}
    if name not in sizes or model != "glm_5_4" or (stages is not None and sizes[name] != stages):
        raise ValueError(f"invalid PREFILL_VISIT_PLAN={name!r} for {model} on {stages} stages")
    stages = sizes[name]
    for key in ("PREFILL_PP_LAYER_COUNTS", "PREFILL_PP_LAYER_OFFSET"):
        if env.get(key):
            raise ValueError(f"{key} conflicts with PREFILL_VISIT_PLAN")
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config

    config = glm_5_4_hf_config()
    schedule = pass_schedule(config)
    if int(env.get("PREFILL_NUM_LAYERS", len(schedule))) != len(schedule):
        raise ValueError("a visit plan requires the complete pass schedule")
    if name == "glm54_u4":
        if int(env.get("PREFILL_INFLIGHT_DEPTH", 1)) != 1:
            raise ValueError("glm54_u4 uses the existing unrolled runner at depth 1")
        edges = (
            0,
            config.loop_first_layer,
            config.loop_last_layer + 1,
            len(schedule) - config.num_hidden_layers + config.loop_last_layer + 1,
            len(schedule),
        )
        return VisitPlan(
            schedule, tuple(Visit(i, a, b, handoff=i == 2) for i, (a, b) in enumerate(zip(edges, edges[1:]))), 1
        )
    cuts = (40,) if stages == 2 else (13, 26, 33, 40, 47, 54, 66)
    return owner_visits(schedule, config.indexer_types, cuts, int(env.get("PREFILL_INFLIGHT_DEPTH", 2)))
