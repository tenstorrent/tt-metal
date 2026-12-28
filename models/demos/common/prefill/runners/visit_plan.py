# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 pipeline visits. Positions count layer executions, stages own physical blocks.

The global order of one chunk comes from the reference schedule. Each rank executes the same
rounds, filtering for its own compute and receives. A directed link has one receiver backing
buffer. Drain it to a chunk's destination and reclaim both leases before the next round.

Two schedules place visits in rounds. A grouped plan drains at most ``depth`` chunks completely
before it admits more (``rounds``). A streamed plan admits a chunk every ``interval`` rounds and
runs visit i of chunk c in round ``c * interval + starts[i]`` (``stream``). That order is fixed, so
every host of a stage takes the same steps from its own links, with no agreement between ranks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count, groupby
from typing import Iterator, Mapping

from models.demos.common.prefill.runners.pass_schedule import PassSchedule, RankSlice


@dataclass(frozen=True)
class Visit:
    stage: int
    start: int
    stop: int  # exclusive pass position, equal to start on a transit hop
    seed: int | None = None  # global layer that produced inherited top-k
    gate_input: bool = False  # original pass input comes alongside hidden state
    handoff: bool = False  # unrolled placement only
    kv_layers: tuple[int, ...] = ()  # loop layers whose pass-1 KV rows arrive, run in pass 1 by the sending stage

    @property
    def transit(self) -> bool:
        return self.start == self.stop


@dataclass(frozen=True)
class VisitPlan:
    schedule: PassSchedule
    visits: tuple[Visit, ...]
    depth: int  # retention lanes per owner, and the group size of a grouped plan
    interval: int = 0  # rounds between admissions, 0 for a grouped plan
    starts: tuple[int, ...] = ()  # round of each visit relative to its chunk's admission
    host_return: bool = False  # a loop return goes through host memory instead of the fabric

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
        return tuple(v for v in self.visits if v.stage == stage and not v.transit)

    def rank_slice(self, stage: int) -> RankSlice:
        calls = [p for v in self.local(stage) for p in self.schedule.passes[v.start : v.stop]]
        layers = sorted({layer for layer, _ in calls})
        if not layers or layers != list(range(layers[0], layers[-1] + 1)):
            raise ValueError(f"stage {stage} must own a nonempty contiguous block range")
        return RankSlice(layers[0], len(layers), tuple(sorted({k for _, k in calls if k})))

    def ack_ids(self, stage: int) -> list[int]:
        return [pos for v in self.local(stage) for pos in range(v.start, v.stop)]

    @property
    def revisits(self) -> bool:
        return len(self.visits) > self.num_stages

    def link_extras(self, link: tuple[int, int]) -> tuple[bool, bool, tuple[int, ...]]:
        """(top-k, gate input, KV layers). A directed link has one fixed segment layout, including on return visits."""
        arrivals = [b for a, b in zip(self.visits, self.visits[1:]) if (a.stage, b.stage) == link]
        if not arrivals:
            raise ValueError(f"unknown link {link}")
        kv = {v.kv_layers for v in arrivals}
        if len(kv) > 1:
            raise ValueError(f"the visits over link {link} disagree on their KV layers: {kv}")
        return any(v.seed is not None for v in arrivals), any(v.gate_input for v in arrivals), kv.pop()

    def uses_forward_routers(self, link: tuple[int, int]) -> bool:
        # On SC4 the return between two transit stages crosses the same single-router
        # boundary as the forward pass. Both endpoints must reuse their forward leases.
        return any(a.transit and b.transit and (a.stage, b.stage) == link for a, b in zip(self.visits, self.visits[1:]))

    def stream(self, stage: int) -> Iterator[tuple[tuple[int, int] | None, tuple[int, int] | None]]:
        """Endless (visit to run and send, visit to receive) steps of one stage, as (visit index, chunk) pairs.

        A step runs before it receives. Both transfers finish before the next step computes.
        """
        runs, takes = {}, {}
        for i, v in enumerate(self.visits):
            if v.stage == stage:
                runs[self.starts[i] % self.interval] = i, self.starts[i]
                if i:
                    takes[self.starts[i - 1] % self.interval] = i, self.starts[i - 1]

        def due(table, now):
            i, start = table.get(now % self.interval, (0, now + 1))
            return (i, (now - start) // self.interval) if now >= start else None

        for now in count():
            step = due(runs, now), due(takes, now)
            if step != (None, None):
                yield step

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
        shared = {link for link in self.links if self.uses_forward_routers(link)}
        while done[-1] != count:
            busy, receiving, operations = set(), set(), []
            for i, v in enumerate(self.visits):
                if done[i] == (done[i - 1] if i else count) or v.stage in busy:
                    continue
                if i + 1 < len(done):
                    dst = self.visits[i + 1].stage
                    if dst in receiving:
                        continue
                    # A shared return uses the receive lease to send and the send lease to receive.
                    # Keep both endpoints idle for other traffic until this round drains.
                    if (v.stage, dst) in shared:
                        if v.stage in receiving or dst in busy:
                            continue
                        receiving.add(v.stage)
                        busy.add(dst)
                    receiving.add(dst)
                busy.add(v.stage)
                operations.append((i, done[i]))
            if not operations:
                raise RuntimeError(f"stalled visit order at {done}")
            for i, _ in operations:
                done[i] += 1
            result.append(operations)
        return result


def streamed(plan: VisitPlan, interval: int, starts: tuple[int, ...]) -> VisitPlan:
    """Check a periodic schedule and size its retention lanes.

    In every period a stage runs at most one visit and accepts at most one transfer per round. Each
    visit follows its predecessor, so replaying the rounds in order never needs a later input.
    """
    if len(starts) != len(plan.visits) or starts[0] != 0 or any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError(f"expected {len(plan.visits)} increasing rounds from 0, got {starts}")
    if interval < 1:
        raise ValueError(f"admission interval must be positive, got {interval}")
    for what, slots in (
        ("run", [(v.stage, t % interval) for v, t in zip(plan.visits, starts)]),
        ("receive", [(v.stage, t % interval) for v, t in zip(plan.visits[1:], starts)]),
    ):
        if len(set(slots)) != len(slots):
            raise ValueError(f"a stage would {what} two visits in one round at interval {interval}: {starts}")
    # A staged input is freed before the same round's receive. Saved loop state must be restored in an earlier round.
    lanes = max(-(-(b - a) // interval) for a, b in zip(starts, starts[1:]))
    for stage in range(plan.num_stages):
        own = [t for v, t in zip(plan.visits, starts) if v.stage == stage and not v.transit]
        lanes = max(lanes, (own[-1] - own[0]) // interval + 1)
    return replace(plan, depth=lanes, interval=interval, starts=starts)


def owner_visits(
    schedule: PassSchedule,
    indexer_types: list,
    cuts: tuple[int, ...],
    depth: int,
    shared_edges: tuple[int, int] = (0, 0),
) -> VisitPlan:
    """Cut after the specified exclusive physical layer boundaries. Return by adjacent hops.

    ``shared_edges=(a, b)``: the stage before the loop's owners also runs pass 1 of the first ``a`` loop layers, and
    the stage after them pass 2 of the last ``b``. Those layers have weights and KV on two stages. This moves work off
    the owners, which run everything else twice.
    """
    from bisect import bisect_right

    if not 1 <= depth <= 4:
        raise ValueError("PREFILL_INFLIGHT_DEPTH must be in 1..4")
    if not cuts or tuple(sorted(set(cuts))) != cuts or cuts[0] <= 0 or cuts[-1] >= schedule.num_layers:
        raise ValueError(f"invalid stage cuts {cuts}")
    if len(indexer_types) != schedule.num_layers or indexer_types[0] != "full":
        raise ValueError("expected one indexer type per layer and an initial full indexer")
    loop = sorted({layer for layer, k in schedule.passes if k})
    before, after = (set(loop[: shared_edges[0]]), set(loop[len(loop) - shared_edges[1] :]))
    owners = [
        bisect_right(cuts, layer) + (k == 2 and layer in after) - (k == 1 and layer in before)
        for layer, k in schedule.passes
    ]
    if min(owners) < 0 or max(owners) > len(cuts):
        raise ValueError(f"shared edges {shared_edges} leave the {len(cuts) + 1} stages")
    first_pass = {layer: owner for (layer, k), owner in zip(schedule.passes, owners) if k == 1}
    visits = []
    for stage, positions in groupby(range(len(schedule)), owners.__getitem__):
        span = list(positions)
        start, stop = span[0], span[-1] + 1
        if visits:
            for hop in range(visits[-1].stage - 1, stage, -1):
                visits.append(Visit(hop, start, start))
        layer, loop_pass = schedule.passes[start]
        seed = None
        # Pass 2 takes the top-k its layers selected in pass 1, which another stage ran.
        borrows = loop_pass == 2 and first_pass[layer] != stage and visits[-1].stage == first_pass[layer]
        if (loop_pass < 2 and indexer_types[layer] == "shared") or borrows:
            seed = max(i for i in range(layer + 1) if indexer_types[i] == "full")
        inside = (loop_pass == 1 or borrows) and start > 0 and schedule.passes[start - 1][1] == loop_pass
        kv_layers = ()
        if visits and not any(v.stage == stage and not v.transit for v in visits):
            kv_layers = tuple(
                layer
                for (layer, k), owner in zip(schedule.passes, owners)
                if k == 2 and owner == stage and first_pass[layer] == visits[-1].stage
            )
        visits.append(Visit(stage, start, stop, seed, inside, kv_layers=kv_layers))
    plan = VisitPlan(schedule, tuple(visits), depth)
    if not any(len(plan.local(rank)) == 2 for rank in range(plan.num_stages)):
        raise ValueError("ping-pong needs a stage boundary inside the loop")
    for stage in range(plan.num_stages):
        local = plan.local(stage)
        first = {layer for v in local for layer, k in schedule.passes[v.start : v.stop] if k == 1}
        kv = first.union(*(v.kv_layers for v in local))
        sets = {v.seed for v in local} | first
        for layer in (layer for v in local for layer, k in schedule.passes[v.start : v.stop] if k == 2):
            if layer not in kv or max(i for i in range(layer + 1) if indexer_types[i] == "full") not in sets:
                raise ValueError(f"stage {stage} runs pass 2 of layer {layer} without its pass-1 KV or top-k")
    return plan


# Rounds per visit by (stages, interval). Long visits of the four PP8 loop owners fall in shared rounds, and
# their two return hops in the short rounds between, so a stage rarely waits for a neighbour to finish computing.
STREAM_STARTS = {
    (2, 2): (0, 1, 3, 4),
    (8, 4): (0, 1, 2, 3, 6, 8, 9, 10, 12, 13, 16, 17, 18, 19),
    (8, 5): (0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19, 20, 21),
    (8, 6): (0, 1, 3, 5, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18),
}


def configured_plan(env: Mapping[str, str], model: str, stages: int | None = None) -> VisitPlan | None:
    """Resolve the same visit and depth contract in the launcher, runner and producer."""
    name = env.get("PREFILL_VISIT_PLAN", "")
    if not name:
        if "PREFILL_INFLIGHT_DEPTH" in env:
            raise ValueError("PREFILL_INFLIGHT_DEPTH requires PREFILL_VISIT_PLAN")
        return None
    sizes = {"glm54_pp2": 2, "glm54_pp8": 8, "glm54_pp8_balanced": 8, "glm54_u4": 4}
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
    cuts, edges = ((40,) if stages == 2 else (13, 26, 33, 40, 47, 54, 66)), (0, 0)
    if name == "glm54_pp8_balanced":
        cuts, edges = (14, 26, 33, 39, 46, 54, 65), (1, 3)
    plan = owner_visits(schedule, config.indexer_types, cuts, int(env.get("PREFILL_INFLIGHT_DEPTH", 2)), edges)
    interval = int(env.get("PREFILL_VISIT_INTERVAL", 0))
    route = env.get("PREFILL_LOOP_RETURN", "relay")
    if route not in ("relay", "host") or (route == "host" and not (interval and stages == 8)):
        raise ValueError(f"PREFILL_LOOP_RETURN={route!r} must be relay, or host for streamed glm54_pp8 visits")
    if not interval:
        if env.get("PREFILL_VISIT_STARTS"):
            raise ValueError("PREFILL_VISIT_STARTS requires PREFILL_VISIT_INTERVAL")
        return plan
    if "PREFILL_INFLIGHT_DEPTH" in env:
        raise ValueError("PREFILL_INFLIGHT_DEPTH sizes groups. PREFILL_VISIT_INTERVAL streams chunks")
    starts = env.get("PREFILL_VISIT_STARTS", "")
    starts = tuple(map(int, starts.split(","))) if starts else None
    default = STREAM_STARTS.get((stages, interval))
    if route == "host":
        # Without transit hops. The computing visits keep their rounds.
        if default:
            default = tuple(t for v, t in zip(plan.visits, default) if not v.transit)
        plan = replace(plan, visits=tuple(v for v in plan.visits if not v.transit), host_return=True)
    starts = starts or default
    if starts is None:
        raise ValueError(f"no default rounds for {name} at interval {interval}, set PREFILL_VISIT_STARTS")
    return streamed(plan, interval, starts)
