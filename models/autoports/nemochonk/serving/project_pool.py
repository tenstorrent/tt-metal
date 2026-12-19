# SPDX-License-Identifier: Apache-2.0
"""CPU-only SWE planning for alternative logical KV budgets.

Replay measured lengths and agent pauses, or a synthetic stress mix. Each
job has a distinct first page and later prompts must extend the previous
prompt. Rows here are projections, including for unqualified pool sizes.
This tool never allocates KV, loads weights or starts a server.
"""

import argparse
import json
import math
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist, mean
from types import SimpleNamespace

from ..eval.common import TASKS
from ..tt.cache_size import BLOCK, same_trace
from ..tt.prefix.cache import PrefixCache
from .project_eval import prefill, recorded_tasks
from .trajectory import overlap

# 1797627553 HTTP active count 1..16. Mean adjacent submit intervals
# in runs of >=5 steps below 8K, omitting first two transitions. B1
# and B16 use the complete T128 measurements. See validation.md.
STEP_MS = (
    0,
    6.69,
    9.88,
    12.48,
    12.40,
    13.69,
    14.66,
    15.25,
    16.06,
    18.15,
    18.95,
    19.27,
    20.25,
    20.08,
    21.59,
    22.04,
    22.30,
)
# 4K and 32K suffix timings of 1797617933. Estimate 1024 and the
# 64K column by ratios from 1797603646. Hold prices flat after 64K.
SUFFIX_MS = {
    128: (63.99, 71.83, 78.43),
    512: (110.95, 138.26, 153.29),
    1024: (165.35, 211.42, 241.63),
    2048: (278.43, 375.97, 432.75),
    4096: (508.72, 699.19, 804.79),
}


def observed(path, *, rejections=None):
    result = []
    for task in recorded_tasks(path, rejections=rejections):
        for (_, previous, _), (_, current, _) in zip(task, task[1:]):
            if len(current) <= len(previous) or overlap(previous, current) != len(previous) // BLOCK * BLOCK:
                raise ValueError("Need increasing histories with all prior complete pages reusable")
        result.append([(delay, len(prompt), output) for delay, prompt, output in task])
    return result


def stress(traces):
    """Match the eval guide's approximate workload quantiles, never answers or scores."""
    if not traces or any(len(t) < 2 for t in traces):
        raise ValueError("Synthetic workload needs at least two calls per delay source")
    # Median/p90 output tokens, total prompt tokens and number of calls.
    bins = {
        "<15 min fix": ((10000, 26000), (600000, 2400000), (38, 77)),
        "15 min - 1 hour": ((13000, 31000), (900000, 3400000), (44, 103)),
        "1-4 hours": ((19000, 46000), (1500000, 5600000), (54, 119)),
        ">4 hours": ((22000, 36000), (3600000, 7500000), (110, 181)),
    }
    rows = TASKS["swe"]["swe100"]
    tasks = []
    for level, count in Counter(t["difficulty"] for t in rows).items():
        for index in range(count):
            z = NormalDist().inv_cdf((index + 0.5) / count) / NormalDist().inv_cdf(0.9)
            output, total, calls = (round(m * (hi / m) ** z) for m, hi in bins[level])
            calls = max(3, min(250, calls))
            peak = min(100000, round(50000 * 1.5**z))
            output = min(output, peak - 2500 - BLOCK * calls)
            # Output grows uniformly. Fit the shape of added tool
            # feedback to approximate the requested cumulative input.
            first = 1250
            extra = peak - first - output
            base = calls * first + output * (calls - 1) / 2
            lo, hi = 0.15, 15
            for _ in range(20):
                power = (lo + hi) / 2
                if base + extra * sum((i / (calls - 1)) ** power for i in range(calls)) > total:
                    lo = power
                else:
                    hi = power
            trace = traces[len(tasks) % len(traces)]
            tasks.append(
                [
                    (
                        trace[0 if i == 0 else 1 + (i - 1) % (len(trace) - 1)][0],
                        round(first + output * i / calls + extra * (i / (calls - 1)) ** power),
                        round(output * (i + 1) / calls) - round(output * i / calls),
                    )
                    for i in range(calls)
                ]
            )
    return tasks


def pages(tokens):
    return (tokens + BLOCK - 1) // BLOCK


@dataclass(eq=False)
class Call:
    job: int
    turn: int
    ready: float
    prompt: int
    output: int
    previous: int
    position: int = 0
    emitted: int = 0
    blocked: bool = False
    priority: int = 0


class Pool:
    """Charge the current input at admission. Prefer uncached blocks on reuse.

    Freed full prompt pages remain FIFO, longest suffix evicted first.
    Each job can touch its most recent release. Older duplicate physical
    pages still consume space but do not get credit for extra hits.
    """

    def __init__(self, users, tokens, slots, consumed):
        self.capacity = pages(tokens) + users - 1  # guard pages minus null
        self.live = self.peak = self.retained = 0
        self.queue = OrderedDict()
        self.last = {}
        self.releases = 0
        self.cache = PrefixCache(SimpleNamespace(capacity=slots), consumed=consumed)

    def charge(self, size):
        self.live += size
        assert 0 <= self.live <= self.capacity
        self.peak = max(self.peak, self.live)
        while self.live + self.retained > self.capacity:
            oldest = next(iter(self.queue))
            drop = min(self.queue[oldest], self.live + self.retained - self.capacity)
            self.retained -= drop
            self.queue[oldest] -= drop
            if not self.queue[oldest]:
                del self.queue[oldest]

    def release(self, call, *, finished=True):
        self.cache.release(call.job)
        # Preemption releases the lane but keeps the scheduler owner.
        if finished:
            self.cache.pins.pop(call, None)
        self.live -= pages(call.position)
        self.releases += 1
        self.last[call.job] = self.releases
        n = call.prompt // BLOCK
        if n:
            self.queue[self.releases] = n
            self.retained += n
        assert 0 <= self.live and self.live + self.retained <= self.capacity

    def lookup(self, call):
        prev = self.last.get(call.job)
        requested = (call.prompt if call.emitted else call.previous) // BLOCK
        available = min(self.queue.get(prev, 0), requested)
        # A pair (job, page count) represents one exact byte prefix in
        # these append-only histories. Use the model's actual eviction
        # policy and reader pins without building 100M-token arrays.
        cache = self.cache
        hit = max((n for job, n in cache.slots if job == call.job and n <= available), default=0)
        if hit:
            key = call.job, hit
            cache.pins[call] = cache.slots[key]
            cache.slots.move_to_end(key)
        return prev, requested, available, hit

    def admit(self, call, stats):
        prev, requested, available, hit = self.lookup(call)
        if hit:
            if self.cache.consumed:
                self.cache.secondary.add((call.job, hit))
            self.queue[prev] -= hit
            self.retained -= hit
            if not self.queue[prev]:
                del self.queue[prev]
        if not call.emitted:
            stats["restored"] += hit * BLOCK
            stats["missed"] += (requested - hit) * BLOCK
            stats["physical_loss"] += (requested - available) * BLOCK
            stats["misses"] += hit < requested
        self.charge(pages(call.prompt + call.emitted))
        call.position = hit * BLOCK

    def save(self, job, end):
        key = job, end // BLOCK
        if key in self.cache.slots:
            self.cache.slots.move_to_end(key)
        else:
            slot = self.cache._reserve(job)
            if slot is not None:
                self.cache._publish(job, slot, key)


class Replay:
    """Event replay of serialized prompt work and concurrent token generation."""

    def __init__(
        self,
        tasks,
        users,
        tokens,
        *,
        seed=0,
        count=100,
        slots=32,
        consumed=True,
        chunk=4096,
        intermediate=True,
        interleave=(2, 1),
        wide_scale=1.0,
        decode_scale=1.0,
        prefill_scale=1.0,
        prompt_scale=1.0,
        output_scale=1.0,
        host_ms=2.0,
        inline=False,
        extended=False,
        fit=None,
    ):
        if not tasks or not all(tasks):
            raise ValueError("Select at least one nonempty trajectory")
        if not (1 <= users <= 16 and tokens >= BLOCK and tokens % BLOCK == 0 and 1 <= slots <= 32):
            raise ValueError("Invalid pool geometry")
        if chunk not in (2048, 4096) or min(interleave) < 1 or count < users:
            raise ValueError("Invalid scheduler geometry")
        scales = (wide_scale, decode_scale, prefill_scale, prompt_scale, output_scale)
        if not all(math.isfinite(x) and x > 0 for x in scales) or not 0 <= host_ms < math.inf:
            raise ValueError("Invalid sensitivity factor")
        self.pool = Pool(users, tokens, slots, consumed)
        self.cost = {k: v for k, v in SUFFIX_MS.items() if k <= chunk and (intermediate or k != 1024)}
        self.inline = inline
        self.context = 131072
        if extended:
            from ..tt.cache_size import ExtendedConversationPool

            layout = ExtendedConversationPool(tokens, 16, ExtendedConversationPool.length)
            layout.check_prefix(slots, chunk)
            self.context = layout.context
        self.fit = fit
        self.prefill_scale = prefill_scale
        self.host = host_ms * 0.001
        self.scales = [decode_scale * (wide_scale if n > 8 else 1) for n in range(17)]
        self.decode = [ms * 0.001 * self.scales[n] for n, ms in enumerate(STEP_MS)]
        self.chunk = chunk
        self.pulses, self.burst = interleave
        self.prefills = 0
        self.stats = Counter(
            dict.fromkeys(
                ("decode_s", "decode_steps", "decode_tokens", "wide_s", "idle_s", "replayed", "waited", "preemptions"),
                0,
            )
        )
        self.elapsed = 0.0
        self.ttft, self.durations, self.jobs = [], [], []
        self.started, self.pending, self.running = {}, {}, {}
        self.partial = None
        self.queue = list(range(count))
        rng = random.Random(seed)
        rng.shuffle(self.queue)
        # Jitter belongs to a given tool call, regardless of its admission order.
        self.work = [
            [
                (d * rng.uniform(0.95, 1.05), round(n * prompt_scale), round(o * output_scale))
                for d, n, o in tasks[j % len(tasks)]
            ]
            for j in range(count)
        ]
        for _ in range(users):
            self.advance()

    def advance(self, prior=None):
        if prior and prior.turn + 1 < len(self.work[prior.job]):
            job, turn = prior.job, prior.turn + 1
        else:
            if prior:
                self.jobs.append(self.elapsed - self.started.pop(prior.job))
            if not self.queue:
                return
            job, turn = self.queue.pop(), 0
            self.started[job] = self.elapsed
        delay, n, output = self.work[job][turn]
        previous = self.work[job][turn - 1][1] if turn else 0
        if not (
            previous < n
            and n + output <= self.context
            and n + output - 1 <= self.pool.capacity * BLOCK
            and 1 <= output <= 16384
            and delay >= 0
        ):
            raise ValueError("Invalid or oversized turn")
        self.pending[job] = Call(job, turn, self.elapsed + delay, n, output, previous)
        self.stats["prompt"] += n
        self.stats["output"] += output

    def finish(self, call):
        self.durations.append(self.elapsed - call.ready)
        self.pool.release(call)
        self.advance(call)

    def next_call(self):
        return min(self.pending.values(), key=lambda r: (r.priority, r.ready, r.job), default=None)

    def fragment(self, call, end):
        start = call.position
        prompt_end = min(end, call.prompt)
        boundary = prompt_end // BLOCK * BLOCK
        cost = self.host
        # The checkpoint moves inside the scan only if the terminal
        # row and whole pages share a trace. Never combine teacher replay.
        inline = self.inline and end == prompt_end and same_trace(start, end, boundary, self.cost)
        if inline:
            self.stats["inline_passes"] += 1
        for stop in (prompt_end,) if inline else (boundary, prompt_end):
            if start < stop:
                if self.fit is None:
                    seconds = prefill(stop - start, start, self.cost)
                else:
                    size = next(n for n in self.cost if n >= stop - start)
                    seconds = self.fit.trace(size, start)
                cost += seconds * self.prefill_scale
                self.stats["passes"] += 1
                if inline or stop == boundary:
                    self.pool.save(call.job, boundary)
                start = stop
        if start < end:
            self.stats["replayed"] += end - start
            replay = self.decode[1] * 1.06 if self.fit is None else self.price(1, start)
            cost += (end - start) * replay
        call.position = end
        return cost

    def prompt_step(self):
        budget = self.chunk
        planned = []
        while budget:
            call = self.partial or self.next_call()
            if call is None or call.ready > self.elapsed:
                break
            target = call.prompt + call.emitted
            if self.partial is None:
                # Reserve the entire current input at admission. vLLM
                # checks this size but allocates actual prompt chunks.
                if self.pool.live + pages(target) > self.pool.capacity:
                    # The TT prefix callback pins an exact hit before
                    # vLLM checks the remaining physical capacity.
                    self.pool.lookup(call)
                    if not call.blocked:
                        self.stats["waited"] += 1
                        call.blocked = True
                    break
                if budget < BLOCK:
                    break
                del self.pending[call.job]
                self.pool.admit(call, self.stats)
            end = min(target, call.position + budget)
            if end < target:
                end = end // BLOCK * BLOCK
            assert call.position < end
            budget -= end - call.position
            planned.append((call, end))
            self.partial = call if end < target else None
            if self.partial:
                break
        if not planned:
            return False
        # All newly scheduled reader slots are pinned before any save.
        duration = sum(self.fragment(c, end) for c, end in planned)
        self.stats["prefill_s"] += duration
        self.stats["prefill_steps"] += 1
        self.elapsed += duration
        self.prefills += 1
        admitted = {}
        for call, _ in planned:
            if call is self.partial:
                continue
            if not call.emitted:
                self.ttft.append(self.elapsed - call.ready)
            call.emitted += 1
            if call.emitted == call.output:
                self.finish(call)
            else:
                admitted[call.job] = call
        # TT _schedule_prefill_only appends the hidden decodes behind
        # this new group. FCFS preemption pops from that combined tail.
        self.running = {**admitted, **self.running}
        return True

    def growth(self, n):
        return sum(pages(c.position + n) - pages(c.position) for c in self.running.values())

    def price(self, lanes, pos):
        if self.fit is None:
            return self.decode[lanes] * (1 + 0.05 * min(2, pos / 32768))
        return self.fit.step(lanes, pos) * self.scales[lanes]

    def decode_step(self, limit=None, arrival=None):
        # vLLM FCFS preempts the last running decode on allocation
        # pressure. Allow the survivors to advance before readmission.
        spare = self.pool.capacity - self.pool.live
        while self.growth(1) > spare:
            job, call = self.running.popitem()
            self.pool.release(call, finished=False)
            self.stats["preemptions"] += 1
            call.priority = -self.stats["preemptions"]
            self.pending[job] = call
            spare = self.pool.capacity - self.pool.live
            if not self.running:
                self.prefills = 0
                return
            limit = 1
        lanes = len(self.running)
        n = min(c.output - c.emitted for c in self.running.values())
        pos = max(c.position for c in self.running.values())
        dt = self.price(lanes, pos)
        if limit is not None:
            n = min(n, limit)
        if arrival is not None:
            n = min(n, max(1, math.ceil((arrival - self.elapsed) / dt)))
        if n > 1 and self.growth(n) > spare:
            lo, hi = 1, n
            while hi > lo + 1:
                mid = (lo + hi) // 2
                if self.growth(mid) <= spare:
                    lo = mid
                else:
                    hi = mid
            n = lo
        self.pool.charge(self.growth(n))
        self.elapsed += n * dt
        self.stats["decode_s"] += n * dt
        self.stats["decode_steps"] += n
        self.stats["decode_tokens"] += n * lanes
        if lanes > 8:
            self.stats["wide_s"] += n * dt
        self.prefills = 0
        for job, call in list(self.running.items()):
            call.position += n
            call.emitted += n
            if call.emitted == call.output:
                del self.running[job]
                self.finish(call)

    def run(self):
        while self.pending or self.running or self.partial:
            first = self.partial or self.next_call()
            ready = first and first.ready <= self.elapsed
            if ready:
                if self.running and self.prefills >= self.pulses:
                    self.decode_step(limit=self.burst)
                    continue
                if self.prompt_step():
                    continue
            if self.running:
                # With the oldest waiter blocked, free space cannot
                # increase until completion or preemption.
                self.decode_step(arrival=first.ready if first and not ready else None)
            else:
                assert first and first.ready > self.elapsed
                self.stats["idle_s"] += first.ready - self.elapsed
                self.elapsed = first.ready
        assert not self.pool.live and not self.pool.cache.pins
        assert self.pool.retained == sum(self.pool.queue.values())
        assert len(self.jobs) == len(self.work) and len(self.ttft) == len(self.durations)
        assert self.stats["output"] == self.stats["decode_tokens"] + len(self.ttft) + self.stats["preemptions"]
        return dict(
            wall_s=self.elapsed,
            peak=self.pool.peak * BLOCK,
            active=self.stats["decode_tokens"] / max(1, self.stats["decode_steps"]),
            skipped=self.pool.cache.skipped,
            ttft_s=mean(self.ttft),
            p95_ttft_s=sorted(self.ttft)[math.ceil(0.95 * len(self.ttft)) - 1],
            p95_call_s=sorted(self.durations)[math.ceil(0.95 * len(self.durations)) - 1],
            max_call_s=max(self.durations),
            max_agent_s=max(self.jobs),
            calls=len(self.durations),
            api_over_1800s=sum(x > 1800 for x in self.durations),
            agent_over_2h=sum(x > 7200 for x in self.jobs),
            **self.stats,
        )


def summarize(samples):
    # Worst latency and occupancy across seeds are more useful than
    # averages for pressure indicators. Average all other estimates.
    worst = {"peak", "max_agent_s", "max_call_s"}
    row = {}
    for key in sorted(set().union(*samples)):
        row[key] = round((max if key in worst else mean)(s.get(key, 0) for s in samples), 3)
    row["preempted_runs"] = sum(s.get("preemptions", 0) > 0 for s in samples)
    row["min_wall_s"] = round(min(s["wall_s"] for s in samples), 3)
    row["max_wall_s"] = round(max(s["wall_s"] for s in samples), 3)
    return row


def backtest(root):
    """Price a recorded check_turns run using only its timing and row lengths."""
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    report = {}
    for kind in ("warm", "cold"):
        batches = json.loads((root / (kind + ".json")).read_text())
        observed_s = projected_s = 0.0
        for batch in batches:
            first = min(call["start_ns"] for call in batch)
            last = max(call["end_ns"] for call in batch)
            observed_s += 1e-9 * (
                (last - first) if kind == "warm" else sum(call["end_ns"] - call["start_ns"] for call in batch)
            )
            for item in rows:
                if not first <= item["start_ns"] <= last:
                    continue
                if item["step"] == "decode":
                    projected_s += 0.001 * STEP_MS[item["active"]] * (1 + 0.05 * min(2, item["context_max"] / 32768))
                else:
                    for start, end in zip(item["starts"], item["ends"], strict=True):
                        projected_s += 0.002
                        for stop in (end // BLOCK * BLOCK, end):
                            if stop > start:
                                projected_s += prefill(stop - start, start, SUFFIX_MS)
                                start = stop
        report[kind] = dict(observed_s=observed_s, projected_s=projected_s)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-turns", action="store_true", help="Price check_turns logs with the default timings")
    cli.add_argument("jobs", nargs="+", type=Path, help="SWE-short or serial SWE job directories")
    cli.add_argument(
        "--synthetic", action="store_true", help="Use skill workload quantiles and cycle observed agent delays"
    )
    cli.add_argument("--tokens", type=int, nargs="+", default=[524288, 786432, 884736])
    cli.add_argument("--users", type=int, nargs="+", default=[8, 16])
    cli.add_argument("--seeds", type=int, default=5)
    cli.add_argument("--extended", action="store_true", help="Use the extended B16 conversation profile geometry")
    cli.add_argument("--interleave", type=int, nargs=2, default=(2, 1))
    cli.add_argument("--chunk", type=int, choices=(2048, 4096), default=4096)
    cli.add_argument("--intermediate", action=argparse.BooleanOptionalAction, default=True, help="1024-row trace")
    cli.add_argument("--consumed", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--wide-scale", type=float, default=1, help="Step time multiplier above eight active users")
    cli.add_argument("--decode-scale", type=float, default=1)
    cli.add_argument("--prefill-scale", type=float, default=1)
    cli.add_argument("--prompt-scale", type=float, default=1)
    cli.add_argument("--output-scale", type=float, default=1)
    cli.add_argument("--host-ms", type=float, default=2, help="Extra host cost per scheduled prompt fragment")
    cli.add_argument("--fit", type=Path, help="JSON from serving.fit_pool, trained on completed jobs")
    cli.add_argument("--inline", action="store_true", help="Checkpoint a full page during the final trace")
    cli.add_argument(
        "--account-rejections",
        action="store_true",
        help="Project admitted work and separately list verified terminal 400 requests",
    )
    args = cli.parse_args()
    if args.check_turns:
        for path in args.jobs:
            print(json.dumps(dict(job=path.name, **backtest(path))))
        return
    if args.seeds < 1:
        cli.error("Select at least one seed")
    rejections = [] if args.account_rejections else None
    tasks = [task for job in args.jobs for task in observed(job, rejections=rejections)]
    if args.synthetic:
        tasks = stress(tasks)
    common = {
        k: v for k, v in vars(args).items() if k not in ("jobs", "synthetic", "users", "tokens", "seeds", "check_turns")
    }
    common.pop("account_rejections")
    path = common.pop("fit")
    fit = None
    if path is not None:
        from .fit_pool import Fit

        info = json.loads(path.read_text())
        if info["partial"]:
            cli.error("Use completed jobs for a replay")
        fit = Fit(**info["fit"])
    for users in args.users:
        for tokens in args.tokens:
            samples = [Replay(tasks, users, tokens, seed=seed, fit=fit, **common).run() for seed in range(args.seeds)]
            print(
                json.dumps(
                    dict(
                        projected=True,
                        terminal_rejections=rejections,
                        fit=str(path) if fit is not None else None,
                        jobs=[job.name for job in args.jobs],
                        synthetic=args.synthetic,
                        tasks=100,
                        seeds=args.seeds,
                        users=users,
                        tokens=tokens,
                        **common,
                        **summarize(samples),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
