# SPDX-License-Identifier: Apache-2.0
"""Bounded admission of single-chunk requests with short decode limits.

The scheduler can trade some of each insertion's steps for a longer
insertion once a physical trace fills. Only consider work already
in the queue. Do not delay admission to wait for additional arrivals.
"""

from dataclasses import dataclass

# Seconds from sweep 1797655035. The planner only handles one chunk.
SECONDS = {1: 0.006355, 2: 0.009894, 4: 0.012281, 8: 0.015929, 16: 0.019330}
MAX_STEPS = 160


@dataclass(frozen=True)
class Estimate:
    first: float
    active: float
    wall: float
    last_start: float


def forecast(prompts, outputs, limits):
    """Integrate queue time and active user time over each change in trace width.

    Each prefill produces one token. Account for completed requests leaving
    the batch during an insertion. The last request releases any step limit.
    """
    now = starts = active = 0.0
    pending = []
    for i, (seconds, count, budget) in enumerate(zip(prompts, outputs, limits, strict=True)):
        active += seconds * len(pending)
        now += seconds
        starts += now
        if count > 1:
            pending.append(count - 1)
        last = now
        if i == len(prompts) - 1:
            budget = max(pending, default=0)
        while pending and budget:
            size = len(pending)
            steps = min(budget, min(pending))
            duration = steps * SECONDS[1 << (size - 1).bit_length()]
            active += size * duration
            now += duration
            pending = [left - steps for left in pending if left > steps]
            budget -= steps
    return Estimate(starts / len(prompts), active, now, last)


def limits_by_width(outputs, width, interval):
    # Never give the full budget to a partial group. Every admitted
    # prompt advances all live decodes by at least one scheduling round.
    limits = []
    for start in range(0, len(outputs), width):
        group = outputs[start : start + width]
        owed = max(n - 1 - (len(group) - 1 - i) * interval for i, n in enumerate(group))
        limits.extend([interval] * (len(group) - 1))
        limits.append(max(interval, owed))
    return tuple(limits)


def plan(lengths, outputs):
    """Return a step allowance per admission, or () to use the default policy."""
    n = len(outputs)
    if n != len(lengths) or not 2 <= n <= 16:
        return ()
    if min(lengths) < 1024 or max(lengths) > 4096 or max(lengths) > 2 * min(lengths):
        return ()
    if min(outputs) <= 1 or max(outputs) > MAX_STEPS + 1 or max(outputs) > 2 * min(outputs):
        return ()
    # Interpolate T2048 and T4096. Include per-prompt overhead.
    prompts = [0.096 + 0.0000795 * t for t in lengths]
    base = forecast(prompts, outputs, (16,) * n)
    best, selected = 1.0, ()
    for width in (2, 4, 8):
        if n <= width:
            break
        for interval in (2, 4, 8):
            limits = limits_by_width(outputs, width, interval)
            proposal = forecast(prompts, outputs, limits)
            if (
                proposal.first <= base.first
                and proposal.active <= 0.97 * base.active
                and proposal.wall <= base.wall
                and proposal.last_start <= base.last_start
            ):
                score = proposal.active / base.active * (proposal.first / base.first)
                if score < best:
                    best, selected = score, limits
    return selected


class Admission:
    """A plan is valid only for the original ordered queue and one bounded insertion."""

    def __init__(self):
        self.queue = ()
        self.limits = ()
        self.limit = 0

    def allowance(self, running, waiting, default, issued):
        if issued:
            return self.limit or default
        self.limit = 0
        if not waiting or not running or len(running) + len(waiting) > 16 or default != 16:
            self.queue = ()
            return default
        if any(r.is_prefill_chunk or r.num_preemptions for r in running):
            self.queue = ()
            return default
        if any(r.num_computed_tokens or r.num_preemptions or r.status.name != "WAITING" for r in waiting):
            self.queue = ()
            return default
        pending = tuple(r.request_id for r in waiting)
        i = len(self.queue) - len(pending)
        if i < 1 or self.queue[i:] != pending or any(r.request_id not in self.queue[:i] for r in running):
            self.queue = ()
            if len(running) != 1 or running[0].num_output_tokens + running[0].num_output_placeholders > 1:
                return default
            batch = [running[0], *waiting]
            self.queue = (running[0].request_id, *pending)
            self.limits = plan([r.num_prompt_tokens for r in batch], [r.max_tokens for r in batch])
            i = 1
        if self.limits:
            self.limit = self.limits[i - 1]
        return self.limit or default
