# SPDX-License-Identifier: Apache-2.0
"""CPU-only long-eval planning from recorded completions and tool pauses.

No network or model calls. Estimates exclude startup and verification, default to
2048-token scheduler slices without simultaneous prompt/decode work, and
ignore physical page loss by default. --swe-pressure models page retention
between turns and reports overcommit, without simulating preemption.
"""

import argparse
import array
import heapq
import json
import math
import random
import re
from collections import Counter, OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch

from ..tt.cache_size import BLOCK, SNAPSHOT_BYTES, CacheSize
from ..tt.dispatch import prompt_buckets
from ..tt.prefix.cache import PrefixCache
from .analyze import lines, read, stats, windows
from .scan import scan
from .trajectory import load_turns, overlap

# HTTP 1797594523 B2–16. Use 8.2 ms at B1 (device 7.7–8.0 ms).
# Allow a 6.5% step increase by 32K, bounded above for longer histories.
STEP_MS = {1: 8.2, 2: 10.4198, 4: 12.9752, 8: 16.6361, 16: 23.4491}
# Extension times, 1797596132. Interpolate at prefixes between 4K and 32K.
SUFFIX_MS = {128: (65.76, 78.89), 512: (124.65, 165.14), 2048: (330.48, 492.74)}


def step(count, context, baseline=STEP_MS):
    bucket = 1 << (count - 1).bit_length()
    return baseline[bucket] * 0.001 * (1 + 0.065 * min(1.6, max(0, (context - 128) / (32768 - 128))))


def profile(root, chunk, *, include_256=False, include_1024=False):
    """Load the suffix trials for each physical bucket from tt.bench_prompt."""
    costs = {}
    with (root / "output.log").open() as stream:
        for line in stream:
            if line.startswith("suffix {"):
                item = json.loads(line[7:])
                key = item["rows"], item["prefix"]
                if key in costs or not 0 < item["seconds"] < math.inf:
                    raise ValueError(f"Invalid suffix profile at {key}")
                costs[key] = item["seconds"] * 1000
    sizes = prompt_buckets(prefill_256=include_256, prefill_1024=include_1024, prefill_4096=chunk == 4096)
    prefixes = (4096, 32768, 65536) if (128, 65536) in costs else (4096, 32768)
    try:
        return {n: tuple(costs[n, prefix] for prefix in prefixes) for n in sizes if n <= chunk}
    except KeyError as exc:
        raise ValueError(f"Missing suffix profile for rows, prefix {exc}") from exc


def prefill(size, position=0, costs=SUFFIX_MS):
    values = costs[next(k for k in costs if k >= size)]
    small, large = values[:2]
    if len(values) == 3 and position > 32768:
        return 0.001 * (large + (values[2] - large) * min(1, (position - 32768) / 32768))
    return 0.001 * (small + (large - small) * min(1, max(0, (position - 4096) / (32768 - 4096))))


def calibrated_steps(*sources):
    """Use consecutive decode dispatches, excluding transitions and prompt interruptions.

    The HTTP trace supplies full B1 and B16 calls. GPQA supplies
    intermediate batches. Use occupied subsets when a full bucket
    contributes fewer than 64 steady intervals. Keep the original
    cost estimate for any bucket never occupied.
    """
    by_bucket = {b: [[0.0, 0], [0.0, 0]] for b in STEP_MS}
    for rows in sources:
        last = None
        run = 0
        for row in rows:
            if row["step"] != "decode" or row["reload"] or row["host"]:
                last = None
                run = 0
                continue
            b = row["bucket"]
            key = b, row["active"]
            if not (0 < key[1] <= b and b in by_bucket):
                raise ValueError("Invalid measured occupancy")
            if last and (last["bucket"], last["active"]) == key:
                run += 1
                elapsed = (row["start_ns"] - last["start_ns"]) * 1e-6
                if elapsed < 0:
                    raise ValueError("Non-monotonic step log")
                if run >= 3:
                    weight = step(b, last["context_max"]) * 1000 / STEP_MS[b]
                    for item in by_bucket[b][: 2 if key[1] == b else 1]:
                        item[0] += elapsed / weight
                        item[1] += 1
            else:
                run = 0
            last = row
    baseline, evidence = {}, {}
    for b, (all_rows, full) in by_bucket.items():
        total, n = full if full[1] >= 64 else all_rows
        baseline[b] = total / n if n else STEP_MS[b]
        evidence[b] = {"ms": round(baseline[b], 4), "intervals": n, "full": full[1]}
    return baseline, evidence


def gpqa(jobs, users, baseline=STEP_MS):
    """Admit another answer immediately on each completion."""
    queue = iter(jobs)
    total = tail = peak = prompts = 0
    live = []
    while True:
        while len(live) < users:
            item = next(queue, None)
            if item is None:
                break
            prompt, output = item
            live.append((prompt, output - 1))
            prompts += sum(prefill(min(2048, prompt - i), i) for i in range(0, prompt, 2048))
        if not live:
            break
        n = min(o for p, o in live)
        duration = n * step(len(live), max(p for p, o in live) + n / 2, baseline)
        total += duration
        if len(live) < users:
            tail += duration
        peak = max(peak, sum(p + n + BLOCK for p, o in live))
        live = [(p + n, o - n) for p, o in live if o > n]
    return dict(hours=(total + prompts) / 3600, peak_tokens=peak, underfilled_tail_s=tail, prefill_s=prompts)


def sample_gpqa(root, users, seed, repeats, sweep=None):
    data = [(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]) for r in lines(root / "gpqa10/tasks.jsonl")]
    if len(data) != 10 or any(o <= 0 for _, o in data):
        raise ValueError("Need 10 complete GPQA requests")
    rng = random.Random(seed)
    baseline, evidence = STEP_MS, None
    if sweep:
        baseline, evidence = calibrated_steps(lines(sweep / "steps.jsonl"), lines(root / "steps.jsonl"))
    results = [gpqa(rng.choices(data, k=198), users, baseline) for _ in range(repeats)]
    metrics = {}
    for key in results[0]:
        values = sorted(row[key] for row in results)
        metrics[key] = [round(values[int(q * (len(values) - 1))], 2) for q in (0.1, 0.5, 0.9)]
    return dict(
        source=str(root),
        users=users,
        samples=repeats,
        p10_median_p90=metrics,
        measurement=evidence,
        samples_over_589312=sum(r["peak_tokens"] > 589312 for r in results),
    )


def single_task(root):
    turns = load_turns(root, count=0)
    account = read(root / "accounting.json")
    previous = account["start_ns"]
    decode = True
    gaps = []
    for row in lines(root / "steps.jsonl", account["step_offset"]):
        if decode and row["step"] == "prefill":
            gaps.append((row["start_ns"] - previous) * 1e-9)
        previous = row["end_ns"]
        decode = row["step"] == "decode"
    if not turns or len(gaps) != len(turns) or any(g < 0 for g in gaps):
        raise ValueError("Use a single serial SWE trajectory with one prefill wave per turn")
    return [(gap, array.array("i", r["prompt"]), len(r["output"])) for gap, r in zip(gaps, turns, strict=True)]


def concurrent_tasks(account, manifest, rows, spans, token_log):
    """Read exact trajectories in one pass over the token log.

    Within a task, the recorded time between turns includes tool work.
    Worker identities are not logged. Match each new task's first arrival
    to the oldest available worker, including its container setup cost.
    """
    workers = manifest["workers"]
    names = [r["id"] for r in manifest["tasks"]]
    if not names or len(set(names)) != len(names) or not 1 <= workers <= 16:
        raise ValueError("Invalid task list or concurrency")
    arrivals = {r["id"]: r for r in spans}
    selected = {r["id"]: r for r in rows}
    if (
        set(selected) != set(arrivals)
        or None in selected
        or len(selected) != len(rows)
        or len(arrivals) != len(spans)
        or {r["task"] for r in rows} != set(names)
    ):
        raise ValueError("Incomplete or ambiguous task captures")
    tokens = {}
    for data in token_log:
        rid = data["id"]
        if rid not in selected:
            continue
        if rid in tokens or len(data["outputs"]) != 1:
            raise ValueError(f"Expected one token record for {rid}")
        r = selected[rid]
        prompt, output = data["prompt"], data["outputs"][0]
        if (
            not prompt
            or not output
            or (len(prompt), len(output)) != (r["prompt"], r["output"])
            or any(type(t) is not int or not 0 <= t < 262144 for part in (prompt, output) for t in part)
        ):
            raise ValueError(f"Invalid prompt or completion for {rid}")
        tokens[rid] = (array.array("i", prompt), len(output))
    if tokens.keys() != selected.keys():
        raise ValueError("Missing token log entries")
    by_task = {k: [] for k in names}
    for span in sorted(spans, key=lambda s: s["start"]):
        by_task[selected[span["id"]]["task"]].append(span)
    free = [account["start_ns"]] * workers
    result = []
    for task in sorted(by_task.values(), key=lambda t: t[0]["start"]):
        previous = heapq.heappop(free)
        records = []
        for span in task:
            if not span["sidecar"] or not previous <= span["start"] <= span["end"] <= account["end_ns"]:
                raise ValueError(f"Invalid tool or worker times for {span['id']}")
            records.append(((span["start"] - previous) * 1e-9, *tokens.pop(span["id"])))
            previous = span["end"]
        heapq.heappush(free, previous)
        result.append(records)
    return result


def account_rejections(root, folder, rows, spans):
    """Separate terminal HTTP 400s from generation in a SWE timing projection.

    Preserve all valid turns and require independent proof of each rejected
    prompt. Do not invent tokens for the missing continuation. The scan,
    timing and scoring reports always retain the original HTTP attempts.
    """
    rejected = []
    errors = [r for r in rows if r["id"] is None]
    if not errors:
        raise ValueError("No rejected HTTP requests to account for")
    replies = root / "replies"
    flags = read(root / "server.json")["flags"]
    context = int(flags[flags.index("--context") + 1])
    dataset = read(folder / "agent_dataset/test.json")
    problems = {item["instance_id"]: item["problem_statement"] for item in dataset}
    rejected_tasks = set()
    times = Counter((s["start"], s["end"], s["sidecar"]) for s in spans if s["id"] is None)
    successful = {s["id"]: s["end"] for s in spans if s["id"] is not None}
    for row in errors:
        path = replies / row["body"]
        task = row["task"]
        body = read(path)
        error = body.get("error", {})
        timing = read(path.with_suffix(".timing"))
        start, end = timing["start_ns"], timing["end_ns"]
        stamp = (start, end, True)
        request = read(path.with_suffix(".request"))
        first = next((m.get("content") for m in request["messages"] if m["role"] == "user"), None)
        matched = [name for name, text in problems.items() if text and isinstance(first, str) and text in first]
        match = re.fullmatch(
            r"This model's maximum context length is (\d+) tokens\. However, your prompt contains (\d+) input tokens, "
            r"which exceeds this limit even without any output tokens\. Please reduce the length of the input prompt\. "
            r"\(parameter=input_tokens, value=(\d+)\)",
            error.get("message", ""),
        )
        if (
            matched != [task]
            or task in rejected_tasks
            or "api_error" not in row["flags"]
            or set(body) != {"error"}
            or error.get("type") != "BadRequestError"
            or error.get("code") != 400
            or error.get("param") != "input_tokens"
            or not match
            or int(match[1]) != context
            or int(match[2]) <= context
            or match[2] != match[3]
            or row["output"] is not None
            or row["prompt"] is not None
            or row["finish"] is not None
            or start > end
            or times[stamp] != 1
        ):
            raise ValueError(f"Unverified rejection {path}")
        info = read(folder / "agent" / task / (task + ".traj.json"))["info"]
        previous = [successful[r["id"]] for r in rows if r["task"] == task and r["id"] is not None]
        if (
            info["exit_status"] != "ContextWindowExceededError"
            or info.get("submission")
            or not previous
            or max(previous) > start
        ):
            raise ValueError(f"Expected terminal rejection without a submission for {task}")
        rejected_tasks.add(task)
        del times[stamp]
        rejected.append(
            dict(task=task, prompt=int(match[2]), context=context, body=path.name, http_s=(end - start) * 1e-9)
        )
    if times:
        raise ValueError("Unmatched HTTP rejection timings")
    return rejected


def recorded_tasks(root, *, rejections=None):
    """Match concurrent tool delays to unique HTTP request IDs on each task."""
    account = read(root / "accounting.json")
    if account["task"] in ("swe100", "swe10"):
        manifest = read(root / account["task"] / "manifest.json")
        catalog = scan(root)
        expected = 100 if account["task"] == "swe100" else 10
        if (
            catalog["task_set"] != account["task"]
            or catalog["tasks"] != expected
            or catalog["missing_tasks"]
            or catalog["missing_captures"]
        ):
            raise ValueError(f"Require a complete {expected}-task run")
        rows, spans = catalog["rows"], windows(root, {})
        if rejections is not None:
            rejections.extend(account_rejections(root, root / account["task"], rows, spans))
            rows = [r for r in rows if r["id"] is not None]
            spans = [s for s in spans if s["id"] is not None]
        return concurrent_tasks(account, manifest, rows, spans, lines(root / "token-ids.jsonl"))
    if rejections is not None:
        raise ValueError("Terminal rejection accounting needs a concurrent SWE evaluation")
    if account["task"] != "swe-short":
        return [single_task(root)]
    spans = {r["id"]: r for r in windows(root, {})}
    catalog = scan(root)
    tasks = sorted({r["task"] for r in catalog["rows"] if r["task"]})
    if len(tasks) != 2 or catalog["missing_tasks"]:
        raise ValueError("Need both short SWE task trajectories")
    result = []
    for task in tasks:
        previous = account["start_ns"]
        records = []
        for turn in load_turns(root, task, 0):
            span = spans[turn["id"]]
            if not span["sidecar"] or span["start"] < previous:
                raise ValueError("Need ordered HTTP sidecars for each agent")
            records.append(((span["start"] - previous) * 1e-9, array.array("i", turn["prompt"]), len(turn["output"])))
            previous = span["end"]
        result.append(records)
    return result


def interruptions(rows):
    """Use B1/B2 positions to identify continuing requests across prefill gaps.

    Start times are host submissions. They can span asynchronous device work.
    """
    previous = None
    pending = []
    backlog = 0
    interrupted = 0
    gaps = []
    adjacent = []
    first = []
    for item in rows:
        if item["step"] == "prefill":
            backlog += 1
            last_prefill = item["end_ns"]
            for end, final in zip(item["ends"], item["final"], strict=True):
                if final:
                    pending.append((end, item["end_ns"]))
            continue
        if item["active"] not in (1, 2):
            raise ValueError("Only one or two simultaneous SWE-short decode requests are supported")
        contexts = [item["context_min"], item["context_max"]][: item["active"]]
        if backlog and previous and any(c + 1 in contexts for c in previous[0]):
            gaps.append((item["start_ns"] - previous[1]) * 1e-6)
            interrupted += backlog
        if pending:
            for n, end_ns in pending:
                if n not in contexts:
                    raise ValueError("Missing first decode position")
                dt = (item["start_ns"] - end_ns) * 1e-6
                first.append(dt)
                if end_ns == last_prefill:
                    adjacent.append(dt)
        previous = contexts, item["start_ns"]
        pending.clear()
        backlog = 0
    if pending:
        raise ValueError("Unfinished final prompt")
    return dict(
        interleaved_prefills=interrupted,
        decode_gaps_ms=stats(gaps),
        total_gap_ms=sum(gaps),
        first_decode_ms=stats(first),
        adjacent_ms=stats(adjacent),
    )


class IDs:
    """Weak-referenceable scheduler owner retained through request completion."""

    def __init__(self, prompt, job):
        self.data = array.array("i", prompt)
        self.data[0] = (self.data[0] + job) % 262144

    def __getitem__(self, k):
        return self.data[k]

    def __len__(self):
        return len(self.data)


def delays(groups, budget):
    """Replay a fixed admission order. Each chunk includes its final snapshot tail.

    Each group ended in a decode. Project extra decode opportunities at
    slice boundaries, ignoring feedback from those steps to arrival order.
    """
    pauses, first = [], []
    extra = 0
    for group in groups:
        for offset in range(0, len(group), budget):
            part = group[offset : offset + budget]
            remaining = 0
            for duration, final, _ in reversed(part):
                if final:
                    first.append(remaining)
                remaining += duration
            if part[0][2]:
                pauses.append(remaining)
                extra += offset > 0
    return dict(
        extra_transitions=extra,
        interrupted_s=sum(pauses),
        pause_s=stats(pauses),
        first_decode_wait_s=stats(first),
    )


class RetainedPages:
    """Simplified physical page pool for trajectories with distinct prefixes.

    Reserve the complete generation and a guard page when a turn starts.
    A released trajectory leaves its pages at the back of the free queue.
    vLLM releases the tail first, so reclaimed pages reduce the number of
    reusable prompt pages only after exhausting its private suffix.
    """

    def __init__(self, users, tokens=524288):
        self.slots = CacheSize(tokens, users).slots // BLOCK - 1
        self.live = {}
        self.free = OrderedDict()
        self.used = self.retained = self.peak = self.over = 0

    def available(self, job, turn):
        return self.free.get((job, turn - 1), (0, 0))[1] * BLOCK

    def reserve(self, job, turn, prompt, output, hit):
        assert job not in self.live and hit % BLOCK == 0
        previous = job, turn - 1
        pages, shareable = self.free.get(previous, (0, 0))
        assert hit <= shareable * BLOCK
        touched = hit // BLOCK
        if pages > touched:
            # Only the latest prompt for this trajectory remains eligible.
            # Leave older untouched pages at their current eviction order.
            self.free[previous] = (pages - touched, 0)
        elif pages:
            del self.free[previous]
        self.retained -= touched
        n = math.ceil((prompt + output - 1) / BLOCK) + 1
        self.live[job] = (turn, n, prompt // BLOCK)
        self.used += n
        self.peak = max(self.peak, self.used)
        self.over += self.used > self.slots
        self._evict()

    def release(self, job):
        turn, n, shareable = self.live.pop(job)
        self.used -= n
        self.free[job, turn] = (n, shareable)
        self.retained += n
        self._evict()

    def _evict(self):
        # Above capacity, charge all remaining live pages and record
        # pressure. A real scheduler would defer or preempt a request.
        while self.free and self.used + self.retained > self.slots:
            key = next(iter(self.free))
            n, shareable = self.free[key]
            victims = min(n, self.used + self.retained - self.slots)
            self.retained -= victims
            if victims == n:
                del self.free[key]
            else:
                self.free[key] = (n - victims, min(shareable, n - victims))


def scaled_prompts(tasks, scale):
    """Stress prompt growth without changing shared-prefix structure or output counts."""
    if scale == 1:
        return tasks
    interval = {1.25: 4, 1.5: 2}[scale]

    def expand(prompt):
        return array.array("i", (token for i, token in enumerate(prompt, 1) for _ in range(1 + (i % interval == 0))))

    return [[(delay, expand(prompt), output) for delay, prompt, output in task] for task in tasks]


class Agents:
    def __init__(
        self,
        tasks,
        users,
        slots,
        seed=0,
        count=100,
        *,
        chunk=2048,
        costs=SUFFIX_MS,
        pressure=False,
        kv_tokens=524288,
        baseline=STEP_MS,
        retire=False,
        consumed=False,
    ):
        if retire and not (
            pressure and users == 8 and slots == 32 and chunk == 2048 and tuple(costs) == (128, 512, 1024, 2048)
        ):
            raise ValueError("The B8 retirement replay needs pressure, 32 slots and 128,512,1024,2048 physical traces")
        self.chunk, self.costs = chunk, costs
        self.groups, self.slices = [], []
        self.active = Counter()
        self.tasks, self.users = tasks, users
        self.limits = [[overlap(t[i - 1][1], p) if i else 0 for i, (_, p, o) in enumerate(t)] for t in tasks]
        self.pool = RetainedPages(users, kv_tokens) if pressure else None
        self.baseline = baseline
        self.kv_tokens = kv_tokens
        self.cache = PrefixCache(
            SimpleNamespace(capacity=slots, copy=lambda *a, **k: None), retire=retire, consumed=consumed
        )
        self.queue = list(range(count))
        self.rng = random.Random(seed)
        self.rng.shuffle(self.queue)
        self.pending, self.wait, self.live, self.owners = {}, {}, {}, {}
        self.time = self.peak = 0
        self.stats = Counter()
        for lane in range(users):
            self.advance(lane)

    def task(self, job):
        return self.tasks[job % len(self.tasks)]

    def advance(self, lane):
        self.cache.release(lane)
        self.owners.pop(lane, None)
        if lane in self.pending:
            job, index = self.pending[lane]
            if self.pool is not None:
                self.pool.release(job)
            index += 1
            if index == len(self.task(job)):
                del self.pending[lane]
        if lane not in self.pending:
            if not self.queue:
                return
            job, index = self.queue.pop(), 0
        delay = self.task(job)[index][0]
        self.pending[lane] = (job, index)
        self.wait[lane] = self.time + delay * (0.95 + self.rng.random() * 0.10)

    def tick(self, duration, kind):
        self.time += duration
        self.stats[kind] += duration
        if len(self.pending) < self.users:
            self.stats["tail_s"] += duration

    def admit(self, lane):
        job, index = self.pending[lane]
        del self.wait[lane]
        task = self.task(job)
        _, prompt, output = task[index]
        self.owners[lane] = owner = IDs(prompt, job)
        tokens = torch.frombuffer(owner.data, dtype=torch.int32)
        limit = self.limits[job % len(self.tasks)][index]
        available = limit
        if self.pool is not None:
            available = min(available, self.pool.available(job, index))
            self.stats["missing_physical_tokens"] += limit - available
            self.stats["missing_physical_turns"] += available < limit
        position = self.cache.clip(owner, available)
        if self.pool is not None:
            self.pool.reserve(job, index, len(prompt), output, position)
        if position:
            self.cache.restore(lane, tokens[:position])
        self.stats["prompt"] += len(prompt)
        self.stats["output"] += output
        self.stats["lost_hits"] += limit - position
        self.stats["misses"] += position < limit
        while position < len(prompt):
            start = self.time
            end = min(position + self.chunk, len(prompt))
            boundary = self.cache.boundary(end, end == len(prompt))
            if position < boundary:
                self.cache.save(lane, tokens[:boundary])
                self.tick(prefill(boundary - position, position, self.costs), "prefill_s")
                position = boundary
            if position < end:
                self.tick(prefill(end - position, position, self.costs), "prefill_s")
            self.slices.append((self.time - start, end == len(prompt), bool(self.live)))
            position = end
        self.live[lane] = (len(prompt), output - 1)

    def run(self):
        while self.pending:
            first = min(self.wait, key=self.wait.get, default=None)
            if first is not None:
                if not self.live and self.wait[first] > self.time:
                    self.tick(self.wait[first] - self.time, "idle_s")
                if self.wait[first] <= self.time:
                    self.admit(first)
                    continue
            dt = step(len(self.live), max(p for p, o in self.live.values()), self.baseline)
            n = min(o for p, o in self.live.values())
            if first is not None:
                n = min(n, math.ceil((self.wait[first] - self.time) / dt))
            if self.slices:
                self.groups.append(self.slices)
                self.slices = []
            self.active[len(self.live)] += n * dt
            self.tick(n * dt, "decode_s")
            size = sum(p + n + BLOCK for p, o in self.live.values())
            self.peak = max(self.peak, size)
            if size > self.kv_tokens:
                self.stats["over_requested_s"] += n * dt
            if size > 524288:
                self.stats["over_524288_s"] += n * dt
            for lane, (p, o) in list(self.live.items()):
                if n == o:
                    del self.live[lane]
                    self.advance(lane)
                else:
                    self.live[lane] = (p + n, o - n)
        assert not self.cache.pins
        if self.pool is not None:
            assert not self.pool.live and not self.pool.used
            assert self.pool.retained == sum(n for n, _ in self.pool.free.values())
            self.stats["peak_reserved_tokens"] = self.pool.peak * BLOCK
            self.stats["overcommitted_turns"] = self.pool.over
        slots = self.cache.store.capacity
        assert len(self.cache.slots) + len(self.cache.free) == slots
        return dict(
            users=self.users,
            slots=slots,
            kv_tokens=self.kv_tokens,
            snapshot_mib=slots * SNAPSHOT_BYTES / 2**20,
            restored=self.cache.reused,
            retired_pins=self.cache.retired,
            consumed=self.cache.consumed,
            skipped=self.cache.skipped,
            peak_tokens=self.peak,
            hours=self.time / 3600,
            chunk=self.chunk,
            active_decode_s=self.active,
            interleave={n: delays(self.groups, n) for n in (1, 2, 4)},
            **self.stats,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpqa", type=Path, nargs="+")
    p.add_argument("--gpqa-sweep", type=Path, help="Use decode intervals from this HTTP sweep and each GPQA-10 log")
    p.add_argument("--swe", type=Path, nargs="+", help="Serial SWE jobs or a simultaneous swe-short job")
    p.add_argument("--users", type=int, nargs="+", choices=range(1, 17))
    p.add_argument("--slots", type=int, nargs="+", default=[16, 24, 32], choices=range(1, 33))
    p.add_argument("--swe-pressure", action="store_true", help="Model physical prompt page loss in a finite KV pool")
    p.add_argument("--swe-kv", type=int, choices=(524288, 884736, 983040))
    p.add_argument("--swe-steps", type=Path, nargs="+", help="Jobs supplying per-bucket decode intervals")
    p.add_argument("--swe-short-profile", type=Path, help="Supply the extra 1024-row bucket using a separate job")
    p.add_argument(
        "--swe-prompt-scale",
        type=float,
        nargs="+",
        choices=(1, 1.25, 1.5),
        default=[1],
        help="Stress prompt lengths while preserving shared prefixes",
    )
    policy = p.add_mutually_exclusive_group()
    policy.add_argument(
        "--swe-consumed", action="store_true", help="Prefer evicting unpinned prompts after successful reuse"
    )
    policy.add_argument(
        "--swe-retire", action="store_true", help="Model the B8/32-slot single-reader retirement experiment"
    )
    p.add_argument("--swe-256", action="store_true", help="Use the measured 256-row physical trace")
    p.add_argument("--swe-1024", action="store_true", help="Use the measured 1024-row physical trace")
    p.add_argument("--swe-chunk", type=int, choices=(2048, 4096), default=2048)
    p.add_argument("--swe-profile", type=Path, help="tt.bench_prompt job directory with 4K and 32K suffix trials")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=120)
    args = p.parse_args()
    if args.swe_kv and not args.swe_pressure:
        p.error("--swe-kv requires --swe-pressure")
    if args.swe_steps and not args.swe:
        p.error("--swe-steps requires --swe")
    if args.swe_short_profile and not (args.swe and args.swe_profile and args.swe_chunk == 4096 and args.swe_1024):
        p.error("Use --swe-short-profile with a 4096-row SWE profile and --swe-1024")
    if args.swe_consumed and not args.swe:
        p.error("--swe-consumed requires a SWE run")
    if args.swe_retire and not (
        args.swe_pressure
        and (args.users or [8]) == [8]
        and args.slots == [32]
        and args.swe_1024
        and not args.swe_256
        and args.swe_chunk == 2048
    ):
        p.error(
            "--swe-retire requires --swe-pressure --users 8 --slots 32 --swe-1024 with 2048-token chunks and no 256-row trace"
        )
    if (args.swe_pressure or args.swe_prompt_scale != [1]) and not args.swe:
        p.error("Physical pressure and prompt scaling require a SWE run")
    if (args.swe_chunk == 4096 or args.swe_256 or args.swe_1024) and not args.swe_profile:
        p.error("Select --swe-profile with the requested suffix trials")
    if args.samples < 1 or not (args.gpqa or args.swe):
        p.error("Supply job directories and a positive sample count")
    for root in args.gpqa or []:
        for users in args.users or [8, 16]:
            print(json.dumps(sample_gpqa(root, users, args.seed, args.samples, args.gpqa_sweep)))
    if args.swe:
        baseline = STEP_MS
        if args.swe_steps:
            baseline, evidence = calibrated_steps(*(lines(root / "steps.jsonl") for root in args.swe_steps))
            print(json.dumps(dict(measurement=evidence)))
        costs = (
            profile(
                args.swe_profile,
                args.swe_chunk,
                include_256=args.swe_256,
                include_1024=args.swe_1024 and not args.swe_short_profile,
            )
            if args.swe_profile
            else SUFFIX_MS
        )
        if args.swe_short_profile:
            costs[1024] = profile(args.swe_short_profile, 2048, include_1024=True)[1024]
            costs = dict(sorted(costs.items()))
        tasks = []
        for root in args.swe:
            tasks.extend(recorded_tasks(root))
            account = read(root / "accounting.json")
            if account["task"] == "swe-short":
                print(
                    json.dumps(
                        dict(source=str(root), **interruptions(lines(root / "steps.jsonl", account["step_offset"])))
                    )
                )
        for scale in args.swe_prompt_scale:
            measured = scaled_prompts(tasks, scale)
            for users in args.users or [8]:
                for slots in args.slots:
                    result = Agents(
                        measured,
                        users,
                        slots,
                        args.seed,
                        chunk=args.swe_chunk,
                        costs=costs,
                        pressure=args.swe_pressure,
                        baseline=baseline,
                        kv_tokens=args.swe_kv or 524288,
                        retire=args.swe_retire,
                        consumed=args.swe_consumed,
                    ).run()
                    print(json.dumps(dict(suffix_ms=costs, prompt_scale=scale, **result)), flush=True)


if __name__ == "__main__":
    main()
