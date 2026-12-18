# SPDX-License-Identifier: Apache-2.0
"""Exact non-streaming agent token capture and replay manifests."""

import hashlib
import json
from functools import wraps
from pathlib import Path

from .analyze import lines
from .scan import scan


def install_token_log(cls, path=None, *, timings=None):
    """Observe final engine output before vLLM splits reasoning and tool calls."""
    original = cls.chat_completion_full_generator
    if getattr(original, "_nemo_token_log", False):
        return

    @wraps(original)
    async def logged(self, request, result_generator, request_id, *args, **kwargs):
        async def observe():
            async for result in result_generator:
                if result.finished:
                    stats = getattr(result, "metrics", None)
                    if timings is not None and stats is not None:
                        # first_token_latency uses the frontend clock.
                        # Subtract monotonic core timestamps only in pairs.
                        timing = dict(
                            id=request_id,
                            ttft_s=stats.first_token_latency,
                            queue_s=stats.scheduled_ts - stats.queued_ts,
                            prefill_s=stats.first_token_ts - stats.scheduled_ts,
                            decode_s=stats.last_token_ts - stats.first_token_ts,
                            preemptions=stats.num_preemptions,
                            corrupted=stats.is_corrupted,
                        )
                        with timings.open("a") as f:
                            f.write(json.dumps(timing) + "\n")
                    if path is not None:
                        record = dict(
                            id=request_id,
                            prompt=list(map(int, result.prompt_token_ids)),
                            outputs=[list(map(int, r.token_ids)) for r in result.outputs],
                        )
                        with path.open("a") as f:
                            f.write(json.dumps(record, separators=(",", ":")) + "\n")
                yield result

        return await original(self, request, observe(), request_id, *args, **kwargs)

    logged._nemo_token_log = True
    cls.chat_completion_full_generator = logged


def options(parser):
    parser.add_argument("--load-log", type=Path, help="Completed SWE serving.evaluate job with token logging")
    parser.add_argument("--task-id", help="Select one recorded SWE task")
    parser.add_argument("--turn-count", type=int, default=3, help="Maximum recorded turns per task, zero for all")


def load_turns(root, task=None, count=3):
    """Use real prompt and completion IDs. Re-tokenization of chat text is lossy."""
    if count < 0:
        raise ValueError("Turn count must be nonnegative")
    report = scan(root)
    if not report["task_set"].startswith("swe"):
        raise ValueError("Expected an agent run")
    rows = report["rows"]
    available = {r["task"] for r in rows if r["task"]}
    if not task and len(available) == 1:
        task = next(iter(available))
    if task not in available:
        raise ValueError(f"Select one --task-id from {sorted(available)}")
    selected = [r for r in rows if r["task"] == task]
    if count:
        selected = selected[:count]
    by_id = {row["id"]: row for row in selected}
    if len(by_id) != len(selected) or None in by_id:
        raise ValueError("Missing or ambiguous task response IDs")
    tokens = {}
    for data in lines(root / "token-ids.jsonl"):
        rid = data["id"]
        if rid in by_id:
            if rid in tokens:
                raise ValueError(f"Duplicate token record {rid}")
            tokens[rid] = data
    turns = []
    for row in selected:
        rid = row["id"]
        if rid not in tokens:
            raise ValueError(f"Missing token record {rid}. Run the short SWE job with token logging enabled")
        data = tokens[rid]
        prompt = data["prompt"]
        (output,) = data["outputs"]
        if not prompt or not output or len(prompt) != row["prompt"] or len(output) != row["output"]:
            raise ValueError(f"Token counts differ from the server reply at {rid}")
        if not all(type(i) is int and 0 <= i < 262144 for seq in (prompt, output) for i in seq):
            raise ValueError(f"Invalid token ID in {rid}")
        turns.append(dict(id=rid, prompt=prompt, output=output))
    return turns


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def overlap(previous, current):
    """Conservative shared, complete KV pages up to the prior prompt's end."""
    shared = next((i for i, (a, b) in enumerate(zip(previous, current)) if a != b), min(len(previous), len(current)))
    return min(shared, len(current) - 1) // 32 * 32
