# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Quantify server work missing from the client log after a worker deadline."""

import argparse
import json
from pathlib import Path

from score import metric


def traffic(out):
    before, after = [out / (s + ".prom") for s in ("before", "after")]
    summary = json.loads((out / "summary.json").read_text())
    settings = json.loads((out / "run.json").read_text())
    score = json.loads((out / "score.json").read_text())
    elapsed = summary["seconds"]

    def delta(key):
        a, b = [metric(p, "vllm:" + key) for p in (before, after)]
        return b - a if a is not None and b is not None else None

    def finish(reason):
        def count(path):
            return sum(
                float(s.split()[-1])
                for s in path.read_text().splitlines()
                if s.startswith("vllm:request_success_total{") and f'finished_reason="{reason}"' in s
            )

        return count(after) - count(before)

    generation = delta("generation_tokens_total")
    prompts = delta("prompt_tokens_total")
    cached = delta("prompt_tokens_cached_total")
    submitted = summary.get("prefill_counters", {}).get("submitted_prompt_tokens")
    details = out / "response_summary.json"
    missing = None
    if details.exists():
        missing = json.loads(details.read_text())["counts"].get("unknown_cache", 0)
    return dict(
        wall_seconds=elapsed,
        capacity=settings["users"],
        served_total_tps=generation / elapsed if generation is not None else None,
        served_per_slot_tps=generation / elapsed / settings["users"] if generation is not None else None,
        client_logged_total_tps=score["generated"] / elapsed,
        client_logged_per_slot_tps=score["generated"] / elapsed / settings["users"],
        server_generated=generation,
        client_logged_generated=score["generated"],
        generated_delta=generation - score["generated"] if generation is not None else None,
        server_prompt=prompts,
        client_logged_prompt=score["prompts"],
        server_cached=cached,
        client_logged_cache_missing=missing,
        server_excess_prompt=submitted - (prompts - cached) if None not in (submitted, prompts, cached) else None,
        finished={reason: finish(reason) for reason in ("stop", "length", "abort", "error", "repetition")},
        timed_out=[i for i, _ in enumerate(settings["tasks"]) if (out / str(i) / "timeout").exists()],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(traffic(parser.parse_args().out), indent=2))
