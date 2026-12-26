# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Where a run's time and tokens went: `accounting.py --out before.json`, the run, `accounting.py --since before.json`."""

import json
import re
from pathlib import Path

from .client import adapter_stats, args, get, report

METRICS = {
    "prompt_tokens": "vllm:prompt_tokens_total",
    "cached_prompt_tokens": "vllm:prompt_tokens_cached_total",
    "generated_tokens": "vllm:generation_tokens_total",
    "preemptions": "vllm:num_preemptions_total",
    "queue_seconds": "vllm:request_queue_time_seconds_sum",
    "ttft_seconds": "vllm:time_to_first_token_seconds_sum",
    "requests": "vllm:time_to_first_token_seconds_count",
}


def read(port):
    text = get(port, "/metrics")
    values = {
        k: sum(float(x) for x in re.findall(rf"^{re.escape(m)}(?:{{[^}}]*}})? (\S+)$", text, re.M))
        for k, m in METRICS.items()
    }
    s = adapter_stats(port)
    flat = {f"adapter.{k}": v for k, v in s.get("counts", {}).items()}
    flat.update({f"adapter.{k}.s": v for k, v in s.get("seconds", {}).items()})
    flat.update({f"snapshots.{k}": v for k, v in s.get("snapshots", {}).items()})
    return dict(values, time=s.get("time", 0), **flat)


def summary(d):
    g = lambda k: d.get(f"adapter.{k}", 0)
    device, host = g("decode_steps_device_sampled"), g("decode_steps_host_sampled")
    steps = device + host
    return {
        "host_sampled_share_of_decode_steps": round(host / steps, 4) if steps else None,
        "decode_steps": steps,
        "mean_decode_rows": round(g("decode_rows") / steps, 2) if steps else None,
        "cached_share_of_prompt_tokens": (
            round(d["cached_prompt_tokens"] / d["prompt_tokens"], 4) if d["prompt_tokens"] else None
        ),
        "preemptions": d["preemptions"],
        "host_gap_ms_mean": {
            k.removeprefix("adapter."): round(1e3 * d[f"{k}.s"] / v, 3)
            for k, v in d.items()
            if k.startswith("adapter.host_gap") and not k.endswith(".s") and v
        },
        "prefill_seconds": round(g("prefill.s"), 2),
        "mean_queue_s": round(d["queue_seconds"] / d["requests"], 3) if d["requests"] else None,
    }


def main():
    ap = args(__doc__)
    ap.add_argument("--since", help="file written by an earlier call with --out")
    a = ap.parse_args()
    now = read(a.port)
    old = json.loads(Path(a.since).read_text())["raw"] if a.since else {}
    delta = {k: v - old.get(k, 0) for k, v in now.items()}
    report(a, dict(summary=summary(delta), delta=delta, raw=now))


if __name__ == "__main__":
    main()
