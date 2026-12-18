# SPDX-License-Identifier: Apache-2.0
"""Attach per-request evidence to a completed API parameter suite."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..eval.common import dump


def evidence(directory, report):
    """Match the local fixture's wall-clock intervals to the middleware request start time."""
    replies = []
    for path in sorted((directory / "replies").glob("*.request")):
        seconds = int(path.stem.split("-")[0]) / 1e9
        try:
            sent = json.loads(path.read_bytes())
            data = json.loads(path.with_suffix(".body").read_bytes())
        except (OSError, ValueError):
            replies.append((seconds, {"file": path.name, "incomplete": True}))
            continue
        replies.append((seconds, summary(path, sent, data)))
    result = {}
    for group, tests in report["results"].items():
        for test in tests:
            start = datetime.fromisoformat(test["test_start_ts"]).timestamp()
            end = datetime.fromisoformat(test["test_end_ts"]).timestamp()
            result[test["test_node_name"]] = dict(
                group=group, status=test["status"], requests=[r for t, r in replies if start <= t <= end]
            )
    return result


def summary(path, sent, data):
    choices = data.get("choices", [])
    return dict(
        file=path.name,
        id=data.get("id"),
        error=data.get("error"),
        seed=sent.get("seed"),
        cap=sent.get("max_tokens"),
        usage=data.get("usage"),
        finish=[c.get("finish_reason") for c in choices],
        visible_chars=[len(c["message"].get("content") or "") for c in choices],
    )


def replay(directory, base, groups):
    """Repeat failed short-cap checks, allowing space for reasoning. Leave the suite verdict unchanged."""

    def one(record):
        original = directory / "replies" / record["file"]
        payload = json.loads(original.read_bytes())
        payload["max_tokens"] = 512
        request = Request(
            f"{base}/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urlopen(request, timeout=180) as response:
                data = json.load(response)
        except HTTPError as error:
            return dict(original=record["file"], error=error.read().decode(errors="replace"))
        except OSError as error:
            return dict(original=record["file"], error=str(error))
        choice = data["choices"][0]
        return dict(
            original=record["file"],
            seed=payload.get("seed"),
            id=data["id"],
            finish=choice["finish_reason"],
            content=choice["message"].get("content"),
            usage=data.get("usage"),
        )

    for name, group in groups.items():
        if group["status"] == "passed" or group["group"] not in (
            "test_coherence_verbatim_echo",
            "test_non_uniform_seeding",
        ):
            continue
        records = [r for r in group["requests"] if r.get("cap") in (32, 50)]
        if not records:
            continue
        with ThreadPoolExecutor(max_workers=32) as pool:
            rerun = list(pool.map(one, records))
        counts = dict(requests=len(rerun), visible=sum(bool(row.get("content")) for row in rerun))
        for zero in (True, False):
            unique = {
                r["content"].strip()
                for r in rerun
                if r.get("content") and r["seed"] is not None and (r["seed"] == 0) == zero
            }
            counts["unique_zero" if zero else "unique_varied"] = len(unique)
        dump(directory / f"diagnostic-{name}.json", dict(cap=512, counts=counts, results=rerun))
        print("Higher cap diagnostic", name, counts, flush=True)


if __name__ == "__main__":
    root = Path.cwd()
    suite = json.loads((root / "parameter_report_vllm_chat_completions.json").read_text())
    dump(root / "api-evidence.json", evidence(root, suite))
