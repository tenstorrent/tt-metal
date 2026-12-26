# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Audit completed τ³ runs with retained history, preserving the stock grader's incomplete status."""

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from score import wilson
from tau_probe import History, persona


def audit(out):
    run = json.loads((out / "run.json").read_text())
    assert run["suite"] == "tau"
    ids = run["tasks"]
    trials = defaultdict(list)
    counters = defaultdict(Counter)
    prompt_ids = {}
    history = History()
    bad = defaultdict(list)
    with (out / "replies.jsonl").open() as rows:
        for index, row in enumerate(map(json.loads, rows)):
            task = row["task"]
            if task == "probe":
                continue
            q = row["request"]
            msg = row.get("message", {})
            side = persona(q)
            counters[task]["calls"] += 1
            counters[task][side or "judge"] += 1
            if row.get("status") != 200:
                bad[task].append((index, side, "HTTP", row.get("status")))
                continue
            usage = row["usage"]
            n = usage["completion_tokens"]
            counters[task]["generated"] += n
            if "token_ids" in row:
                previous = prompt_ids.get(task, [])
                prefix = row["prompt_prefix_length"]
                assert 0 <= prefix <= len(previous)
                prompt_ids[task] = previous[:prefix] + row["prompt_suffix_ids"]
                assert len(prompt_ids[task]) == usage["prompt_tokens"] and len(row["token_ids"]) == n
                counters[task]["exact"] += 1
            assert q["temperature"] == (1 if side else 0)
            assert q["top_p"] == 0.95 and q["max_tokens"] == 65536 and not q.get("chat_template_kwargs")
            if not side:
                assert row["history_restored"] == 0
                continue
            full = copy.deepcopy(q)
            for m in full["messages"]:
                if m["role"] == "assistant":
                    m.pop("reasoning", None)
                    m.pop("reasoning_content", None)
            saved = history.restore(task, full)
            assert saved == row["history_restored"] and q == full, index
            history.save(task, full, msg)
            counters[task]["restored"] += saved
            # Every run starts with the same stock agent greeting.
            if side == "user" and len(q["messages"]) == 2:
                trials[task].append([])
            calls = [x["function"] for x in msg.get("tool_calls") or []]
            allowed = {x["function"]["name"] for x in q.get("tools") or []}
            counters[task]["undeclared"] += sum(x["name"] not in allowed for x in calls)
            content = msg.get("content")
            if not (calls or content):
                bad[task].append((index, side, row["finish_reason"], n, (row.get("token_ids") or [None])[-1]))
            # Ignore generated call IDs. Never put message text in the audit.
            identity = [side, q.get("seed"), usage["prompt_tokens"], n, msg.get("reasoning"), content, calls, saved]
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            trials[task][-1].append((q.get("seed"), n, digest))

    result = {}
    completed = defaultdict(list)
    attempted = Counter()
    unresolved = []
    total = Counter()
    for i, identifier in enumerate(ids):
        key = str(i)
        folder = out / key
        config = json.loads((folder / "request.json").read_text())
        seed = random.Random(config["seed"]).randint(0, 1000000)
        verdict = json.loads((folder / "outcome.json").read_text())
        assert verdict["id"] == identifier
        (sim,) = json.loads((folder / "tau/results.json").read_text())["simulations"]
        assert sim["seed"] == seed and sim["trial"] == 0 and sim["task_id"] == config["ids"][0]
        for attempt in trials[key]:
            assert all(k == seed for k, n, digest in attempt)
        attempted.update(["all", config["domain"]])
        reward = sim.get("reward_info")
        if reward is None:
            assert "error" in verdict
            unresolved.append(i)
        else:
            assert verdict["pass"] == bool(reward["reward"])
            for g in ["all", config["domain"]]:
                completed[g].append(verdict["pass"])
        counts = counters[key]
        total.update(counts)
        result[i] = dict(
            task=identifier,
            elapsed=verdict["elapsed"],
            solved=verdict.get("pass"),
            termination=sim["termination_reason"],
            reward=(reward or {}).get("reward_breakdown"),
            seed=seed,
            attempts=[dict(calls=len(a), generated=sum(n for _, n, _ in a)) for a in trials[key]],
            repeats=[a == trials[key][0] for a in trials[key][1:]],
            issues=bad[key],
            counts=counts,
        )
    return dict(
        status="incomplete" if unresolved else "complete",
        unresolved=unresolved,
        all_attempted_diagnostic={k: wilson(sum(completed[k]), n) for k, n in attempted.items()},
        completed_only={k: wilson(sum(v), len(v)) for k, v in completed.items()},
        counts=total,
        tasks=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.out), indent=2))
