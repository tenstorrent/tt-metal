# SPDX-License-Identifier: Apache-2.0
"""Independent greedy penalty checks and full-cap replays of failed API cases."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..eval.common import dump
from .check_server import server
from .launch import NAME
from .sweep import flags, settings


def send(base, endpoint, payload):
    request = Request(base + "/v1/" + endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=600) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode(errors="replace")) from error


def penalties(completion):
    """Find the decision boundary for a repeated token, then probe both sides.

    All probes are greedy with two allowed tokens. The initial prompt contains
    neither. Both receive a positive bias for the multiplicative penalty test.
    The first output stays fixed. The second output sees one occurrence of x
    and zero of y, so a 1.2 additive penalty should move the boundary by 1.2.
    """
    common = dict(model=NAME, seed=42, temperature=0.0, min_p=0.0, return_token_ids=True, ignore_eos=True)
    probe = completion(dict(common, prompt="The letters in the English alphabet are", max_tokens=16))
    choice = probe["choices"][0]
    context = list(choice["prompt_token_ids"])
    tokens = choice["token_ids"]
    for x, y in zip(tokens, tokens[1:]):
        if x != y and x not in context and y not in context:
            break
        context.append(x)
    else:
        raise RuntimeError("No adjacent novel tokens in the calibration response")

    trials = []

    def draw(delta, **params):
        payload = dict(
            common,
            prompt=context,
            allowed_token_ids=[x, y],
            max_tokens=2,
            logit_bias={str(x): 40.0 + delta, str(y): 40.0},
            **params,
        )
        reply = completion(payload)
        result = reply["choices"][0]
        pair = result["token_ids"]
        trials.append(dict(delta=delta, params=params, id=reply["id"], pair=pair))
        if result["prompt_token_ids"] != context or pair not in ([x, x], [x, y]):
            raise RuntimeError(f"Changed prompt, first token or allowed pair in {trials[-1]}")
        return pair[1]

    low, high = 0.0, 56.0
    if draw(low) != y or draw(high) != x:
        raise RuntimeError("Unable to bracket the greedy repetition boundary")
    for _ in range(10):
        mid = (low + high) / 2
        if draw(mid) == x:
            high = mid
        else:
            low = mid
    probes = {}
    for name, value in (("presence_penalty", 1.2), ("frequency_penalty", 1.2), ("repetition_penalty", 1.5)):
        delta = high + 0.4
        before = draw(delta)
        after = draw(delta, **{name: value})
        restored = draw(high + 1.6, **{name: value}) if value == 1.2 else None
        probes[name] = dict(
            value=value,
            baseline=before,
            penalized=after,
            raised_bias=restored,
            switched=before == x and after == y,
            restored=restored == x if restored is not None else None,
        )
    return dict(source=probe["id"], prompt=context, allowed=[x, y], bracket=[low, high], probes=probes, trials=trials)


def cases(source, cap, effort):
    grouped = json.loads((source / "api-evidence.json").read_text())
    for key, case in grouped.items():
        if case["status"] == "passed":
            continue
        requests = []
        for row in case["requests"]:
            path = source / "replies" / Path(row["file"]).name
            payload = json.loads(path.read_bytes())
            if payload.get("model") != NAME or "messages" not in payload:
                raise ValueError(f"Unexpected API request in {path}")
            # These are new diagnostics only. Keep omitted limits and larger
            # explicit limits. Preserve every explicit reasoning setting.
            if "max_tokens" in payload:
                payload["max_tokens"] = max(cap, payload["max_tokens"])
            if effort != "default":
                payload.setdefault("reasoning_effort", effort)
            requests.append((path.name, payload))
        yield key, case["group"], requests


def seed_matrix(source, chat, cap, effort, output):
    """Repeat the planned 32-way concurrency even if the suite cancelled unsent tasks.

    Construct fresh diagnostic requests from the prompt and sampling
    distribution. Never add synthetic requests to the suite's evidence.
    """
    for _, group, tasks in cases(source, cap, effort):
        if group != "test_non_uniform_seeding" or not tasks:
            continue
        template = {k: v for k, v in tasks[0][1].items() if k != "seed"}
        if any({k: v for k, v in payload.items() if k != "seed"} != template for _, payload in tasks):
            raise ValueError("The seed test used different prompts or sampling parameters")
        seeds = [s for i in range(1, 17) for s in (i, 0)]

        def probe(seed):
            try:
                data = chat(dict(template, seed=seed))
            except (RuntimeError, OSError) as exc:
                return dict(seed=seed, error=str(exc))
            choice = data["choices"][0]
            return dict(
                seed=seed,
                id=data["id"],
                finish=choice["finish_reason"],
                content=choice["message"].get("content"),
                reasoning=choice["message"].get("reasoning"),
                usage=data.get("usage"),
            )

        with ThreadPoolExecutor(max_workers=32) as pool:
            results = list(pool.map(probe, seeds))
        stats = {}
        for label, zero in (("zero", True), ("varied", False)):
            rows = [r for r in results if (r["seed"] == 0) == zero]
            texts = [r["content"].strip() for r in rows if r.get("content")]
            stats[label] = dict(
                requests=len(rows),
                errors=sum("error" in r for r in rows),
                visible=len(texts),
                unique=len(set(texts)),
                unique_reasoning=len({r["reasoning"] for r in rows if r.get("reasoning")}),
            )
        result = dict(template=template, observed_in_suite=len(tasks), counts=stats, probes=results)
        dump(output, result)
        print("Fresh seed matrix", stats, flush=True)
        return result
    return None


def replay(source, chat, cap, effort, output):
    def run(row):
        name, payload = row
        try:
            data = chat(payload)
        except (RuntimeError, OSError) as exc:
            return dict(original=name, error=str(exc))
        choice = data["choices"][0]
        message = choice["message"]
        return dict(
            original=name,
            seed=payload.get("seed"),
            id=data["id"],
            usage=data.get("usage"),
            cap=payload.get("max_tokens"),
            effort=payload.get("reasoning_effort"),
            content=message.get("content"),
            reasoning=message.get("reasoning"),
            finish=choice["finish_reason"],
            stop_reason=choice.get("stop_reason"),
            logprobs=bool((choice.get("logprobs") or {}).get("content")),
        )

    rows = {}
    for key, group, tasks in cases(source, cap, effort):
        if group == "test_non_uniform_seeding":
            with ThreadPoolExecutor(max_workers=32) as pool:
                results = list(pool.map(run, tasks))
        elif group == "test_penalties" and tasks:
            # The pinned test uses a worker per seed. Within that worker
            # the penalty request follows its baseline. Preserve request
            # order in the saved report even when workers finish out of order.
            pairs = {}
            for index, task in enumerate(tasks):
                pairs.setdefault(task[1].get("seed"), []).append((index, task))

            def pair(rows):
                return [(index, run(task)) for index, task in rows]

            with ThreadPoolExecutor(max_workers=5) as pool:
                finished = dict(item for batch in pool.map(pair, pairs.values()) for item in batch)
            results = [finished[i] for i in range(len(tasks))]
        else:
            results = list(map(run, tasks))
        info = dict(
            requests=len(results),
            errors=sum("error" in r for r in results),
            visible=sum(bool(r.get("content")) for r in results),
            unique=len({r["content"] for r in results if r.get("content")}),
        )
        if group == "test_non_uniform_seeding":
            for zero in (True, False):
                info["unique_zero" if zero else "unique_varied"] = len(
                    {
                        r["content"].strip()
                        for r in results
                        if r.get("content") and r.get("seed") is not None and (r["seed"] == 0) == zero
                    }
                )
        rows[key] = dict(counts=info, results=results)
        dump(output, rows)
        print("Full-cap diagnostic", key, info, flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=16, context=4096)
    p.add_argument(
        "source", type=Path, nargs="?", help="Previous check_api job. Omit to run only controlled penalties."
    )
    p.add_argument("--cap", type=int, default=1024)
    p.add_argument(
        "--effort",
        choices=("default", "high"),
        default="default",
        help="Preserve omitted reasoning settings or request the checkpoint's high effort when omitted",
    )
    args = p.parse_args()
    if not 1 <= args.cap < args.context:
        p.error("Expected a positive output cap below the server context")
    args.kv_tokens = args.kv_tokens or args.context * args.users
    with server([*flags(args), "--log-replies"], ready_timeout=args.ready_timeout, stats=Path("steps.jsonl")) as base:
        result = penalties(lambda body: send(base, "completions", body))
        dump(Path("penalties.json"), result)
        print("Controlled penalties", result["probes"], flush=True)
        if args.source:

            def chat(body):
                return send(base, "chat/completions", body)

            seed_matrix(args.source, chat, args.cap, args.effort, Path("full-seed.json"))
            replay(args.source, chat, args.cap, args.effort, Path("full-cap.json"))


if __name__ == "__main__":
    main()
