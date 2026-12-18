# SPDX-License-Identifier: Apache-2.0
"""Rebuild the API table from upstream verdicts, HTTP bodies and independent probes."""

import argparse
import json
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(directory, row):
    path = directory / "replies" / row["file"]
    if path.parent != directory / "replies":
        raise ValueError("Unexpected reply path")
    sent = read(path)
    got = read(path.with_suffix(".body"))
    if got.get("id") != row["id"] or not row["id"] or got.get("error"):
        raise ValueError(f"Uncorrelated reply {path}")
    choices = got["choices"]
    assert [c["finish_reason"] for c in choices] == row["finish"]
    assert [c.get("stop_reason") for c in choices] == row["stop_reason"]
    assert row["usage"] == got["usage"] and row["seed"] == sent.get("seed")
    return sent, choices[0]["message"]


def visible(m):
    return (m.get("content") or "").strip()


def text(m):
    return (m.get("reasoning") or "") + (m.get("content") or "")


def full(row):
    return row["finish"] == ["length"] and row["usage"]["completion_tokens"] == row["cap"]


def explain(directory, key, group, failure, penalty):
    requests = group["requests"]
    actual = [verify(directory, r) for r in requests]
    if not failure:
        return "Passed", "1 response" if len(requests) == 1 else f"{len(requests)} responses"
    unknown = ("Needs investigation", failure.removeprefix("Traceback:").strip().splitlines()[0][:95].replace("|", " "))
    kind = group["group"]
    path = directory / f"diagnostic-{key}.json"
    if kind == "test_penalties":
        name = key.split("[")[1].split("-")[0]
        values = {}
        empty = [[], []]
        for r, (sent, msg) in zip(requests, actual, strict=True):
            use = int(name in sent)
            seed = sent["seed"]
            assert (use, seed) not in values
            values[use, seed] = text(msg)
            if not visible(msg):
                if not full(r) or not msg.get("reasoning"):
                    return unknown
                empty[use].append(seed)
        changed = sum(values[0, k] != values[1, k] for use, k in values if not use)
        labels = [" ".join(map(str, sorted(seeds))) or "none" for seeds in empty]
        probe = penalty["probes"][name]
        if (
            len(values) == 10
            and changed == 5
            and probe["switched"]
            and (probe["restored"] or name == "repetition_penalty")
            and any(empty)
            and "empty reply" in failure
        ):
            return "Visible answer required", f"Capped seeds {labels[0]} / {labels[1]}. All 5 pairs changed."
        return unknown
    if not path.is_file():
        return unknown
    diagnostic = read(path)
    if kind == "test_stop" and len(requests) == len(diagnostic) == 1:
        result = diagnostic[0]
        row = requests[0]
        stop = row["stop_reason"][0]
        if (
            stop in actual[0][0]["stop"]
            and row["finish"] == ["stop"]
            and not visible(actual[0][1])
            and "NoneType" in failure
            and result["exact_prefix"]
            and text(result["baseline"]).startswith(text(result["stopped"]) + stop)
        ):
            return "Visible answer required", f"Stopped on `{stop}` in reasoning. Exact prefix with fixed seed."
    if kind not in ("test_coherence_verbatim_echo", "test_non_uniform_seeding"):
        return unknown
    reruns = {item["original"]: item for item in diagnostic["results"]}
    if not requests or len(reruns) != len(requests) or not all(full(r) for r in requests):
        return unknown
    for r, (_, msg) in zip(requests, actual, strict=True):
        result = reruns[r["file"]]
        if result.get("error") or not visible(result) or not text(result).startswith(text(msg)):
            return unknown
    if kind == "test_coherence_verbatim_echo" and len(reruns) == 1:
        result = next(iter(reruns.values()))
        sentence = actual[0][0]["messages"][-1]["content"].rsplit(": ", 1)[-1]
        if sentence == visible(result) and visible(actual[0][1]) != sentence:
            n = result["usage"]["completion_tokens"]
            return "Output cap", f"Exact echo after {n} tokens, cap {requests[0]['cap']}."
    if kind == "test_non_uniform_seeding" and "NoneType" in failure and all(not visible(m) for _, m in actual):
        fixed = [visible(v) for v in reruns.values() if v["seed"] == 0]
        varied = [visible(v) for v in reruns.values() if v["seed"] != 0]
        if len(fixed) >= 2 and len(set(fixed)) == 1 and len(set(varied)) > 1:
            return (
                "Output cap",
                f"{len(reruns)} exact prefixes. {len(fixed)} identical seed-zero, {len(set(varied))}/{len(varied)} distinct varied.",
            )
    return unknown


def table(directory, control):
    report = read(directory / "parameter_report_vllm_chat_completions.json")
    evidence = read(directory / "api-evidence.json")
    counts = read(directory / "accounting.json")
    suite = read(directory / "server.json")["suite"]
    penalty = read(control / "penalties.json")
    tests = {r["test_node_name"]: r for group in report["results"].values() for r in group}
    assert tests.keys() == evidence.keys() and len(tests) == 22
    passed = sum(r["status"] == "passed" for r in tests.values())
    seconds = re.findall(r"(?:\d+ failed, )?\d+ passed in ([\d.]+)s", (directory / "output.log").read_text())
    assert len(seconds) == 1
    print(
        f"Job {directory.name}, suite {suite}. {passed}/22 passed in {seconds[0]} s. Host sampling {counts['host_steps']}/{counts['decode_steps']} decode steps."
    )
    print("\n| Upstream test | Verdict | Class | Response ID | Evidence |")
    print("|---|---|---|---|---|")
    for key, row in tests.items():
        status = row["status"]
        group = evidence[key]
        assert status == group["status"] and status in ("passed", "failed")
        failure = row["message"] if status == "failed" else ""
        assert failure or status == "passed"
        kind, detail = explain(directory, key, group, failure, penalty)
        first = group["requests"][0]["id"].removeprefix("chatcmpl-")
        print(f"| `{key}` | {status} | {kind} | `{first}` | {detail} |")
    x, y = penalty["allowed"]
    print(
        f"\nResponse IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from {control.name} used a repeated first token {x} and an alternative {y}."
    )
    for name, probe in penalty["probes"].items():
        print(f"- {name} {probe['value']} changed the second token from {probe['baseline']} to {probe['penalized']}.")
    print(
        "\nDiagnostic requests follow the unmodified suite and do not affect its verdicts. Low is the minimum supported reasoning effort."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--penalties", type=Path, help="Controlled greedy penalty job if run separately")
    args = parser.parse_args()
    table(args.job, args.penalties or args.job)
