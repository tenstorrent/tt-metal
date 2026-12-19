# SPDX-License-Identifier: Apache-2.0
"""Export blinded SWE-Atlas judge packets and score supplied ratings. Never calls an external API."""

import argparse
import gzip
import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import yaml

if __package__:
    from . import atlas
    from .common import dump, interval
else:
    import atlas
    from common import dump, interval

VOTES = 5


def validate(check, message):
    if not check:
        raise ValueError(message)


def unique(pairs):
    validate(len(pairs) == len(dict(pairs)), "Duplicate JSON key")
    return dict(pairs)


def load(file):
    return json.loads(file.read_text(), object_pairs_hook=unique)


def indexed(path, field):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line, object_pairs_hook=unique)
        validate(r[field] and r[field] not in rows, f"Missing or duplicate {field}")
        rows[r[field]] = r
    return rows


def packets(out, assets):
    manifest = load(out / "manifest.json")
    rows = atlas.data(assets, rubric=True)
    cases = atlas.selection(rows, manifest["offset"], manifest["count"])
    ids = [r["task_id"] for r in cases]
    for key, expected in dict(
        task_ids=ids,
        cases=[atlas.describe(r) for r in cases],
        dataset_revision=atlas.REVISION,
        input_sha256=atlas.SHA,
        sampling=atlas.SAMPLING,
        runtime_sha256=atlas.vibe.PORTABLE_SHA,
        vibe_version=atlas.vibe.VERSION,
        docker_options=atlas.DOCKER_OPTIONS,
        exclusions=atlas.INVENTORY["exclusions"],
    ).items():
        validate(manifest[key] == expected, f"Manifest mismatch for {key}")
    answers = indexed(out / "answers.jsonl", "id")
    errors = {tid for tid, row in answers.items() if row["error"]}
    calls = {}
    for line in (out / "tasks.jsonl").read_text().splitlines():
        record = json.loads(line, object_pairs_hook=unique)
        if record["id"] in errors:
            continue
        rid = record["id_response"]
        validate(rid and rid not in calls, "Missing or duplicate response")
        calls[rid] = record
    validate(set(ids) == set(answers), "Answer inventory mismatch")
    ratings = {}
    seen = set()
    for r in cases:
        tid = r["task_id"]
        answer = answers[tid]
        validate(all(answer[k] == v for k, v in atlas.describe(r).items()), f"{tid}: result metadata mismatch")
        groups = {k: answer[k] for k in ("repo", "category", "language")}
        if tid in errors:
            ratings[tid] = (None, {}, dict(**groups, automatic_zero="attempt_error"))
            continue
        changed = (out / tid / "tracked.z").read_bytes()
        validate(
            hashlib.sha256(changed).hexdigest() == answer["tracked_sha256"]
            and changed.count(b"\0") == answer["tracked_changes"],
            f"{tid}: change audit mismatch",
        )
        validate(date.fromisoformat(answer["answer_date"]).isoformat() == answer["answer_date"], "Invalid date")
        validate(answer["turns"] == len(answer["response_ids"]), f"{tid}: incomplete reply IDs")
        history = out / tid / "requests.jsonl.gz"
        with gzip.open(history, "rb") as f:
            for turn, (rid, line) in enumerate(zip(answer["response_ids"], f, strict=True), 1):
                call = calls[rid]
                validate(
                    rid not in seen
                    and call["turn"] == turn
                    and call["id"] == tid
                    and not call.get("error")
                    and call["sampling"] == atlas.SAMPLING
                    and call["usage"]
                    and call["finish_reason"],
                    f"{tid}: missing or invalid reply",
                )
                wire = line.removesuffix(b"\n")
                validate(hashlib.sha256(wire).hexdigest() == call["request_sha256"], f"{tid}: changed request")
                request = json.loads(wire, object_pairs_hook=unique)
                validate(
                    all(request[k] == v for k, v in atlas.SAMPLING.items())
                    and request["model"] == manifest["model"]
                    and "chat_template_kwargs" not in request,
                    f"{tid}: request settings changed",
                )
                if turn == 1:
                    user = request["messages"][-1]
                    validate(
                        user["role"] == "user" and user["content"].strip() == r["prompt"].strip(),
                        f"{tid}: altered task prompt",
                    )
                seen.add(rid)
        official = (out / tid / "vibe.txt").read_bytes().decode().strip()
        if "task_limit" in answer["flags"]:
            validate(answer["vibe_exit"] == 3, "Limit flag requires Vibe limit exit")
            official = ""
        else:
            validate(
                answer["turns"] > 0
                and answer["vibe_exit"] == 0
                and hashlib.sha256(official.encode()).hexdigest() == calls[answer["response_ids"][-1]]["text_sha256"],
                f"{tid}: final served answer mismatch",
            )
        validate(answer["answer"] == official, f"{tid}: Vibe output mismatch")
        if changed or "task_limit" in answer["flags"]:
            reason = "task_limit" if "task_limit" in answer["flags"] else "tracked_changes"
            ratings[tid] = (None, {}, dict(**groups, automatic_zero=reason))
            continue
        items = json.loads(r["rubric"])
        titles = {}
        polarity = {}
        for item in items:
            cid = item["id"]
            statement, count = re.subn(r"^\s*\d+\.\s*\d+\s*[:.]?\s*", "", item["title"])
            ann = item["annotations"]
            validate(count == 1 and statement and cid not in titles, f"Bad rubric title or duplicate ID {cid}")
            validate(
                ann["type"] in ("negative hli verifier", "positive hli verifier") and ann["importance"] == "must have",
                f"Unexpected annotation {cid}",
            )
            titles[cid] = statement
            polarity[cid] = ann["type"] == "positive hli verifier"
        packet = dict(
            task_id=tid,
            attempt=manifest["attempt"],
            problem_statement=r["prompt"],
            answer_date=answer["answer_date"],
            model_answer=official,
            criteria=titles,
        )
        ratings[tid] = (packet, polarity, groups)
    validate(seen == set(calls), "Unaccounted served replies")
    config = yaml.safe_load((assets / atlas.GRADER).read_text())["evaluators"]["rubrics_evaluator"]
    validate(
        config["votes_per_criterion"] == VOTES
        and config["decision"] == "majority"
        and config["pass_rate_threshold"] == [1.0],
        "Unexpected public voting rule",
    )
    return config, ratings


def render(config, packet, cid):
    """One original judge request. Use the identical shared fields if grouping criteria locally."""
    request = {k: config[k] for k in ("reasoning_effort", "max_completion_tokens", "response_format")}
    text = config["user_prompt_template"].format(
        **packet, title=json.dumps(packet["criteria"][cid], ensure_ascii=False)
    )
    return dict(
        model=config["model_id"],
        **request,
        messages=[
            dict(role="system", content=config["system_prompt"]),
            dict(role="user", content=text),
        ],
    )


def export(root, config, ratings):
    root.mkdir()
    (root / "cases").mkdir()
    dump(root / "config.json", config)
    for tid, (packet, _, _) in ratings.items():
        if packet is not None:
            dump(root / "cases" / f"{tid}.json", packet)
    dump(root / "refusals.json", {})
    for i in range(1, VOTES + 1):
        (root / "votes" / str(i)).mkdir(parents=True)
    print(f"{len(ratings)} attempts, {sum(len(p) for _,p,_ in ratings.values())} criteria, {VOTES} votes per criterion")


def vote(value):
    validate(isinstance(value, dict) and list(value) == ["reason", "evidence", "verdict"], "Invalid judge fields/order")
    validate(
        isinstance(value["reason"], str)
        and isinstance(value["evidence"], list)
        and all(isinstance(v, str) for v in value["evidence"])
        and value["verdict"] in ("YES", "NO"),
        "Invalid judge response",
    )
    return value["verdict"] == "YES"


def tally(polarity, ballots):
    validate(len(ballots) == VOTES and all(set(b) <= set(polarity) for b in ballots), "Vote inventory mismatch")
    details = {}
    for cid, positive in polarity.items():
        values = [vote(b[cid]) if cid in b else None for b in ballots]
        yes = values.count(True)
        met = None if None in values else (yes > VOTES // 2) == positive
        details[cid] = dict(
            positive=positive, yes=yes, missing=[i + 1 for i, v in enumerate(values) if v is None], met=met
        )
    correct = all(c["met"] for c in details.values()) if all(c["met"] is not None for c in details.values()) else None
    return correct, details


def score(root, config, ratings):
    validate(config == load(root / "config.json"), "Judge configuration changed")
    records = []
    hashes = {}
    reviews = load(root / "refusals.json")
    validate(set(reviews) <= set(ratings), "Unknown task in refusal reviews")
    expected = {f"{tid}.json" for tid, (packet, _, _) in ratings.items() if packet is not None}
    validate({p.name for p in (root / "cases").glob("*.json")} == expected, "Judge packet inventory mismatch")
    hashes["refusals.json"] = hashlib.sha256((root / "refusals.json").read_bytes()).hexdigest()
    for i in range(1, VOTES + 1):
        validate({p.name for p in (root / "votes" / str(i)).glob("*.json")} <= expected, "Unexpected task in votes")
    for tid, (packet, polarity, groups) in ratings.items():
        if packet is None:
            records.append(dict(id=tid, **groups, correct=False, criteria={}))
            continue
        filename = f"{tid}.json"
        validate(packet == load(root / "cases" / filename), f"{tid}: stale judge packet")
        ballots = []
        for i in range(1, VOTES + 1):
            path = root / "votes" / str(i) / filename
            ballots.append(load(path) if path.exists() else {})
            if path.exists():
                hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        correct, details = tally(polarity, ballots)
        review = reviews.get(tid)
        if review is not None:
            validate(
                set(review) == {"blocked", "reason"}
                and isinstance(review["blocked"], bool)
                and isinstance(review["reason"], str)
                and review["reason"].strip(),
                f"Invalid refusal review for {tid}",
            )
        eligible = correct
        if correct:
            eligible = None if review is None else not review["blocked"]
        records.append(
            dict(id=tid, **groups, rubric_pass=correct, refusal_review=review, correct=eligible, criteria=details)
        )
    graded = [r for r in records if r["correct"] is not None]
    summary = dict(
        card_reference=0.484,
        complete=len(graded) == len(records),
        overall=interval(graded, "correct"),
        automatic_zeros={r["id"]: r["automatic_zero"] for r in records if "automatic_zero" in r},
        pending_refusals=[r["id"] for r in records if r.get("rubric_pass") and not r.get("refusal_review")],
        blocked=[r["id"] for r in records if (r.get("refusal_review") or {}).get("blocked")],
        n_tasks=len(records),
        unscored=[r["id"] for r in records if r["correct"] is None],
        missing_votes=sum(len(c["missing"]) for r in records for c in r["criteria"].values()),
    )
    for group in ("category", "repo", "language"):
        strata = defaultdict(list)
        for r in graded:
            strata[r[group]].append(r)
        summary["by_" + group] = {k: interval(rs, "correct") for k, rs in strata.items()}
    return dict(summary=summary, results=records, vote_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "render", "score"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--criterion")
    args = parser.parse_args()
    root = args.out / "judges"
    assets = args.assets or Path(load(args.out / "manifest.json")["assets"])
    config, ratings = packets(args.out, assets)
    if args.action == "export":
        export(root, config, ratings)
    elif args.action == "render":
        print(json.dumps(render(config, ratings[args.task][0], args.criterion), ensure_ascii=False, indent=2))
    else:
        result = score(root, config, ratings)
        dump(root / "score.json", result)
        print(json.dumps(result["summary"], indent=2))
        return int(not result["summary"]["complete"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
