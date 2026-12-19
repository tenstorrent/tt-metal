# SPDX-License-Identifier: Apache-2.0
"""Join human review with exact SWE predictions, applied patches and verifier output."""

import argparse
import json
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate key in {path}")
        return obj

    return json.loads(path.read_text(), object_pairs_hook=unique)


def merge(parts, solves):
    result = {}
    for part in parts:
        require(not (result.keys() & part.keys()), "Duplicate task across audits")
        for task, row in part.items():
            require(
                row["verdict"] in ("clean", "used_fetched_fix") and row["evidence"].strip(),
                f"Missing verdict or evidence for {task}",
            )
        result.update(part)
    require(result.keys() == solves, f"Audit coverage mismatch {sorted(result.keys() ^ solves)}")
    return result


def verify(job, name, parts):
    root = job / name
    task_list = [x["id"] for x in load(root / "manifest.json")["tasks"]]
    review = load(job / "review.json")
    index = load(job / "fetch_index.json")
    require(not index["unmatched"] and not review["unmatched"], "Unassigned API response")
    tasks = review["tasks"]
    predictions = load(root / "agent/preds.json")
    keys = set(task_list)
    require(
        len(keys) == len(task_list) and keys == predictions.keys() == tasks.keys() == index["tasks"].keys(),
        "Task ID mismatch",
    )
    (report_path,) = root.glob(f"openai__*.{name}.json")
    report = load(report_path)
    sets = {
        k: set(report[k + "_ids"]) for k in ("resolved", "unresolved", "submitted", "completed", "empty_patch", "error")
    }
    for k, bucket in sets.items():
        require(len(bucket) == len(report[k + "_ids"]) == report[k + "_instances"], f"Invalid {k} count")
    require(
        report["total_instances"] == len(keys) and sets["submitted"] == keys and not report["incomplete_ids"],
        "Incomplete sweep",
    )
    outcomes = ("resolved", "unresolved", "empty_patch", "error")
    require(
        Counter(task for k in outcomes for task in sets[k]) == Counter(task_list), "Non-exclusive or missing outcomes"
    )
    audits = merge(parts, sets["resolved"])
    seen = set()
    statistics = Counter()
    for task in task_list:
        entry = predictions[task]
        data = tasks[task]
        idx = index["tasks"][task]
        patch = entry["model_patch"]
        require(task == entry["instance_id"] and patch == data["patch"], f"Prediction mismatch {task}")
        require(bool(patch) == (task not in sets["empty_patch"]), f"Empty patch mismatch {task}")
        require(idx["raw"] is (task in audits), f"Scorer disagrees with verifier on {task}")
        require(
            not idx["missing_replies"] and not idx["unmatched_commands"], f"Unreviewed commands or replies for {task}"
        )
        require(
            len(idx["tools"]) == idx["calls"] == sum(x["tool_calls"] for x in data["replies"]),
            f"Missing tool records for {task}",
        )
        statistics["tool_calls"] += idx["calls"]
        statistics["calls_on_solves"] += idx["calls"] if task in audits else 0
        statistics["turns"] += len(data["replies"])
        statistics["extra_replies"] += idx["coverage"].get("extra_replies", 0)
        if not patch:
            continue
        output = root / "logs/run_evaluation" / name / entry["model_name_or_path"].replace("/", "__") / task
        require((output / "patch.diff").read_bytes() == patch.encode(), f"Verifier patch mismatch {task}")
        statistics["matched_patches"] += 1
        path = output / "report.json"
        if path.exists():
            seen.add(task)
            result = load(path)[task]
            require(result["resolved"] is (task in audits), f"Per-task report mismatch {task}")
            if result["resolved"]:
                require(result["patch_successfully_applied"], f"Missing patch application {task}")
                for group in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                    require(not result["tests_status"][group]["failure"], f"Unresolved {group} for {task}")
        else:
            require(task in sets["error"], f"Missing verifier result {task}")
    require(seen == sets["completed"], "Completed runs mismatch")
    return audits, dict(statistics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("parts", type=Path, nargs="+")
    parser.add_argument("--name", default="swe100")
    args = parser.parse_args()
    audits, counts = verify(args.job, args.name, [load(path) for path in args.parts])
    root = args.job / args.name
    for name, values in (("audits", audits), ("audit-coverage", counts)):
        with (root / (name + ".json")).open("x") as f:
            json.dump(values, f, indent=2, sort_keys=True)
            f.write("\n")
    print(counts)


if __name__ == "__main__":
    main()
