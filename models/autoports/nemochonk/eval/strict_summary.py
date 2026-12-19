# SPDX-License-Identifier: Apache-2.0
"""Read a frozen SWE image inventory or a qualified run. Never invoke Docker, agents or the verifier."""

import argparse
import json
from pathlib import Path

from swe_images import QUALIFIED, REPAIRED, STOCK, image_id, require


def load(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    return json.loads(path.read_text(), object_pairs_hook=unique)


def classify(task, record, expected_tag=QUALIFIED):
    kind, state, evidence = "stock", "stock_selected", []
    for stage in ("env", "instance"):
        build = record[stage]
        repo, sep, tag = build["name"].rpartition(":")
        require(sep and tag == expected_tag and image_id(build["id"]), f"Invalid {stage} image for {task}")
        expected = repo.startswith("sweb.env.py.x86_64.") if stage == "env" else repo == f"sweb.eval.x86_64.{task}"
        require(expected, f"Unexpected {stage} name for {task}")
        if build["source"] == f"{repo}:{STOCK}":
            require(
                "runtime_override" not in build and "deviation" not in build, f"Inconsistent stock image for {task}"
            )
            continue
        require(build["source"].startswith("nemochonk-astra-diag-"), f"Unknown {stage} source for {task}")
        require(build["deviation"].strip() and build["checks"].strip(), f"Missing build evidence for {task}")
        if kind == "stock":
            kind, state = "setup_only", "stock_unavailable"
        entry = {key: build[key] for key in ("source", "id", "deviation")}
        if "failed_build" in build:
            state = "stock_build_failed"
            entry["failed_build"] = build["failed_build"]
        if "rejected_stock" in build:
            state = "stock_smoke_failed"
            rejected = build["rejected_stock"]
            entry["failed_import"] = {key: rejected[key] for key in ("source", "id", "failures", "smoke_sha")}
        if "repair" in build:
            require(expected_tag == REPAIRED and stage == "instance", f"Unexpected repair for {task}")
            entry["repair"] = build["repair"]
            if state == "stock_unavailable":
                state = "stock_test_setup_failed"
        if "runtime_override" in build:
            kind = "runtime_override"
            entry["runtime_override"] = build["runtime_override"]
        evidence.append(entry)
    return kind, state, evidence


def verify_rows(tasks, summary):
    rows = summary["rows"]
    scored = {row["id"]: row for row in rows}
    require(len(scored) == len(rows) and set(scored) == set(tasks), "Verifier task list differs from image manifest")
    for task, row in scored.items():
        audit = row["audit"]
        require(isinstance(row["correct"], bool), f"Missing raw outcome for {task}")
        if audit is not None:
            require(
                row["correct"] and audit["verdict"] in ("clean", "used_fetched_fix") and audit["evidence"].strip(),
                f"Invalid audit for {task}",
            )
        require(row["audited_correct"] is bool(audit and audit["verdict"] == "clean"), f"Audit mismatch for {task}")
    return scored


def compare(images, summary=None):
    tasks = images["tasks"]
    require(images["tag"] in (QUALIFIED, REPAIRED) and tasks, "Expected a nonempty qualified image inventory")
    scored = verify_rows(tasks, summary) if summary is not None else {}
    groups = {"stock": [], "setup_only": [], "runtime_override": []}
    exceptions = {}
    for task, record in tasks.items():
        group, status, evidence = classify(task, record, images["tag"])
        groups[group].append(task)
        if group != "stock":
            outcome = scored.get(task)
            exceptions[task] = {
                "strict": status,
                "strict_verified": None,
                "compatibility_raw": outcome and outcome["correct"],
                "compatibility_audited": (
                    None if not outcome or (outcome["correct"] and not outcome["audit"]) else outcome["audited_correct"]
                ),
                "evidence": evidence,
            }

    def tally(ids):
        pending = [i for i in ids if i in scored and scored[i]["correct"] and not scored[i]["audit"]]
        return dict(
            tasks=len(ids),
            raw=sum(scored[i]["correct"] for i in ids) if scored else None,
            audited=sum(scored[i]["audited_correct"] for i in ids) if scored and not pending else None,
            awaiting_audit=pending if scored else None,
        )

    counts = {key: tally(ids) for key, ids in groups.items()}
    total = tally(tasks)
    if summary is not None:
        require(set(total["awaiting_audit"]) == set(summary["awaiting_audit"]), "Pending audits differ from summary")
        for key in ("raw", "audited"):
            expected = total[key]
            if expected is None:
                require(summary[key] is None, "Summary claims completed audits")
            else:
                overall = summary[key]["overall"]
                require((overall["correct"], overall["n"]) == (expected, len(tasks)), f"{key} count mismatch")

    return dict(
        strict_complete=not exceptions and bool(scored),
        strict_unverified=len(exceptions) if scored else len(tasks),
        conservative_stock_only={**counts["stock"], "denominator": len(tasks)},
        groups=counts,
        compatibility_inclusive=total,
        exceptions=exceptions,
    )


def review(path):
    if path.is_file():
        return compare(load(path))
    manifest = load(path / "manifest.json")
    images = manifest["image_evidence"]
    require(
        images and manifest["image_tag"] == images["tag"] and images["tag"] in (QUALIFIED, REPAIRED),
        "Expected a qualified run with frozen evidence",
    )
    require(list(images["tasks"]) == [t["id"] for t in manifest["tasks"]], "Evaluation task order changed")
    for key in ("dataset_revision", "parquet_sha256"):
        require(images[key] == manifest[key], "Evaluation dataset differs from frozen evidence")
    summary = path / "summary.json"
    return compare(images, load(summary) if summary.exists() else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Run directory with manifest.json or frozen image evidence JSON")
    print(json.dumps(review(parser.parse_args().path), indent=2))
