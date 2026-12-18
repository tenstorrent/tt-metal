"""Attach a separate local SWE-bench tag to a complete, verified set of this run's existing images."""

import argparse
import datetime
import hashlib
import json
import re
from pathlib import Path

from swe import TASKS, task_ids
from swe_images import QUALIFIED, STOCK, check_local, require, tagged, verify_evidence

BASE = "sha256:958ba62602f04c14699f4976f22ff8f94050e1163edf327be97cb1b0321dbbf8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accept(root, stage, name, evidence):
    folder = (root / evidence["recipe"]).resolve()
    require(folder.is_relative_to(root), "Recipe outside this run")
    source = evidence["source"]
    build_log = folder / "build_image.log"
    if source == name:
        require(digest(folder / "Dockerfile") == evidence["dockerfile_sha"], "Unexpected stock Dockerfile")
        require(folder.name == name.replace(":", "__"), f"Wrong recipe for {source}")
        text = build_log.read_text(errors="replace")
        hashes = re.findall(r" - INFO - Successfully built ([a-f0-9]{12,64})\b", text)
        require(hashes and evidence["id"].startswith("sha256:" + hashes[-1]), f"Wrong build output for {source}")
        require(f"Successfully tagged {source}" in text and "Image built successfully!" in text, f"Incomplete {source}")
    else:
        probe = root / "solver-dry-run"
        require(folder.is_relative_to(probe) and source.startswith("nemochonk-astra-diag-"), f"Unknown source {source}")
        build_log = (probe / evidence["build_log"]).resolve()
        check_log = (probe / evidence["check_log"]).resolve()
        require(build_log.is_relative_to(probe) and check_log.is_relative_to(probe), "Unexpected diagnostic log path")
        text = build_log.read_text(errors="replace")
        check = check_log.read_text(errors="replace")
        require(f"Successfully tagged {source}" in text and evidence["id"] in text, f"No successful build for {source}")
        require(evidence["id"] in check and check.rstrip().endswith("inspection exit 0"), f"Unverified {source}")
        require("No broken requirements found." in check, f"Dependency check did not pass for {source}")
        evidence["inspection_sha"] = digest(check_log)
    script = "setup_env.sh" if stage == "env" else "setup_repo.sh"
    return {
        **evidence,
        "name": tagged(name),
        "dockerfile_sha": digest(folder / "Dockerfile"),
        "setup_sha": digest(folder / script),
        "build_log_sha": digest(build_log),
    }


def find_stock(root, stage, name, image, dockerfile):
    category = "env" if stage == "env" else "instances"
    key = name.replace(":", "__")
    for path in sorted(root.glob(f"*/logs/build_images/{category}/{key}/build_image.log")):
        if f"Successfully built {image.id[7:19]}" in path.read_text(errors="replace"):
            return dict(
                id=image.id,
                source=name,
                recipe=str(path.parent.relative_to(root)),
                dockerfile_sha=hashlib.sha256(dockerfile.encode()).hexdigest(),
            )
    raise ValueError(f"No local build log matching {name} and {image.id}")


def failed_smoke(root, stock, evidence):
    """Allow replacing a local build only if that exact digest fails a documented import probe."""
    probe = root / "solver-dry-run"
    require("failed_stock_log" in evidence, f"Use the available stock image for {stock['source']}")
    path = (probe / evidence["failed_stock_log"]).resolve()
    require(path.is_relative_to(probe), "Unexpected smoke log path")
    lines = path.read_text(errors="replace").splitlines()
    expected = [stock["source"], stock["id"]]
    require(lines and lines[0].split()[-2:] == expected, "Smoke log does not identify the stock digest")
    failures = [line for line in lines if line.startswith("import failure ")]
    require(failures and lines[-1].endswith("smoke exit 1"), "No failed stock import")
    return dict(stock, failures=failures, smoke_sha=digest(path))


def collect(root, fixes, chosen, metadata, lookup, spec_for):
    images = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tag": QUALIFIED,
        "base_id": BASE,
        "dataset_revision": metadata["dataset_revision"],
        "parquet_sha256": metadata["parquet_sha256"],
        "tasks": {},
    }
    pending = []
    for row in chosen:
        item = row["instance_id"]
        spec = spec_for(row, instance_image_tag=STOCK, env_image_tag=STOCK)
        result = {"base_commit": row["base_commit"]}
        for stage, source, dockerfile in (
            ("env", spec.env_image_key, spec.env_dockerfile),
            ("instance", spec.instance_image_key, spec.instance_dockerfile),
        ):
            current = lookup(source)
            replacement = dict(fixes.get(source, {}))
            if current is not None:
                evidence = find_stock(root, stage, source, current, dockerfile)
                stock = accept(root, stage, source, evidence)
                if not replacement:
                    result[stage] = stock
                    continue
                replacement["rejected_stock"] = failed_smoke(root, stock, replacement)
            if not replacement.get("source"):
                pending.append(source)
                break
            require(replacement["source"] != source, "Replacement must have a distinct private source")
            result[stage] = accept(root, stage, source, replacement)
        else:
            images["tasks"][item] = result
    print(f"Qualified candidates {len(images['tasks'])}/{len(chosen)}. Missing images {sorted(set(pending))}.")
    return images


def publish(images, lookup, *, create):
    """Verify the entire plan first. Never change a tag that already refers to another image."""
    plan = {}
    for task in images["tasks"].values():
        for name in ("env", "instance"):
            build = task[name]
            alias = build["name"]
            previous = plan.setdefault(alias, build)
            require(previous == build, f"Conflicting sources for {alias}")

    def source(alias):
        return lookup(plan[alias]["source"] if alias in plan else alias)

    check_local(images, source)
    for alias, build in plan.items():
        existing = lookup(alias)
        require(existing is None or existing.id == build["id"], f"Occupied tag {alias}")
    if create:
        for alias, build in plan.items():
            image = source(alias)
            require(image.id == build["id"], f"Source changed for {alias}")
            if lookup(alias) is None:
                repo, tag = alias.rsplit(":", 1)
                require(image.tag(repo, tag=tag, force=False), f"Failed to add tag {alias}")
        check_local(images, lookup)


def main():
    import docker
    from swebench.harness.test_spec.test_spec import make_test_spec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixes", type=Path)
    parser.add_argument("--task-set", choices=("swe-easy", "swe10", "swe100"), default="swe100")
    parser.add_argument("--publish", type=Path, help="Create local aliases and save evidence for the complete task set")
    args = parser.parse_args()
    root = args.root.resolve()
    rows = json.loads((root / "long-images/verifier_dataset.json").read_text())
    metadata = json.loads((root / "long-images/manifest.json").read_text())
    require(metadata["tasks"] == task_ids("swe100") and metadata["image_tag"] == STOCK, "Unexpected stock task set")
    require([r["instance_id"] for r in rows] == [t["id"] for t in metadata["tasks"]], "Stock order changed")
    by_id = {r["instance_id"]: r for r in rows}
    chosen = [by_id[t["id"]] for t in task_ids(args.task_set)]
    fixes = json.loads(args.fixes.read_text()) if args.fixes else {}
    client = docker.from_env()

    def lookup(key):
        try:
            return client.images.get(key)
        except docker.errors.ImageNotFound:
            return None

    images = collect(root, fixes, chosen, metadata, lookup, make_test_spec)
    available = [r for r in chosen if r["instance_id"] in images["tasks"]]
    images = verify_evidence(images, available, TASKS["swe"]["revision"], metadata["parquet_sha256"], make_test_spec)
    if args.publish:
        require(not args.publish.exists(), "Refusing to replace previous image evidence")
        require(len(available) == len(chosen), "Every selected task needs a qualified image")
    publish(images, lookup, create=bool(args.publish))
    if args.publish:
        with args.publish.open("x") as stream:
            json.dump(images, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
