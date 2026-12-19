"""Check the optional local SWE-bench image set before starting either side of an evaluation."""

import hashlib
import json
import re

STOCK = "nemochonk-swebench-4.1.0"
QUALIFIED = STOCK + "-astra-r1"
REPAIRED = STOCK + "-astra-r2"
# Pin the full r2 candidate set before taking any task subset. See SWE100.md.
REPAIRED_SHA = "b549b9c080165e1e81abe11880a0b33275fec96f7ebffddbe21882be61407157"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def image_id(value):
    return re.fullmatch("sha256:[0-9a-f]{64}", value or "") is not None


def tagged(name, tag=QUALIFIED):
    require(name.endswith(":" + STOCK), f"Unexpected stock tag in {name}")
    require(tag in (QUALIFIED, REPAIRED), "Unexpected image tag")
    return name.rsplit(":", 1)[0] + ":" + tag


def verify_evidence(images, rows, revision, parquet_sha, spec_for):
    tag = images["tag"]
    require(tag in (QUALIFIED, REPAIRED), "Unexpected image tag")
    if tag == REPAIRED:
        canonical = json.dumps(images, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(canonical).hexdigest() == REPAIRED_SHA, "Unknown r2 image inventory")
    require(images["dataset_revision"] == revision and images["parquet_sha256"] == parquet_sha, "Wrong dataset")
    require(image_id(images["base_id"]), "Missing local base digest")
    selected = {}
    refs = {}
    for row in rows:
        item = row["instance_id"]
        require(item in images["tasks"], f"No image evidence for {item}")
        record = images["tasks"][item]
        require(record["base_commit"] == row["base_commit"], f"Wrong base commit for {item}")
        spec = spec_for(row, instance_image_tag=STOCK, env_image_tag=STOCK)
        for key, name, script in (
            ("env", spec.env_image_key, spec.setup_env_script),
            ("instance", spec.instance_image_key, spec.install_repo_script),
        ):
            build = record[key]
            alias = tagged(name, tag)
            require(build["name"] == alias, f"Unexpected image for {item}")
            require(image_id(build["id"]), f"Invalid digest for {alias}")
            require(refs.setdefault(alias, build["id"]) == build["id"], f"Conflicting digests for {alias}")
            require(
                build["setup_sha"] == hashlib.sha256(script.encode()).hexdigest(), f"Different {key} script for {item}"
            )
            require(re.fullmatch("[0-9a-f]{64}", build["dockerfile_sha"]), f"Missing Dockerfile hash for {alias}")
            require(re.fullmatch("[0-9a-f]{64}", build["build_log_sha"]), f"Missing provenance for {alias}")
            if build["source"] != name:
                require(re.fullmatch("[0-9a-f]{64}", build["inspection_sha"]), f"Missing inspection for {alias}")
                require(build["source"].startswith("nemochonk-astra-diag-"), f"Unexpected source for {alias}")
                require(build["deviation"].strip() and build["checks"].strip(), f"Missing qualification of {alias}")
        selected[item] = record
    return {**images, "tasks": selected}


def check_local(images, lookup=None):
    """Fail closed if Docker could rebuild or silently use another image before an agent or verifier run."""
    if lookup is None:
        import docker

        client = docker.from_env()
        lookup = client.images.get
    checked = {}

    def layers(name, expected_id):
        if name not in checked:
            image = lookup(name)
            require(image is not None, f"Missing reference {name}")
            checked[name] = image.id, image.attrs["RootFS"]["Layers"]
        current_id, current_layers = checked[name]
        require(current_id == expected_id, f"Digest mismatch for {name}")
        return current_layers

    base = layers("sweb.base.py.x86_64:latest", images["base_id"])
    for task in images["tasks"].values():
        parent = base
        for name in ("env", "instance"):
            build = task[name]
            current = layers(build["name"], build["id"])
            require(
                len(current) > len(parent) and current[: len(parent)] == parent, f"Bad ancestry for {build['name']}"
            )
            if images["tag"] == REPAIRED:
                previous_name = build["name"].rsplit(":", 1)[0] + ":" + QUALIFIED
                repair = build.get("repair")
                if repair is None:
                    layers(previous_name, build["id"])
                else:
                    require(name == "instance", "Unexpected r2 environment replacement")
                    require(repair["parent_id"] != build["id"], "No change from r1")
                    previous = layers(previous_name, repair["parent_id"])
                    require(len(previous) > len(parent) and current[: len(previous)] == previous, "Wrong r1 parent")
            parent = current


def check_run(output, manifest, lookup=None):
    evidence = manifest.get("image_evidence")
    if manifest["image_tag"] == STOCK:
        require(evidence is None, "Unexpected private image evidence in stock run")
        return
    tag = manifest["image_tag"]
    require(evidence and tag == evidence["tag"] and tag in (QUALIFIED, REPAIRED), "Missing image evidence")
    rows = json.loads((output / "agent_dataset/test.json").read_text())
    expected = [t["id"] for t in manifest["tasks"]]
    require(list(evidence["tasks"]) == expected, "Image evidence covers a different task list")
    require([r["instance_id"] for r in rows] == expected, "Agent task order changed")
    for row in rows:
        build = evidence["tasks"][row["instance_id"]]["instance"]
        require(row["image_name"] == build["name"], "Agent image changed")
    for command, flags in (
        ("image_command", ("--tag", "--env_image_tag")),
        ("verify_command", ("--instance_image_tag", "--env_image_tag")),
    ):
        args = manifest[command]
        for flag in flags:
            require(args.count(flag) == 1 and args[args.index(flag) + 1] == tag, "Inconsistent harness tag")
    check_local(evidence, lookup)
