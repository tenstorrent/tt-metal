# SPDX-License-Identifier: Apache-2.0
"""Run independent SWE-Atlas-QnA-AA attempts with Vibe against a logged local chat server."""

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import vibe
    from .common import SAMPLING, collect_metrics, counter_delta, dump, token_counts
else:
    import vibe
    from common import SAMPLING, collect_metrics, counter_delta, dump, token_counts

REVISION = "1f28d51b6e191e9f2bfdc22b09d92eecdab6654e"
DATA = "test-00000-of-00001.parquet"
GRADER = "rubric_evaluation_config.yaml"
SHA = {
    DATA: "c78b998726e9e7762807050adf79f18406f14dbf61a6fb87cc7dc0c0858f5d74",
    GRADER: "64aede9dccf2d60d9ecc50ae0bdfc8452028c2cdfd1e049bcfcf162569b85c91",
}
REGISTRY = "ghcr.io/scaleapi/swe-atlas"
INVENTORY = json.loads(Path(__file__).with_name("atlas_inventory.json").read_text())
IMAGES = INVENTORY["images"]
# Additional exclusions fixed by prompt inspection before any rollout. Zero-based rows in the pinned parquet.
OMIT = {25, 30, 39, 46, 54, 76, 94, 117}
DEFAULT_MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
DOCKER_OPTIONS = [
    "--rm",
    "--pull=never",
    "--network=none",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--memory=3g",
    "--memory-swap=3g",
    "--cpus=2",
    "--pids-limit=512",
    "--no-healthcheck",
    "--workdir=/app",
    "--entrypoint=/bin/sh",
]


def data(assets, rubric=False):
    import pyarrow.parquet as pq

    for file, sha in SHA.items():
        if hashlib.sha256((assets / file).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Digest mismatch for {file}")
    cols = ["task_id", "repository_url", "repository_base_commit", "docker_image", "prompt", "category", "language"]
    if rubric:
        cols.append("rubric")
    rows = pq.read_table(assets / DATA, columns=cols).to_pylist()
    if len(rows) != 124 or len({r["task_id"] for r in rows}) != 124:
        raise ValueError("Expected 124 distinct SWE-Atlas QnA tasks")
    return rows


def exclusion(i, r):
    if r["category"] == "Security":
        return "security category"
    if r["repository_url"] in {"secdev/scapy", "trufflesecurity/trufflehog"}:
        return "repository scope"
    if i in OMIT:
        return "prompt scope"
    if r["repository_url"] == "paperless-ngx/paperless-ngx":
        return "reset denied"
    return None


def order(rows):
    """Greedy proportional sampling by repository and category, hash ties independently of model output."""
    remaining = [r for i, r in enumerate(rows) if not exclusion(i, r)]
    n = len(remaining)
    groups = ("repository_url", "category")
    total = Counter((k, r[k]) for r in remaining for k in groups)
    selected = Counter()
    result = []
    while remaining:

        def rank(row):
            # Largest total deficit relative to the target marginal counts at this prefix.
            gap = sum(total[k, row[k]] * (len(result) + 1) - selected[k, row[k]] * n for k in groups)
            tie = hashlib.sha256(("atlas19/" + row["task_id"]).encode()).digest()
            return -gap, tie

        row = min(remaining, key=rank)
        selected.update((k, row[k]) for k in groups)
        result.append(row)
        remaining.remove(row)
    return result


def image(case):
    digest = IMAGES[case["docker_image"]]
    if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid image digest")
    return REGISTRY + "@" + digest


def check_images(cases):
    for tag in sorted({image(row) for row in cases}):
        (meta,) = json.loads(subprocess.check_output(["docker", "image", "inspect", tag], timeout=60))
        if tag not in meta["RepoDigests"] or meta["Architecture"] != "amd64" or meta["Config"].get("Volumes"):
            raise ValueError(f"Unexpected image metadata for {tag}")


@contextmanager
def sandbox(case, lifetime, directory):
    """AA reset procedure on this task's private writable layer. Remove only our own container."""
    commit = case["repository_base_commit"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Invalid base commit")
    # Do not let the Docker CLI inject host proxy credentials.
    config = directory / "docker"
    config.mkdir()
    cmd = [
        "docker",
        "--config",
        str(config),
        "run",
        "-d",
        *DOCKER_OPTIONS,
        image(case),
        "-c",
        'exec sleep "$1"',
        "sh",
        str(lifetime),
    ]
    cid = subprocess.check_output(cmd, timeout=180, text=True).strip()
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise ValueError("Missing ID for newly created container")
    try:
        vibe.verify_container(cid)
        reset = """
        cd /app
        git config --global --add safe.directory /app
        git restore .
        git reset --hard "$1"
        git clean -fdq
        git rev-parse HEAD
        """
        with (directory / "reset.log").open("xb") as log:
            output = subprocess.check_output(
                ["docker", "exec", cid, "sh", "-ec", reset, "sh", commit], stderr=log, timeout=240
            )
            log.write(output)
        if output.splitlines()[-1].decode() != commit:
            raise ValueError("Repository did not reset to the benchmark commit")
        yield cid
    finally:
        subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, check=True, timeout=180)


ORDER_SHA = "4d7c76b91ea29bcaea9a54dbcf4b0d7fe85e6fc2220025ce571f23757a523903"
N = 70


def selection(rows, offset, count):
    ordered = order(rows)
    ids = "\n".join(row["task_id"] for row in ordered)
    if hashlib.sha256(ids.encode()).hexdigest() != ORDER_SHA or len(ordered) != N:
        raise ValueError("Eligible task inventory drifted")
    excluded = {r["task_id"]: exclusion(i, r) for i, r in enumerate(rows) if exclusion(i, r)}
    if (
        INVENTORY["eligible"] != ids.splitlines()
        or INVENTORY["exclusions"] != excluded
        or INVENTORY["revision"] != REVISION
    ):
        raise ValueError("Selection differs from the frozen eligibility manifest")
    if offset < 0 or count < 1 or offset + count > N:
        raise ValueError(f"Choose a nonempty slice within the {N}-task inventory")
    return ordered[offset : offset + count]


def describe(case):
    return {
        "id": case["task_id"],
        "repo": case["repository_url"],
        "commit": case["repository_base_commit"],
        "language": case["language"],
        "category": case["category"],
        "image": image(case),
        "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest(),
    }


def prepare(assets):
    """Fetch only the pinned public inputs and immutable digests for eligible tasks."""
    assets.mkdir(parents=True, exist_ok=True)
    for file, sha in SHA.items():
        path = assets / file
        if path.exists():
            continue
        relative = "data/" + file if file == DATA else file
        url = f"https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA/resolve/{REVISION}/{relative}"
        raw = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Digest mismatch for {file}")
        with path.open("xb") as f:
            f.write(raw)
    cases = selection(data(assets), 0, N)
    for tag in sorted({image(r) for r in cases}):
        subprocess.run(["docker", "pull", tag], check=True, timeout=1800)
    check_images(cases)


def audit_changes(cid, case, directory):
    # Compare the working tree to the *pinned base*, even if HEAD moved.
    # Ignore untracked artifacts. Preserve raw, NUL-delimited names for audit.
    argv = [
        "docker",
        "exec",
        cid,
        "git",
        "-c",
        "core.filemode=true",
        "-c",
        "core.fsmonitor=false",
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--ignore-submodules=untracked",
        "--name-only",
        "-z",
        case["repository_base_commit"],
        "--",
    ]
    raw = subprocess.check_output(argv, timeout=120)
    (directory / "tracked.z").write_bytes(raw)
    return dict(tracked_changes=raw.count(b"\0"), tracked_sha256=hashlib.sha256(raw).hexdigest())


def run(case, args):
    row = describe(case)
    directory = args.out / row["id"]
    directory.mkdir()
    start = time.monotonic()
    try:
        with sandbox(case, args.time_limit + 900, directory) as cid:
            result = vibe.run_vibe(cid, "/app", case["prompt"], args, directory)
            row.update(result)
            row.update(audit_changes(cid, case, directory))
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}")
    row["elapsed_s"] = time.monotonic() - start
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Fetch pinned public dataset and image digests only")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=1800, help="Local HTTP socket inactivity limit in seconds")
    parser.add_argument("--time-limit", type=int, default=3600, help="Vibe per-task wall-clock limit in seconds")
    parser.add_argument("--max-turns", type=int, default=250)
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=N)
    parser.add_argument("--server-config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.assets)
        return 0
    if not args.out or min(args.workers, args.time_limit, args.timeout, args.max_turns, args.attempt, args.context) < 1:
        parser.error("Supply --out and positive limits, worker count and attempt")
    args.assets = args.assets.resolve()
    vibe.endpoint(args.api_base)
    rows = data(args.assets)
    cases = selection(rows, args.offset, args.count)
    check_images(cases)
    runtime = vibe.verify_bundle(args.assets, portable=True)
    server = args.server_config.read_text() if args.server_config else None
    if server and json.loads(server)["model"] != args.model:
        raise ValueError("Server model differs from requested model")
    args.out.mkdir(parents=True)
    manifest = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "server_config": server,
        "dataset_revision": REVISION,
        "input_sha256": SHA,
        "vibe_version": vibe.VERSION,
        "runtime_sha256": runtime,
        "sampling": SAMPLING,
        "docker_options": DOCKER_OPTIONS,
        "agent_max_output_tokens": None,
        "auto_compact_threshold": args.context * 7 // 10,
        "task_ids": [r["task_id"] for r in cases],
        "cases": [describe(r) for r in cases],
        "exclusions": INVENTORY["exclusions"],
    }
    dump(args.out / "manifest.json", manifest)
    if args.dry_run:
        return 0
    before = collect_metrics(args.api_base, args.out / "metrics.before.txt")
    start = time.monotonic()
    answers = []
    requests = args.out / "tasks.jsonl"
    requests.touch(exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (args.out / "answers.jsonl").open("x") as log:
        for future in as_completed(pool.submit(run, r, args) for r in cases):
            row = future.result()
            answers.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(len(answers), len(cases), row["id"], row.get("turns"), row["elapsed_s"], row["error"], flush=True)
    wall = time.monotonic() - start
    after = collect_metrics(args.api_base, args.out / "metrics.after.txt")
    calls = [json.loads(s) for s in requests.read_text().splitlines()]
    totals = token_counts([r["usage"] for r in calls if r.get("usage")])
    summary = {
        "n": len(answers),
        "wall_s": wall,
        "requests": len(calls),
        **totals,
        "task_errors": sum(bool(a["error"]) for a in answers),
        "request_errors": sum(bool(r.get("error")) for r in calls),
        "changed_tasks": sum(bool(a.get("tracked_changes")) for a in answers),
        "preemptions": counter_delta(before, after, "vllm:num_preemptions_total"),
        "aggregate_output_tokens_per_s": totals["output_tokens"] / wall,
        "flags": dict(Counter(f for a in answers for f in a.get("flags", ()))),
        "card_reference": 0.484,
        "graded": False,
    }
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(bool(summary["task_errors"] or summary["request_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
