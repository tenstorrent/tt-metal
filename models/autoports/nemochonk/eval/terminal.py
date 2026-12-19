# SPDX-License-Identifier: Apache-2.0
"""Offline, isolated Mistral Vibe trials on a pinned Terminal-Bench 4.1 subset.

Each trial uses a fresh agent container. Stop it before transferring only task.toml's
artifacts to a new verifier. No bind mounts, network, host execution of submissions,
solution injection in scored trials, or network credentials in either container.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
SOURCE = "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440"
MAX_ARTIFACT_BYTES = 256 << 20


def docker(*argv, check=True, timeout=180, limit=4 << 20):
    """Bound untrusted output, including archive streams. Never invoke a host shell."""
    cmd = ["docker", *argv]
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env={"PATH": os.environ["PATH"], "DOCKER_CONFIG": "/nonexistent", "HOME": "/nonexistent"},
    ) as proc:
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            data = proc.stdout.read(limit + 1)
            if len(data) > limit:
                proc.kill()
                raise RuntimeError(f"Docker {argv[0]} exceeded {limit} bytes")
            rc = proc.wait()
        finally:
            timer.cancel()
    if rc and check:
        raise RuntimeError(f"Docker {argv[0]} failed ({rc}): {data[-1000:]!r}")
    return rc, data


def inspect_image(image):
    image_data = json.loads(docker("image", "inspect", image)[1])[0]
    config = image_data["Config"]
    if config.get("Volumes") or config.get("User") not in (None, "", "root", "0"):
        raise ValueError(f"Unexpected user or volume configuration {image}")
    return {
        "image": image,
        "id": image_data["Id"],
        "size": image_data["Size"],
        "workdir": config.get("WorkingDir") or "/",
    }


@contextlib.contextmanager
def run_container(case, role):
    image = case[role]
    limits = case["resources"][role]
    memory = f"{limits['memory_mb']}m"
    # Official verifier starts isolated workers as other UIDs and controls
    # ownership of the private tests and logs. Agent needs no capabilities.
    verify_caps = ["CHOWN", "DAC_OVERRIDE", "FOWNER", "SETGID", "SETUID", "KILL"] if role == "verifier" else []
    args = [
        "create",
        "--pull",
        "never",
        "--network",
        "none",
        "--security-opt",
        "no-new-privileges",
        "--cap-drop",
        "ALL",
        *[f"--cap-add={cap}" for cap in verify_caps],
        "--no-healthcheck",
        # Single-machine torch.distributed needs to resolve its own hostname.
        *(["--hostname", "localhost"] if case["id"] == "pretrain-shard-corruption" else []),
        "--pids-limit",
        "512",
        "--cpus",
        str(limits["cpus"]),
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--log-driver",
        "none",
        "--label",
        "nemochonk.terminal=4.1",
        "--entrypoint",
        "/bin/sh",
        image["id"],
        "-c",
        "exec sleep infinity",
    ]
    cid = docker(*args)[1].strip().decode()
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise ValueError(f"Unexpected container ID {cid!r}")
    try:
        cfg = json.loads(docker("inspect", cid)[1])[0]
        host = cfg["HostConfig"]
        if (
            cfg["Mounts"]
            or host["Privileged"]
            or host["NetworkMode"] != "none"
            or host["Devices"]
            or cfg["Image"] != image["id"]
        ):
            raise ValueError("Unexpected host access or image")
        docker("start", cid)
        yield cid
    finally:
        docker("rm", "--force", cid)


def collect(cid, artifact, budget):
    """Repack plain files/directories only, without extracting candidate files on the host."""
    target = PurePosixPath(artifact)
    if len(target.parts) < 2 or target.parts[0] != "/" or ".." in target.parts:
        raise ValueError(f"Invalid artifact path {target}")
    rc, payload = docker("cp", f"{cid}:{target}", "-", limit=budget, check=False)
    if rc:
        if b"Could not find the file" in payload:
            return None
        raise ValueError(f"Docker cp {target} failed: {payload[-500:]!r}")
    out = io.BytesIO()
    with tarfile.open(mode="r:", fileobj=io.BytesIO(payload)) as source, tarfile.open(mode="w", fileobj=out) as dest:
        seen = set()
        for item in source:
            p = PurePosixPath(item.name)
            if (
                not p.parts
                or p.parts[0] != target.name
                or ".." in p.parts
                or p in seen
                or len(seen) >= 10000
                or item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE)
                or item.sparse is not None
                or item.mode & 0o6000
                or item.size > budget
            ):
                raise ValueError(f"Unsupported artifact entry {p}")
            seen.add(p)
            clean = tarfile.TarInfo(str((target.parent / p).relative_to("/")))
            clean.type, clean.size, clean.mode, clean.mtime = item.type, item.size, item.mode & 0o1777, item.mtime
            dest.addfile(clean, source.extractfile(item) if item.isfile() else None)
            if out.tell() > budget:
                raise ValueError("Artifact budget exceeded")
    return out.getvalue()


def copy_to(cid, payload):
    # Feed Docker through stdin without host path-based extraction or symlink following.
    proc = subprocess.run(
        ["docker", "cp", "-", f"{cid}:/"],
        input=payload,
        capture_output=True,
        timeout=180,
        env={"PATH": os.environ["PATH"], "DOCKER_CONFIG": "/nonexistent", "HOME": "/nonexistent"},
    )
    if proc.returncode:
        raise RuntimeError(f"Upload failed: {proc.stderr[-1000:]!r}")


def score_solution(case, artifacts, directory):
    with run_container(case, "verifier") as cid:
        docker("exec", cid, "mkdir", "-p", "/logs/verifier")
        for payload in artifacts.values():
            if payload is not None:
                copy_to(cid, payload)
        rc, output = docker("exec", cid, "bash", "/tests/test.sh", check=False, timeout=case["timeout"], limit=16 << 20)
        (directory / "verifier.log").write_bytes(output)
        (directory / "verifier.exit").write_text(str(rc))
        if rc not in (0, 1):
            raise RuntimeError(f"Verifier exit {rc}")
        rewards = []
        for name in ("reward.txt", "reward.json"):
            status, data = docker("exec", cid, "cat", f"/logs/verifier/{name}", check=False)
            if status:
                if b"No such file or directory" in data:
                    continue
                raise RuntimeError(f"Cannot read {name}")
            (directory / name).write_bytes(data)
            rewards.append(json.loads(data)["reward"] if name.endswith(".json") else float(data))
        if not rewards or len(set(rewards)) != 1:
            raise RuntimeError("Absent or contradictory rewards")
        reward = rewards[0]
        if rc and reward != 0:
            raise RuntimeError(f"Verifier exit {rc} disagrees with reward")
        if reward not in (0, 1):
            raise ValueError(f"Nonbinary reward {reward!r}")
        return int(reward)


def trial(case, args, control=None):
    started = time.monotonic()
    directory = args.out / case["id"]
    directory.mkdir()
    row = {k: case[k] for k in ("id", "level", "category")}
    row.update(correct=False, reward=None, error=None)
    try:
        with run_container(case, "environment") as cid:
            if control is None:
                from vibe import run_vibe

                row.update(run_vibe(cid, case["environment"]["workdir"], case["prompt"], args, directory))
            elif control == "oracle":
                source = args.dataset / case["id"] / "solution"
                buf = io.BytesIO()
                with tarfile.open(mode="w", fileobj=buf) as archive:

                    def root_owner(info):
                        info.uid = info.gid = 0
                        info.uname = info.gname = "root"
                        if info.isdir():
                            info.mode = 0o755
                        return info

                    archive.add(source, arcname="solution", filter=root_owner)
                copy_to(cid, buf.getvalue())
                rc, output = docker("exec", cid, "bash", "/solution/solve.sh", check=False, timeout=1200)
                (directory / "oracle.log").write_bytes(output)
                if rc:
                    raise RuntimeError(f"Oracle exited {rc}")
            elif control != "noop":
                raise ValueError("Unknown control")
            docker("kill", cid)
            row["agent_seconds"] = time.monotonic() - started
            budget = MAX_ARTIFACT_BYTES
            artifacts = {}
            for path in case["artifacts"]:
                payload = collect(cid, path, budget)
                artifacts[path] = payload
                budget -= len(payload or b"")
            row["artifacts"] = {k: hashlib.sha256(v).hexdigest() if v else None for k, v in artifacts.items()}
        verify_start = time.monotonic()
        row["reward"] = score_solution(case, artifacts, directory)
        row["verify_seconds"] = time.monotonic() - verify_start
        row["correct"] = row["reward"] == 1 and not row["error"]
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["seconds"] = time.monotonic() - started
    (directory / "result.json").write_text(json.dumps(row, indent=2))
    return row


def available_mib():
    with Path("/proc/meminfo").open() as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("Cannot measure free memory")


def memory_mb(case):
    return max(r["memory_mb"] for r in case["resources"].values())


def scheduled(cases, args, budget_mb):
    """Reserve each container's full declared RAM, including its subsequent verifier."""
    if max(map(memory_mb, cases)) > budget_mb:
        raise RuntimeError(f"Only {budget_mb} MiB available above host reserve")
    pending = cases.copy()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        running = {}
        while pending or running:
            while pending and len(running) < args.workers:
                case = pending[0]
                size = memory_mb(case)
                if size > budget_mb - sum(running.values()) or available_mib() - args.reserve_gib * 1024 < size:
                    break
                if shutil.disk_usage(args.out).free < (args.disk_reserve_gib + 10 * (1 + len(running))) * 2**30:
                    raise RuntimeError("Disk reserve reached")
                running[pool.submit(trial, pending.pop(0), args)] = size
            if not running:
                raise RuntimeError("No room above host memory reserve")
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for job in done:
                del running[job]
                yield job.result()


def cases_for_run(args):
    manifest = json.loads((ROOT / "terminal.json").read_text())
    if manifest["revision"] != SOURCE:
        raise ValueError("Unrecognized benchmark revision")
    images = json.loads(args.rebuilt_images.read_text()) if args.rebuilt_images else None
    cases = []
    for row in manifest["selection"]:
        if row["controls"] != {"oracle": 1, "noop": 0}:
            raise ValueError(f"Missing controls for {row['id']}")
        if images is not None:
            replacement = images[row["id"]]
            if (
                replacement["controls"] != {"oracle": 1, "noop": 0}
                or replacement["source_sha256"] != row["source_sha256"]
            ):
                raise ValueError(f"Rebuilt images not validated for {row['id']}")
            row.update({k: replacement[k] for k in ("environment", "verifier", "oracle")})
        task = args.dataset / row["id"]
        if hashlib.sha256((task / "task.toml").read_bytes()).hexdigest() != row["toml_sha256"]:
            raise ValueError(f"Unrecognized task spec {task}")
        prompt = (task / "instruction.md").read_bytes()
        if hashlib.sha256(prompt).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Unrecognized task instruction {task}")
        for role in ("environment", "verifier"):
            if inspect_image(row[role]["image"]) != row[role]:
                raise ValueError(f"Image mismatch {row[role]['image']}")
        cases.append(dict(row, prompt=prompt.decode()))
    if (
        len({c["id"] for c in cases}) != len(cases)
        or set(manifest["excluded"]) & {c["id"] for c in cases}
        or len(cases) + len(manifest["excluded"]) != 66
    ):
        raise ValueError("Incomplete task ledger")
    return manifest, cases


def main():
    from common import SAMPLING, collect_metrics, counter_delta, dump, score, token_counts
    from vibe import VERSION, endpoint, verify_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", action="store_true", help="Use the pinned portable Vibe runtime")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-turns", type=int, default=250)
    parser.add_argument("--time-limit", type=int, default=3600)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--reserve-gib", type=int, default=20)
    parser.add_argument("--disk-reserve-gib", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-config", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rebuilt-images", type=Path, help="Fresh local image IDs after terminal_prepare.py controls")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.max_turns, args.time_limit, args.timeout, args.context) <= 0:
        parser.error("Invalid worker count, timeout or context")
    if args.time_limit > 28800 or args.reserve_gib < 20 or args.disk_reserve_gib < 600:
        parser.error("Check agent timeout and host reserves")
    endpoint(args.api_base)
    # Prevent Docker client defaults (including configured proxy credentials)
    # from being inherited by the separate Vibe installation process.
    os.environ["DOCKER_CONFIG"] = "/nonexistent"
    runtime = verify_bundle(args.assets, portable=True) if args.portable else verify_bundle(args.assets)
    server = args.server_config.read_text() if args.server_config else None
    subset, cases = cases_for_run(args)
    budget_mb = available_mib() - args.reserve_gib * 1024
    args.out.mkdir(exist_ok=False, parents=True)
    dump(
        args.out / "manifest.json",
        dict(
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            server=server,
            sampling=SAMPLING,
            memory_budget_mb=budget_mb,
            subset=subset,
            vibe=VERSION,
            runtime_sha256=runtime,
        ),
    )
    if args.dry_run:
        print(f"Verified {len(cases)} tasks and Vibe runtime. RAM budget {budget_mb} MiB.")
        return 0
    before = collect_metrics(args.api_base, args.out / "metrics.before.txt")
    rows = []
    started = time.monotonic()
    with (args.out / "answers.jsonl").open("x") as log:
        for row in scheduled(cases, args, budget_mb):
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row["id"], row["reward"], row["error"], round(row["seconds"]), flush=True)
    elapsed = time.monotonic() - started
    after = collect_metrics(args.api_base, args.out / "metrics.after.txt")
    requests = args.out / "tasks.jsonl"
    records = [json.loads(line) for line in requests.read_text().splitlines()] if requests.exists() else []
    counts = token_counts([r["usage"] for r in records if r.get("usage")])
    summary = dict(
        **score(rows),
        **counts,
        wall_s=elapsed,
        requests=len(records),
        request_errors=sum(bool(r.get("error")) for r in records),
        task_errors=sum(bool(r.get("error")) for r in rows),
        task_limits=sum("task_limit" in row.get("flags", []) for row in rows),
        raw_verifier_passes=sum(r["reward"] == 1 for r in rows),
        by_category=score([dict(row, level=row["category"]) for row in rows])["by_difficulty"],
        preemptions=counter_delta(before, after, "vllm:num_preemptions_total"),
        aggregate_output_tokens_per_s=counts["output_tokens"] / elapsed,
        output_caps=sum(r.get("finish_reason") == "length" for r in records),
        flagged_tasks=[r["id"] for r in rows if r.get("flags") or r.get("error")],
        card_reference={"Mistral Vibe Max": 0.258, "Artificial Analysis Intelligence Index": 0.328},
    )
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(bool(summary["request_errors"] or summary["task_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
