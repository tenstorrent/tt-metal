# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Task preparation, local Docker execution and fresh-container Pro verification."""

import ast
import json
import os
import re
import subprocess
import tomllib
from contextlib import contextmanager

import pyarrow.parquet as parquet
from prepare import HERE, SWE, TASKS, TAU, TB, WORK


def jobs(suite):
    if suite == "tau":
        return [
            {"kind": "tau", "domain": domain, "ids": [uid], "id": f"{domain}/{uid}", "level": domain}
            for domain, ids in TASKS["tau3"]["base"].items()
            for uid in ids
        ]
    if suite == "terminal":
        items = []
        for name in TASKS["terminal"]["long"]:
            task = TB / name
            cfg = tomllib.loads((task / "task.toml").read_text())
            env = cfg["environment"]
            assert env["allow_internet"] and not env["gpus"] and not env.get("env") and not cfg["verifier"].get("env")
            items.append(
                dict(
                    kind="terminal",
                    id=name,
                    image=env["docker_image"],
                    level=cfg["metadata"]["difficulty"],
                    cpus=env["cpus"],
                    memory=env["memory_mb"],
                    timeout=cfg["agent"]["timeout_sec"],
                    verify=cfg["verifier"]["timeout_sec"],
                    prompt=(task / "instruction.md").read_text(),
                )
            )
        return items
    ids = TASKS["swe"]["short" if suite == "swe2" else "long"]
    rows = {
        r["instance_id"]: r for r in parquet.read_table(WORK / "swe_v1.parquet").to_pylist() if r["instance_id"] in ids
    }
    items = []
    for uid in ids:
        r = rows[uid]
        n = len(r["patch"].splitlines())
        prompt = f"{r['problem_statement']}\n\nRequirements:\n{r['requirements']}\n\nNew interfaces introduced:\n{r['interface']}"
        items.append(
            dict(
                kind="swe",
                id=uid,
                image="jefzda/sweap-images:" + r["dockerhub_tag"],
                level="small" if n < 100 else "large" if n >= 500 else "medium",
                cpus=4,
                memory=8192,
                timeout=7200,
                verify=3600,
                prompt=prompt,
                base=r["base_commit"],
                repo=r["repo"],
                tests=r["before_repo_set_cmd"].strip().splitlines()[-1],
                files=ast.literal_eval(r["selected_test_files_to_run"]),
                required=sorted(set(ast.literal_eval(r["fail_to_pass"])) | set(ast.literal_eval(r["pass_to_pass"]))),
            )
        )
    return items


def local_env(out):
    # Never inherit service credentials, read dotenv, or forward host variables into containers.
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(out),
        "DOCKER_CONFIG": str(WORK / "docker-local"),
        "PYTHON_DOTENV_DISABLED": "1",
        "MSWEA_GLOBAL_CONFIG_DIR": str(out / "config"),
        "MSWEA_SILENT_STARTUP": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_TELEMETRY": "False",
        "TAU2_DATA_DIR": str(TAU / "data"),
        "OPENAI_API_KEY": "local-only",
        "TOKENIZERS_PARALLELISM": "false",
    }


def docker(*args, timeout=900, check=True):
    proc = subprocess.run(
        ["docker", *args], env=local_env(WORK), timeout=timeout, capture_output=True, text=True, errors="replace"
    )
    if check and proc.returncode:
        raise RuntimeError(f"Docker {args[0]} returned {proc.returncode}: {proc.stderr[-1500:]}")
    return proc.stdout.strip()


@contextmanager
def container(job):
    # No host mounts, privilege escalation, inherited host environment or hardware access.
    label = os.environ.get("CASCADE_EVAL_LABEL")
    if label and not re.fullmatch(r"nemotron\.cascade\.eval=[a-f0-9]{32}", label):
        raise ValueError("Invalid container ownership label")
    cid = docker(
        "run",
        *(["--label", label] if label else []),
        "--rm",
        "-d",
        "--cpus",
        str(job["cpus"]),
        "--memory",
        f"{job['memory']}m",
        "--entrypoint",
        "sleep",
        job["image"],
        "4h",
    )
    try:
        yield cid
    finally:
        docker("rm", "-f", cid, timeout=60)


def worker(job, out):
    (out / "request.json").write_text(json.dumps(job))
    with (out / "worker.log").open("w") as log:
        subprocess.run(
            [str(WORK / (job["kind"] + "-env") / "bin/python"), str(HERE / "worker.py"), str(out)],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=local_env(out),
            timeout=job.get("timeout", 7200),
            check=True,
        )
    return json.loads((out / "result.json").read_text())


def verify_swe(job, out, patch):
    if not patch.strip():
        return False
    uid = job["id"]
    # Mirror Scale's V1 create_entryscript, with the same test checkout, run
    # script and parser. All benchmark commands run inside a fresh image.
    workspace = out / "workspace"
    workspace.mkdir()
    script_dir = SWE / "run_scripts" / uid
    for name in ("run_script.sh", "parser.py"):
        (workspace / name).write_bytes((script_dir / name).read_bytes())
    (workspace / "patch.diff").write_text(
        "".join(
            part
            for part in re.split(r"(?=^diff --git )", patch, flags=re.M)
            if not re.search(r"^(Binary files .* differ|GIT binary patch)$", part, re.M)
        )
    )
    exports = []
    for kind in ("base_dockerfile", "instance_dockerfile"):
        for line in (SWE / "dockerfiles" / kind / uid / "Dockerfile").read_text().splitlines():
            if line.strip().startswith("ENV "):
                exports.append(line.strip().replace("ENV ", "export ", 1))
    script = "\n".join(
        exports
        + [
            "cd /app",
            f"git reset --hard {job['base']}",
            f"git checkout {job['base']}",
            "git apply -v /workspace/patch.diff || exit 20",
            job["tests"] + " || exit 21",
            "bash /workspace/run_script.sh "
            + ",".join(job["files"])
            + " > /workspace/stdout.log 2> /workspace/stderr.log",
            "python /workspace/parser.py /workspace/stdout.log /workspace/stderr.log /workspace/output.json",
        ]
    )
    (workspace / "entryscript.sh").write_text(script)
    with container(job) as cid:
        docker("exec", cid, "mkdir", "-p", "/workspace")
        docker("cp", str(workspace) + "/.", cid + ":/workspace")
        try:
            docker("exec", cid, "bash", "/workspace/entryscript.sh", timeout=job["verify"])
        except RuntimeError as e:
            if "returned 20:" in str(e):
                (out / "invalid_patch.txt").write_text(str(e))
                return False
            raise
        for name in ("stdout.log", "stderr.log", "output.json"):
            (workspace / name).write_text(docker("exec", cid, "cat", "/workspace/" + name))
    output = json.loads((workspace / "output.json").read_text())
    passed = {t["name"] for t in output["tests"] if t["status"] == "PASSED"}
    return set(job["required"]) <= passed


def verify_terminal(job, out, cid):
    docker("exec", cid, "mkdir", "-p", "/logs/verifier", "/tests")
    docker("cp", str(TB / job["id"] / "tests") + "/.", cid + ":/tests")
    log = docker("exec", cid, "bash", "/tests/test.sh", timeout=job["verify"], check=False)
    (out / "verifier.log").write_text(log)
    reward = float(docker("exec", cid, "cat", "/logs/verifier/reward.txt"))
    if reward not in (0, 1):
        raise ValueError("Unexpected terminal verifier reward")
    return bool(reward)


def trial(job, out):
    if job["kind"] == "tau":
        result = worker(job, out)
        if result["reward"] not in (0, 1):
            raise ValueError("Unexpected nonbinary tau reward")
        return bool(result["reward"])
    swe = job["kind"] == "swe"
    with container(job) as cid:
        (out / "image.txt").write_text(docker("inspect", "--format", "{{.Image}}", cid))
        cwd = "/app" if swe else docker("exec", cid, "pwd")
        if swe:
            # Original V1 images contain the fix commit. Expose only the
            # frozen base tree and a single-commit history to the agent.
            base = job["base"]
            docker(
                "exec",
                "-w",
                cwd,
                cid,
                "bash",
                "-ec",
                f"""git checkout --detach {base}
git reset --hard {base}
git clean -fd
git for-each-ref --format='delete %(refname)' | git update-ref --no-deref --stdin
echo {base} > .git/shallow
git reflog expire --expire=now --all
git gc --prune=now
test "$(git rev-list --all HEAD --count)" = 1""",
            )
        public = {k: job[k] for k in ("kind", "image", "prompt", "model", "url", "timeout")}
        try:
            result = worker(dict(public, cwd=cwd, container=cid), out)
        except subprocess.TimeoutExpired:
            (out / "timeout").touch()
            result = {}
        if not swe:
            return verify_terminal(job, out, cid)
    return verify_swe(job, out, result.get("submission", ""))
