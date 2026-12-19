# SPDX-License-Identifier: Apache-2.0
"""Recreate the pinned, control-tested Terminal-Bench 4.1 subset.

Uses the public upstream GitHub release. Never accepts dataset terms or logs in,
retrieves prebuilt images from Harbor Hub, runs task code on the host, or
includes hidden tests, oracle solutions or host directories in the agent image.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from terminal import ROOT, SOURCE, inspect_image, trial

# Additional dependencies in the *positive control only*. The scored
# environment and the verifier always use the official unmodified Dockerfiles.
ORACLE_ONLY = {
    "fin-saccr-rwa": "python3 -m pip install --no-cache-dir openpyxl==3.1.5",
    "roy-polymorph-cn": "uv run --no-project --with rdkit==2026.3.2 --with scipy==1.17.1 --with numpy==2.4.6 --with pandas==3.0.3 python -c 'pass'",
}


def get_task_files(name, tree, root):
    prefix = f"tasks/{name}/"
    for entry in tree["tree"]:
        if not entry["path"].startswith(prefix) or entry["type"] != "blob":
            continue
        if entry["mode"] not in ("100644", "100755"):
            raise ValueError("Unexpected symlink or file mode")
        path = Path(entry["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unexpected path")
        url = f"https://raw.githubusercontent.com/harbor-framework/terminal-bench/{SOURCE}/{urllib.parse.quote(str(path))}"
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["sha"]:
            raise ValueError(f"Git blob mismatch at {path}")
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
        target.chmod(int(entry["mode"], 8) & 0o777)


def digest(path):
    """Digest the sorted file list, executable bits and content, including Dockerfiles."""
    result = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"Unexpected symlink {file}")
        if file.is_file():
            record = [
                str(file.relative_to(path)),
                file.stat().st_mode & 0o111,
                hashlib.sha256(file.read_bytes()).hexdigest(),
            ]
            result.update(json.dumps(record).encode() + b"\n")
    return result.hexdigest()


def build(base, tag, role, path=None, instructions=None):
    if shutil.disk_usage(base).free < 620 * 2**30:
        raise RuntimeError("Insufficient free space for Docker build")
    config = base / "clean-docker"
    config.mkdir(exist_ok=True)
    env = {"PATH": os.environ["PATH"], "HOME": str(config), "DOCKER_CONFIG": str(config)}
    # No source other than this task's environment/ or tests/ enters a
    # standard Docker build. Extra control dependencies use an empty context.
    image = f"{tag}:{role}"
    if not re.fullmatch("nemochonk-terminal[a-z0-9-]+:(environment|tests|oracle)", image):
        raise ValueError(f"Bad image tag {image}")
    if (
        subprocess.run(
            ["docker", "image", "inspect", image], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode
        == 0
    ):
        raise FileExistsError(image)
    with (base / f"{image.replace(':','-')}.log").open("xb") as log:
        subprocess.run(
            ["docker", "build", "--progress=plain", "--tag", image, str(path or "-")],
            input=instructions.encode() if instructions else None,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=2400,
            check=True,
        )
    return inspect_image(image)


def control_images(base, tag, case):
    result = dict(case)
    if case["id"] in ORACLE_ONLY:
        recipe = f"FROM {case['environment']['image']}\nRUN {ORACLE_ONLY[case['id']]}\n"
        result["environment"] = build(base, tag, "oracle", instructions=recipe)
    return result


def verify_controls(base, case, oracle_case):
    out = {}
    for mode, current, expected in (("oracle", oracle_case, 1), ("noop", case, 0)):
        output = base / mode
        output.mkdir(exist_ok=True)
        args = SimpleNamespace(dataset=base / "tasks", out=output)
        row = trial(current, args, control=mode)
        if row.get("error") or row["reward"] != expected:
            raise RuntimeError(f"{mode} control failed, see {output/case['id']}")
        out[mode] = row["reward"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.out.resolve()
    base.mkdir(parents=True, exist_ok=False)
    subset = json.loads((ROOT / "terminal.json").read_text())
    with urllib.request.urlopen(
        f"https://api.github.com/repos/harbor-framework/terminal-bench/git/trees/{SOURCE}?recursive=1", timeout=90
    ) as response:
        tree = json.load(response)
    if tree["sha"] != SOURCE or tree["truncated"] or subset["revision"] != SOURCE:
        raise RuntimeError("Expected complete v4.1.0 source tree")
    local = {}
    for case in subset["selection"]:
        name = case["id"]
        print(f"Preparing {name}", flush=True)
        get_task_files(name, tree, base)
        path = base / "tasks" / name
        if digest(path) != case["source_sha256"]:
            raise ValueError(f"Unexpected contents at {path}")
        tag = f"nemochonk-terminal-{os.getpid()}-{name}"
        case["verifier"] = build(base, tag, "tests", path / "tests")
        case["environment"] = build(base, tag, "environment", path / "environment")
        oracle = control_images(base, tag, case)
        controls = verify_controls(base, case, oracle)
        local[name] = {k: case[k] for k in ("verifier", "environment")}
        local[name].update(controls=controls, oracle=oracle["environment"], source_sha256=case["source_sha256"])
    (base / "terminal_images.json").write_text(json.dumps(local, indent=2) + "\n")


if __name__ == "__main__":
    main()
