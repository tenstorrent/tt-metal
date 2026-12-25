# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Copy the drawn tasks into one folder per eval, fetch the datasets, pull the images and record their digests."""
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
ROOTS = {
    "deepswe": "deep-swe/tasks",
    "terminal-bench": "terminal-bench-2-1/tasks",
    "swe-bench-pro-short": "SWE-bench_Pro-os/v2/tasks",
}


def raise_agent_timeout(toml: Path) -> None:
    """Artificial Analysis' setup for Terminal-Bench 2.1: two hours, or the task's own limit where that is longer."""
    head, agent, rest = re.split(r"^(\[agent\]\n)", toml.read_text(), maxsplit=1, flags=re.M)
    own = float(re.search(r"^timeout_sec = (\S+)", rest, re.M).group(1))
    toml.write_text(head + agent + re.sub(r"^timeout_sec = \S+", f"timeout_sec = {max(own, 7200.0)}", rest, count=1, flags=re.M))


def main(work: Path) -> None:
    from huggingface_hub import hf_hub_download

    tasks = json.loads((HERE / "tasks.json").read_text())
    images = {}
    for name, root in ROOTS.items():
        dest = work / "tasksets" / name
        shutil.rmtree(dest, ignore_errors=True)
        for t in tasks[name]["tasks"]:
            shutil.copytree(work / "src" / root / t["id"], dest / t["id"])
            if name == "terminal-bench":
                raise_agent_timeout(dest / t["id"] / "task.toml")
            image = tomllib.loads((dest / t["id"] / "task.toml").read_text())["environment"]["docker_image"]
            if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
                subprocess.run(["docker", "pull", "-q", image], check=True)
            digests = subprocess.run(
                ["docker", "image", "inspect", "-f", "{{json .RepoDigests}}", image],
                capture_output=True, text=True, check=True,
            ).stdout
            images[t["id"]] = {"image": image, "digest": json.loads(digests)[0].split("@")[1]}
    (HERE / "images.json").write_text(json.dumps(images, indent=2) + "\n")

    for repo, file, rev in (
        ("Idavidrein/gpqa", "gpqa_diamond.csv", "83022cefff930aea54f654c0b282e74b9eeda5c6"),
        (
            "ArtificialAnalysis/AA-Omniscience-Public-v1.1",
            "AA-Omniscience_dataset_public.csv",
            "1f9cbcec472000b28f9782205f1ef9498b45bd21",
        ),
    ):
        if (work / "data" / file).exists():
            continue
        path = hf_hub_download(repo, file, repo_type="dataset", revision=rev, cache_dir=work / "data/hf")
        shutil.copy(path, work / "data" / file)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
