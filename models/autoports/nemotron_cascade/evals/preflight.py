# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resolve each frozen Pro and Terminal image once, verify local tools and save image IDs."""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare import SWE, TB
from trials import container, docker, jobs


def check(job):
    item = {k: job[k] for k in ("id", "kind", "image")}
    then = time.monotonic()
    try:
        if shutil.disk_usage("/var/lib/docker").free < (100 << 30):
            raise RuntimeError("Less than 100 GiB Docker space remains")
        if job["kind"] == "swe":
            directory = SWE / "run_scripts" / job["id"]
            assert all((directory / name).is_file() for name in ("run_script.sh", "parser.py"))
            assert job["required"]
        else:
            assert (TB / job["id"] / "tests/test.sh").is_file()
        with container(job) as cid:
            item["digest"] = docker("inspect", "--format", "{{.Image}}", cid)
            item["cwd"] = docker("exec", cid, "bash", "-ec", "pwd")
            if job["kind"] == "swe":
                docker("exec", "-w", "/app", cid, "git", "cat-file", "-e", job["base"] + "^{commit}")
    except Exception as exc:
        item["error"] = str(exc)
    item["elapsed"] = round(time.monotonic() - then, 2)
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    tasks = jobs("swe2") + jobs("terminal") + jobs("swe30")
    with args.log.open("x") as log, ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(check, tasks):
            print(json.dumps(result), file=log, flush=True)
            print(result["id"], result.get("error", "OK"), result["elapsed"], flush=True)
