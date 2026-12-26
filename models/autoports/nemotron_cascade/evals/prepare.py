# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prepare pinned public eval inputs and local Python environments. No GPQA download."""

import hashlib
import json
import subprocess
import sys
import tarfile

from freeze import DATA_REF, HERE, SWE_REF, TB_REF, WORK

SWE = WORK / f"SWE-bench_Pro-os-{SWE_REF}"
TB = WORK / f"terminal-bench-2-1-{TB_REF}" / "tasks"
TAU = WORK / "tau2-bench-1.0.1"
TASKS = json.loads((HERE / "tasks.json").read_text())
ASSETS = [
    (
        "swe_v1.parquet",
        f"https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/resolve/{DATA_REF}/data/v1/test-00000-of-00001.parquet",
        "c8cd7115496ad4e9a8b21d088cef576a65bf821bb542b24336f13f714cef13f8",
        None,
    ),
    (
        "swe.tar.gz",
        f"https://codeload.github.com/scaleapi/SWE-bench_Pro-os/tar.gz/{SWE_REF}",
        "a459a929729c95d15cb7b4c5c599d36ea4e9a067bedc9d018cee6032b577e6cc",
        SWE,
    ),
    (
        "tb.tar.gz",
        f"https://codeload.github.com/harbor-framework/terminal-bench-2-1/tar.gz/{TB_REF}",
        "aa992a8848a1f3ed5191a34fa72ed5700d67dd9f968413a0e0a567b6188cb527",
        TB,
    ),
    (
        "tau.tar.gz",
        "https://codeload.github.com/sierra-research/tau2-bench/tar.gz/refs/tags/v1.0.1",
        "4a9f683287a3505065164719aae5136e4887ad939d8288a0c2ccf21f6baf6158",
        TAU,
    ),
]


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    for name, url, digest, directory in ASSETS:
        dest = WORK / name
        if not dest.exists():
            subprocess.run(["curl", "-q", "-fsSL", "--max-time", "300", url, "-o", str(dest)], check=True)
        with dest.open("rb") as inp:
            if hashlib.file_digest(inp, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected content at {dest}")
        if directory and not directory.is_dir():
            with tarfile.open(dest) as archive:
                archive.extractall(WORK, filter="data")
    for name, requirement in (
        ("swe", "mini-swe-agent==2.1.0"),
        ("terminal", "mini-swe-agent==2.4.6"),
        ("tau", str(TAU)),
    ):
        env = WORK / f"{name}-env"
        if not env.is_dir():
            subprocess.run(["uv", "--no-config", "venv", str(env), "--python", sys.executable], check=True)
        subprocess.run(
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--keyring-provider",
                "disabled",
                "--python",
                str(env / "bin/python"),
                requirement,
            ],
            check=True,
        )


if __name__ == "__main__":
    prepare()
