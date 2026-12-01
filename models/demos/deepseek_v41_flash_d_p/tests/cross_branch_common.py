# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host-only helpers of the cross-branch single-request record (tests/test_cross_branch.py, MB.P1): byte hashes of
host tensors, the record file (JSON) and the comparison of two records. No device code, no model code: the same file
runs on model_bringup and on model_bringup_batching unchanged."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

PREFIX = 40960  # the history: 8 x 5120 = 5 x 8192 (the only length both chunks tile that the 56320 golden covers)
ENV_PREFIXES = ("BRINGUP_", "DS41_", "CROSS_", "TT_METAL_")


def record_dir() -> Path:
    user = os.environ.get("USER") or "unknown"
    return Path(f"/scratch/{user}/bringup/deepseek_v41_flash_d_p/cross_branch")


def record_path(label: str) -> Path:
    return record_dir() / f"{label}.json"


def sha(t: torch.Tensor) -> dict:
    """sha256 of the tensor's bytes (C order) with its shape and dtype; bf16 hashed through its 16-bit pattern."""
    t = t.detach().contiguous().cpu()
    raw = t.view(torch.int16) if t.dtype == torch.bfloat16 else t
    return {
        "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
    }


def git_info(repo: Path) -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"? ({type(e).__name__})"

    dirty = [l for l in run("status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()]
    return {
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "head": run("rev-parse", "HEAD"),
        "dirty_tracked_files": len(dirty),
        "dirty_code_files": sorted(l[3:] for l in dirty if l[3:].endswith((".py", ".cpp", ".hpp", ".h")))[:50],
    }


def run_env() -> dict:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}


def diff(a: dict, b: dict) -> list[str]:
    """Names of entries of ``a`` whose hash differs from ``b``'s (in ``a``'s order; an entry missing in ``b`` counts)."""
    return [k for k, v in a.items() if k not in b or b[k]["sha256"] != v["sha256"]]


def compare(entries: dict, ref: dict) -> dict:
    """This run's entries vs a reference record's: {"compared", "mismatch", "first", "differing", "only_here",
    "only_ref"}; ``first`` is the first differing entry in the reference's order (layers, final hidden, served)."""
    common = [k for k in ref if k in entries]
    bad = [k for k in common if entries[k]["sha256"] != ref[k]["sha256"]]
    return {
        "compared": len(common),
        "mismatch": len(bad),
        "first": bad[0] if bad else None,
        "differing": bad,
        "only_here": [k for k in entries if k not in ref],
        "only_ref": [k for k in ref if k not in entries],
    }


def write(label: str, data: dict) -> Path:
    p = record_path(label)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=False))
    tmp.replace(p)
    return p


def read(label: str) -> dict:
    p = record_path(label)
    if not p.exists():
        raise FileNotFoundError(f"CROSS_REF_LABEL={label}: no record {p}")
    return json.loads(p.read_text())
