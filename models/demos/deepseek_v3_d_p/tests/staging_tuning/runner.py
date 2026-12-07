# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side pieces of the op-alone staging case runner (test_stage_case.py) that need no device: provenance, the
device profiler's staging counters, and the device-vs-replica comparison."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from models.demos.deepseek_v3_d_p.tests.staging_tuning.replica import REPO_ROOT, CallReplica

# Profiler data markers of a TT_SPARSE_SDPA_STAGE_STATS=1 program (sparse_sdpa_reader.cpp / _writer.cpp).
PER_RISC = ("STAGE_CORE", "STAGE_PICKS", "STAGE_HITS")
CORE0 = ("STAGE_N", "STAGE_NBLOCKS", "STAGE_PAGES", "STAGE_CAP", "STAGE_SHIFT", "STAGE_FORCE", "STAGE_FREE_L1")


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True, text=True).stdout


@dataclass(frozen=True)
class Revision:
    head: str
    dirty: bool
    diff_sha256: str  # of `git diff HEAD` plus untracked file names under the op and this tool ("" when clean)

    @staticmethod
    def of_checkout() -> "Revision":
        status = _git("status", "--porcelain", "--", "ttnn/cpp/ttnn/operations/transformer/sdpa", "models", "tt_metal")
        diff = _git("diff", "HEAD") + status if status else ""
        return Revision(
            head=_git("rev-parse", "HEAD").strip(),
            dirty=bool(status),
            diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff else "",
        )


# The revision the kernels and this tool are loaded from: taken at import, re-checked before results are written
# (kernels JIT-compile from the tree minutes after import).
IMPORT_REVISION = Revision.of_checkout()


def check_revision(allow_dirty: bool) -> Revision:
    now = Revision.of_checkout()
    assert now == IMPORT_REVISION, f"the checkout changed during the run: {IMPORT_REVISION} -> {now}"
    assert allow_dirty or not now.dirty, "uncommitted changes: commit them, or set STAGING_ALLOW_DIRTY=1 for a trial"
    return now


def profiler_log_path() -> Path:
    """profile_log_device.csv of the device profiler (TT_METAL_PROFILER_DIR, else the checkout's generated/)."""
    root = Path(os.environ.get("TT_METAL_PROFILER_DIR") or REPO_ROOT / "generated/profiler")
    return root / ".logs/profile_log_device.csv"


class ProfilerLog:
    """Rows the device profiler appends to its device log after a mark()."""

    def __init__(self, path: Path | None = None):
        self.path = path or profiler_log_path()
        self.offset = 0

    def mark(self) -> None:
        self.offset = self.path.stat().st_size if self.path.exists() else 0

    def new_rows(self) -> list[dict]:
        with open(self.path, newline="") as f:
            text = f.read()
        header_end = text.index("\n") + 1  # the first line is "ARCH: ..., CHIP_FREQ[MHz]: ..."
        columns_end = text.index("\n", header_end) + 1
        start = max(self.offset, columns_end) if self.offset <= len(text) else columns_end
        body = text[header_end:columns_end] + text[start:]
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(io.StringIO(body))]


@dataclass
class DeviceStats:
    """What one TT_SPARSE_SDPA_STAGE_STATS=1 call reported."""

    picks: dict[int, int] = field(default_factory=dict)  # core -> picks (reader + writer)
    hits: dict[int, int] = field(default_factory=dict)
    core0: dict[str, int] = field(default_factory=dict)  # CORE0 markers

    @property
    def n(self) -> int:
        return self.core0.get("STAGE_N", 0)


def stage_stats(rows: list[dict]) -> DeviceStats:
    """Group the staging markers of one call's rows by (chip, core, RISC); STAGE_CORE names the op's core index."""
    by_risc: dict[tuple, dict[str, int]] = {}
    for row in rows:
        name = row.get("zone name", "")
        if name not in PER_RISC + CORE0:
            continue
        key = (row["PCIe slot"], row["core_x"], row["core_y"], row["RISC processor type"])
        markers = by_risc.setdefault(key, {})
        assert name not in markers, f"{name} twice on {key}: more than one stats call in these rows"
        markers[name] = int(row["data"])
    out = DeviceStats()
    for key, markers in by_risc.items():
        assert set(PER_RISC) <= set(markers), f"{key} reported {sorted(markers)}"
        core = markers["STAGE_CORE"]
        out.picks[core] = out.picks.get(core, 0) + markers["STAGE_PICKS"]
        out.hits[core] = out.hits.get(core, 0) + markers["STAGE_HITS"]
        for name in CORE0:
            if name in markers:
                assert core == 0 and name not in out.core0, f"{name} from core {core} ({key})"
                out.core0[name] = markers[name]
    return out


def compare(device: DeviceStats, rep: CallReplica, num_cores: int) -> dict[str, bool]:
    """The device's call against the replica's: each check true when they agree."""
    picks = [device.picks.get(c, 0) for c in range(num_cores)]
    hits = [device.hits.get(c, 0) for c in range(num_cores)]
    return {
        "cores": sorted(device.picks) == list(range(num_cores)),
        "picks": picks == rep.picks.tolist(),
        "hits": hits == rep.hits.tolist(),
        "n": device.n == rep.n,
        "stage_pages": device.core0.get("STAGE_PAGES") == rep.plan.stage_pages,
        "cap": device.core0.get("STAGE_CAP") == rep.plan.cap,
        "block_shift": device.core0.get("STAGE_SHIFT") == rep.plan.block_shift,
        "nblocks": rep.plan.stage_pages == 0 or device.core0.get("STAGE_NBLOCKS") == rep.nblocks,
    }


def summarize_times(times_us: list[float]) -> dict:
    return {
        "times_us": times_us,
        "median_us": statistics.median(times_us) if times_us else None,
        "spread_pct": (max(times_us) / min(times_us) - 1) * 100 if times_us else None,
    }
