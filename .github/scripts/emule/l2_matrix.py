#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Test matrix of the emule Nightly L2 run (.github/workflows/emule-l2-nightly.yaml).

The same tests/pipeline_reorg lists, categories and single-card SKUs that the scheduled
tt-metal-l2-nightly.yaml runs, expanded with the same prepare_test_matrix.py. A test
that silicon runs on several SKUs of one architecture runs once per architecture on
emule, on the first SKU of SKU_PREFERENCE that it lists. Each row gets an emule
runner, a time limit and the environment that selects the emulated board.

Usage: l2_matrix.py [--archs blackhole,wormhole] [--suites ops_unit_tests,...]
                    [--only <substring>] [--runner LABEL] [--out matrix.json]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / ".github/scripts/utils"))
import prepare_test_matrix as ptm  # noqa: E402

# What the scheduled tt-metal-l2-nightly.yaml runs: tests yaml -> categories (None: all).
SUITES = {
    "ops_unit_tests": (
        "conv,matmul,fused,reduction,experimental,pool,eltwise,kernel_lib,transformers,moreh,misc,"
        "sdpa,data_movement,ccl,docs_examples,cpp_accessor,cpp_lab_examples,dp_op_unit_tests"
    ),
    "ops_integration_tests": "ops_docs_check",
    "ttnn_integration_tests": "tutorials",
    "tt_cnn_unit_tests": "cnn_pipeline,cnn_builder",
    "train_unit_tests": None,
    "triage_tests": None,
    "llk_unit_tests": None,
    "ttnn_sanity_tests": None,  # the ttnn-p100-tests leg: bh_p100 only
}
SUITE_SKUS = {"ttnn_sanity_tests": ["bh_p100"]}

# Single-card SKUs of the scheduled run that emule models, in order of preference.
# Multi-card boards (p300, quietbox, loudbox, galaxy) and the ttsim SKUs are out of scope.
SKU_PREFERENCE = {
    "blackhole": ["bh_p150b_civ2", "bh_p150b_civ2_viommu", "bh_p100"],
    "wormhole": ["wh_n150_civ2", "wh_n300_civ2", "wh_n150", "wh_n300"],
}

# Emulated board per SKU: MESH_DEVICE and the cluster descriptor. "umd:" paths are in
# tt_metal/third_party/umd/descriptors/cluster_descriptor_examples, "emule:" paths in
# the tt-emule-blaze checkout's cluster_descriptors.
BOARDS = [
    ("bh_p150", {"MESH_DEVICE": "P150", "cluster_desc": "emule:blackhole_P150_unharvested.yaml"}),
    ("bh_", {"MESH_DEVICE": "P100", "cluster_desc": "umd:blackhole_P100.yaml"}),
    ("wh_", {"MESH_DEVICE": "N150", "cluster_desc": "umd:wormhole_N150.yaml"}),
]

# Tests that cannot run from a source build at all, on any backend. Listed, not hidden:
# the summary prints them with the reason.
NOT_APPLICABLE = [
    ("*validation-smoke*", "runs the installed validation binaries under /usr/bin"),
    ("*validation-basic*", "runs the installed validation binaries under /usr/bin"),
    ("*sdk-examples*", "builds the installed SDK examples under /usr/share"),
    ("tt-train-cpp-*", "tt-train C++ binaries are a separate project the build does not produce"),
]

# Emule runs a test slower than silicon: the job's time limit is this many times the
# silicon timeout, capped so one test group cannot hold a runner for more than 10 h.
TIMEOUT_MULTIPLIER = 4
TIMEOUT_CAP_MIN = 600
TIMEOUT_FLOOR_MIN = 30


def arch_of(sku: str) -> str:
    return "blackhole" if sku.startswith("bh_") else "wormhole"


def board_env(sku: str) -> dict:
    return next(dict(b) for prefix, b in BOARDS if sku.startswith(prefix))


def not_applicable(name: str):
    return next((why for pat, why in NOT_APPLICABLE if fnmatch.fnmatch(name, pat)), None)


def build(archs, suites, only, runner, tests_dir, sku_config_path):
    sku_config = ptm.load_sku_config(str(sku_config_path))
    rows, skipped = [], []
    for suite in suites:
        categories = SUITES[suite]
        tests = ptm.load_tests(str(tests_dir / f"{suite}.yaml"))
        for arch in archs:
            wanted = [s for s in SUITE_SKUS.get(suite, SKU_PREFERENCE[arch]) if arch_of(s) == arch]
            present = {s for t in tests for s in (t.get("skus") or {})}
            enabled = [s for s in wanted if s in present]
            if not enabled:
                continue
            seen = set()
            entries = ptm.build_test_matrix(tests, enabled, sku_config)
            entries.sort(key=lambda e: wanted.index(e["sku"]))
            for e in entries:
                if categories is not None and e.get("category") not in categories.split(","):
                    continue
                base = e["name"].rsplit(" [", 1)[0]
                key = (base, str(e.get("gtest_shard_index", "")))
                if key in seen:
                    continue
                seen.add(key)
                if only and only not in base:
                    continue
                why = not_applicable(base)
                if why:
                    skipped.append({"suite": suite, "arch": arch, "name": base, "reason": why})
                    continue
                silicon_min = int(e.get("timeout") or 30)
                limit = max(TIMEOUT_FLOOR_MIN, min(TIMEOUT_CAP_MIN, silicon_min * TIMEOUT_MULTIPLIER))
                board = board_env(e["sku"])
                shard = e.get("gtest_shard_index")
                rows.append(
                    {
                        "suite": suite,
                        "arch": arch,
                        "group": base if shard in (None, "") else f"{base} (shard {shard})",
                        "name": f"{base} [{arch}]" + ("" if shard in (None, "") else f" (shard {shard})"),
                        "sku": e["sku"],
                        "cmd": e["cmd"],
                        "dispatch_mode": e.get("dispatch_mode") or "",
                        "limit_min": limit,
                        "job_timeout_min": limit + 30,
                        "mesh_device": board["MESH_DEVICE"],
                        "cluster_desc": board["cluster_desc"],
                        "runs_on": runner,
                    }
                )
    return rows, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", default="blackhole,wormhole")
    ap.add_argument("--suites", default="", help="comma-separated tests yaml names (default: all of SUITES)")
    ap.add_argument("--only", default="", help="keep only test groups whose name contains this")
    ap.add_argument("--runner", default="tt-ubuntu-2204-xlarge-stable")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    archs = [a for a in args.archs.split(",") if a]
    for a in archs:
        if a not in SKU_PREFERENCE:
            sys.exit(f"unknown arch {a!r}: blackhole or wormhole")
    suites = [s for s in args.suites.split(",") if s] or list(SUITES)
    for s in suites:
        if s not in SUITES:
            sys.exit(f"unknown suite {s!r}: one of {', '.join(SUITES)}")

    rows, skipped = build(
        archs, suites, args.only, args.runner, REPO / "tests/pipeline_reorg", REPO / ".github/sku_config.yaml"
    )
    if len(rows) > 256:
        sys.exit(f"{len(rows)} test groups: a GitHub matrix holds at most 256; narrow --archs or --suites")
    out = {"matrix": rows, "not_applicable": skipped}
    text = json.dumps(out, separators=(",", ":"))
    if args.out:
        Path(args.out).write_text(text + "\n")
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            f.write(f"matrix={json.dumps(rows, separators=(',', ':'))}\n")
    print(f"{len(rows)} test groups ({', '.join(archs)}); {len(skipped)} not applicable", file=sys.stderr)
    for s in skipped:
        print(f"  not applicable: {s['name']} [{s['arch']}]: {s['reason']}", file=sys.stderr)


if __name__ == "__main__":
    main()
