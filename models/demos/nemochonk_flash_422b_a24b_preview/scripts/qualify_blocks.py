# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run one matched B1 comparison or the full baseline on a single Galaxy."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from safetensors import safe_open

from ..reference.config import load_config
from ..tests.perf.block_limits import TRACE_US, block_cases, moe_fixture_starts, moe_replay_groups
from ..tt.model_config import FlashConfig
from ..tt.stage import CHUNK
from .block_inputs import check_checkpoint, input_metadata
from .block_report import compare_moe, dispatch_sweep, logged_cases, qkv_sweep, report, scan_sweep

_PACKAGE = Path(__file__).resolve().parents[1]
_LAUNCHER = _PACKAGE.parent / "deepseek_v3_d_p/tests/run_4x4_stage_tests.sh"
_TEST = _PACKAGE / "tests/perf/test_blocks.py"
# The QKV case refills and measures its scatter control within test_block_perf.
# The resident case needs the single-head geometry on both sides of the comparison.
_TRIALS = {
    "baseline": (None, None, {}),
    "moe-gather": ("moe", {}, {"M5_HEAD_GATHER": "1"}),
    "moe-schedule": ("moe", {"M5_MOE_PIN_TWO": "0"}, {"M5_MOE_PIN_TWO": "1"}),
    "moe-placement": ("moe", {"M5_MOE_BALANCE": "0"}, {"M5_MOE_BALANCE": "1"}),
    "gdp-paths": ("gdp", {"M5_PARALLEL_GDP_SCAN": "0"}, {"M5_PARALLEL_GDP_SCAN": "1"}),
    "gdp-direct": ("gdp", {"M5_GDP_DIRECT_PREP": "0"}, {"M5_GDP_DIRECT_PREP": "1"}),
    "gdp-scan": ("gdp", {}, {"M5_GDP_SHARE_SCAN_STATE": "1"}),
    "gdp-width": ("gdp", {"M5_GDP_COMPACT_STATE": "0"}, {"M5_GDP_COMPACT_STATE": "1"}),
    "gdp-single": ("gdp", {"M5_GDP_PLACEMENT": "standard"}, {"M5_GDP_PLACEMENT": "single"}),
    "gdp-resident": ("gdp", {"M5_GDP_PLACEMENT": "single"}, {"M5_GDP_PLACEMENT": "resident"}),
    "dsa-packets": ("dsa", {"M5_FULL_KV_PACKETS": "1"}, {}),
    "dsa-qkv": ("dsa", None, {"M5_DSA_GATHER_QKV": "1"}),
}


def _cases(cfg, block, rank):
    return [(name, i) for name, i in block_cases(cfg, rank) if block is None or block == name]


def check_inputs(cfg, checkpoint, inputs, manifest, block, starts):
    """Check small headers against the CPU replay before occupying either tray half."""
    if (
        manifest["profile"] != "torch-fp32-bf16-weights-no-fp8"
        or manifest["chunk_size"] != CHUNK
        or len(manifest["tokens"]) < starts[-1] + CHUNK
    ):
        raise ValueError("Expected complete FP32 reference chunks at the requested offsets")
    check_checkpoint(checkpoint, manifest["inputs"])
    required = {}
    for rank in range(2):
        for kind, layer in _cases(cfg, block, rank):
            keys = {
                "moe": ("shortcut", "ffn_norm", "router", "shared_out", "routed_out"),
                "ffn": ("ffn_norm", "mlp_out"),
            }.get(kind, ("attn_norm", "attn_out"))
            for start in starts if kind == "moe" else (0,):
                required.setdefault((layer, start), set()).update(keys)
    for (layer, start), keys in required.items():
        key = f"{start}-L{layer}"
        with safe_open(inputs / f"{key}.safetensors", framework="numpy") as f:
            source, checkpoint_inputs = input_metadata(f, layer, start)
            if source != manifest["records"][key] or checkpoint_inputs != manifest["inputs"]:
                raise ValueError(f"Activation source mismatch for {key}")
            if "router" in keys and "routed_bfp4" in f.keys():
                keys.add("routed_bfp4")
            for tensor in keys:
                width = FlashConfig.NUM_ROUTED_EXPERTS if tensor == "router" else cfg["hidden_size"]
                if (
                    tensor not in f.keys()
                    or f.get_slice(tensor).get_shape() != [CHUNK, width]
                    or f.get_slice(tensor).get_dtype() != "F32"
                ):
                    raise ValueError(f"Missing or invalid {tensor} in {key}")
    return len(required)


def serving_moe_inputs(cfg, checkpoint, env):
    """Check both ranks' four independent B1 calls before opening the Galaxy."""
    groups = moe_replay_groups(
        env["M5_BLOCK_INPUTS"],
        moe_fixture_starts(chunks=3),
        env["M5_GOLDEN"],
        json.loads(env.get("M5_MOE_EXTRA_REPLAYS", "[]")),
    )
    if len(groups) != 2 or list(groups[1][1]) != [53760]:
        raise ValueError("Expected three initial MoE chunks and one independent chunk at 53760")
    primary, other = (manifest for _, _, manifest in groups)
    if primary["tokens"][: 3 * CHUNK] == other["tokens"][: 3 * CHUNK]:
        raise ValueError("The two MoE prompts must be distinct")
    if not primary["inputs"] or primary["inputs"] != other["inputs"]:
        raise ValueError("MoE prompts must use the same checkpoint")
    for folder, starts, manifest in groups:
        check_inputs(cfg, checkpoint, folder, manifest, "moe", starts)
    return groups


def _environment(rank, flags, starts):
    # Isolate each process from all other opt-in experiments in the calling shell.
    env = dict(os.environ)
    for _, control, candidate in _TRIALS.values():
        for name in (control or {}).keys() | candidate.keys():
            env.pop(name, None)
    for name in (
        "M5_SWEEP_PAYLOADS",
        "M5_SWEEP_MOE_LAYERS",
        "M5_PROFILE_DIR",
        "M5_MOE_CALIBRATION",
        "M5_MOE_CONVERSION",
        "M5_MOE_UP_RESIDUAL",
        "M5_MOE_EXTRA_REPLAYS",
    ):
        env.pop(name, None)
    env.update({key: str(Path(env[key]).resolve()) for key in ("M5_CHECKPOINT", "M5_BLOCK_INPUTS", "M5_GOLDEN")})
    env.update(
        M5_RANK=str(rank),
        M5_SWEEP_BLOCKS="1",
        M5_MOE_START=str(starts[0]),
        M5_MOE_CHUNKS=str(len(starts)),
        MOE_PERF_BARRIER="1",
        **flags,
    )
    return env


def _tray(folder):
    # Use the donor launcher's actual assignment. Device numbers depend
    # on the host. List positions are not profiler chip IDs.
    with (folder / "tests.log").open(errors="replace") as stream:
        prefix = f"4x4 stage, {folder.name} half: TT_VISIBLE_DEVICES="
        # The launcher may first generate the per-host binding.
        line = next((s.strip() for s in stream if s.startswith(prefix)), None)
    if line is None:
        raise ValueError(f"Missing {folder.name} device assignment")
    devices = [int(v) for v in line[len(prefix) :].split(",")]
    if len(set(devices)) != 16 or len(devices) != 16 or min(devices) < 0:
        raise ValueError(f"Invalid {folder.name} device assignment")
    return devices


def _read_run(folder, expected, starts, code):
    """Keep completed measurements on a gate failure. Never count an interrupted or skipped run."""
    cases = ElementTree.parse(folder / "tests.xml").findall(".//testcase")
    failures = [c.attrib["name"] for c in cases if c.find("failure") is not None]
    if (
        len(cases) != len(expected)
        or any(c.find("error") is not None or c.find("skipped") is not None for c in cases)
        or code != int(bool(failures))
    ):
        raise RuntimeError(f"Incomplete pytest run in {folder}")
    want = {
        (kind, layer, offset)
        for kind, layer in expected
        for offset in (starts if kind == "moe" else TRACE_US.get(kind, (0,)))
    }
    rows = list(logged_cases([folder / "tests.log"]))
    if len(rows) != len(want) or {(r["block"], r["layer"], r["start"]) for r in rows} != want:
        raise RuntimeError(f"Missing, duplicate or unexpected block measurements in {folder}")
    for row in rows:
        if row["fabric_payload_bytes"] != FlashConfig.FABRIC_PAYLOAD_SIZE:
            raise ValueError("Wrong fabric payload")
        if row["block"] == "moe":
            if row.get("moe_perf_barrier") is not True:
                raise ValueError("Expected synchronized MoE program timings")
            if not row.get("owner_profile") or not row.get("dispatch_traffic"):
                raise ValueError("Expected a profiler chip map and dispatch counts for each MoE case")
    return rows, failures


def _benchmark(cfg, block, starts, root, env, trays):
    stages, failures = [], []
    for rank, half in enumerate(("top", "bottom")):
        folder = root / half
        folder.mkdir(parents=True)
        args = ["bash", str(_LAUNCHER), "--half", half, "--", str(_TEST), "-sq", "--tb=short"]
        if block:
            args.extend(("-k", block))
        args.append(f"--junitxml={folder}/tests.xml")
        print(f"Running {root.name} on {half}, log in {folder}", flush=True)
        with (folder / "tests.log").open("w") as log:
            run = subprocess.run(
                args,
                cwd=_PACKAGE.parents[2],
                env=dict(_environment(rank, env, starts), M5_PROFILE_DIR=str(folder / "profiles")),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        rows, failed = _read_run(folder, _cases(cfg, block, rank), starts, run.returncode)
        devices = _tray(folder)
        if trays.setdefault(half, devices) != devices:
            raise ValueError("Changed tray assignment between runs")
        if half == "bottom" and set(devices).intersection(trays["top"]):
            raise ValueError("Overlapping 4x4 stages")
        stages.append(rows)
        failures.extend(failed)
    return stages, failures


def qualify(trial, output, *, start=0, chunks=1, inputs_only=False, candidate_first=False):
    block, control, candidate = _TRIALS[trial]
    if candidate_first and control is None:
        raise ValueError("Reversing the order requires a separate control run")
    starts = moe_fixture_starts(start, chunks)
    if block != "moe" and (start != 0 or chunks != 1):
        raise ValueError("Only an MoE trial accepts alternate prompt offsets")
    checkpoint, replay, inputs = (
        Path(os.environ[k]).resolve() for k in ("M5_CHECKPOINT", "M5_GOLDEN", "M5_BLOCK_INPUTS")
    )
    cfg = load_config(checkpoint)
    manifest = json.loads((replay / "manifest.json").read_text())
    fixtures = check_inputs(cfg, checkpoint, inputs, manifest, block, starts)
    print(f"Verified headers of {fixtures} activation fixtures for {trial}")
    if inputs_only:
        return
    if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        raise ValueError("Timing requires a physical Galaxy")
    output = output.resolve()
    output.mkdir()
    failures, trays, runs = {}, {}, {}
    label = "baseline" if block is None else "candidate"
    order = [(label, candidate)]
    if control is not None:
        order.insert(1 if candidate_first else 0, ("control", control))
    for name, flags in order:
        runs[name], failures[name] = _benchmark(cfg, block, starts, output / name, flags, trays)
    rows, base = runs[label], runs.get("control")
    records = manifest["records"]
    if block is None:
        result = report(cfg, *rows, records=records)
    elif block == "moe":
        result = compare_moe(cfg, rows, base, start=start, chunks=chunks, records=records)
    elif block == "gdp":
        result = scan_sweep(cfg, rows, base, records=records)
    elif control is None:
        result = qkv_sweep(cfg, rows, records=records)
    else:
        result = dispatch_sweep(cfg, rows, base, records=records)
    metrics = result.get("replay_comparison", result)
    passed = metrics["timing_passes"] == metrics["timing_cases"] and not any(failures.values())
    if block is None:
        passed &= not (result["raw_failures"] or result["stored_moe_failures"])
    else:
        passed &= (
            metrics["original_passes"] == metrics["original_cases"]
            and metrics["stored_passes"] == metrics["stored_cases"]
        )
    result.update(
        trial=trial, run_order=list(runs), visible_devices=trays, pytest_failures=failures, gates_passed=passed
    )
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{metrics['timing_passes']}/{metrics['timing_cases']} timing gates, {sum(map(len, failures.values()))} pytest failures"
    )
    if not passed:
        raise SystemExit(f"Block gates failed. See {output / 'report.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=_TRIALS)
    parser.add_argument("output", type=Path, nargs="?", help="New directory for logs, XML, device profiles and report")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--candidate-first", action="store_true", help="Run both candidate stages before the control")
    parser.add_argument("--inputs-only", action="store_true", help="Check fixture provenance without opening a Galaxy")
    args = parser.parse_args()
    if not args.inputs_only and args.output is None:
        parser.error("Choose a new output directory for timing results")
    qualify(**vars(args))
