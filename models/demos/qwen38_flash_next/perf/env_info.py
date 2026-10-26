# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a benchmark result was measured on: repo commits, ttsim / firmware / KMD versions and the host setup.

Everything here is read from files, git and `tt-smi -s`; nothing opens a device. The record is written next to
every result (env.json) so a later run can be checked against the pinned baseline.
"""

import glob
import json
import os
import platform
import subprocess
from pathlib import Path

TT_METAL_ROOT = Path(__file__).resolve().parents[4]
HOME = Path.home()

# The three repos of the bring-up (CLAUDE.md); override a path with QWEN38_BENCH_REPO_<NAME> (e.g. _TT_METAL).
REPOS = {
    "tt_metal": TT_METAL_ROOT,
    "vllm_tt_plugin": HOME / "tenstorrent/tenstorrent-vllm-tt-plugin",
    "tt_inference_server": HOME / "tenstorrent/tenstorrent-tt-inference-server",
}

# Environment variables that change what or how the benchmark runs.
ENV_PREFIXES = ("TT_", "TTNN_", "HF_MODEL", "HF_HUB_OFFLINE", "QWEN38_", "MESH_DEVICE", "ARCH_NAME")


def _run(cmd, cwd=None, timeout=60):
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def git_info(name, path):
    path = Path(os.environ.get(f"QWEN38_BENCH_REPO_{name.upper()}", path))
    if not (path / ".git").exists():
        return {"path": str(path), "error": "not a git checkout"}
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=path)
    # The last commit of origin/main this checkout contains: the main revision a branch result stands on.
    main = _run(["git", "merge-base", "HEAD", "origin/main"], cwd=path)
    return {
        "path": str(path),
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=path),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=path),
        "describe": _run(["git", "log", "-1", "--format=%h %s"], cwd=path),
        "main_commit": main,
        "main_describe": main and _run(["git", "log", "-1", "--format=%h %s", main], cwd=path),
        # Tracked files only: a dirty tree means the result is not reproducible from the commit alone.
        "dirty_files": status.splitlines() if status else [],
    }


def ttsim_info():
    sim_lib = os.environ.get("TT_METAL_SIMULATOR")
    return {
        "pinned_version": _read(TT_METAL_ROOT / "tt_metal/ttsim-version"),
        "bench_sim_version": os.environ.get("QWEN38_SIM_VERSION", "v1.10.9"),
        "active_library": os.path.realpath(sim_lib) if sim_lib else None,
    }


def device_info(run_tt_smi=True):
    """KMD version and per-board firmware from `tt-smi -s` (a telemetry snapshot; the mesh must not be open)."""
    info = {"kmd": _read("/sys/module/tenstorrent/version"), "num_dev_nodes": len(glob.glob("/dev/tenstorrent/[0-9]*"))}
    if not run_tt_smi:
        return info
    raw = _run(["tt-smi", "-s"], timeout=120)
    if raw is None:
        info["tt_smi_error"] = "tt-smi -s failed or not found"
        return info
    try:
        snap = json.loads(raw[raw.index("{") :])
    except ValueError:
        info["tt_smi_error"] = "could not parse tt-smi -s output"
        return info
    info["driver"] = snap.get("host_info", {}).get("Driver")
    info["host_sw_vers"] = snap.get("host_sw_vers")
    firmwares = [d.get("firmwares", {}) for d in snap.get("device_info", [])]
    # One entry per distinct firmware set; a mixed Galaxy shows up as more than one.
    distinct = {json.dumps(f, sort_keys=True) for f in firmwares}
    info["firmwares"] = [json.loads(f) for f in sorted(distinct)]
    info["boards"] = len(firmwares)
    return info


def host_info():
    governors = sorted({_read(p) for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")} - {None})
    cpu_model = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    mem_kb = next(
        (int(l.split()[1]) for l in (_read("/proc/meminfo") or "").splitlines() if l.startswith("MemTotal")), None
    )
    return {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "os": _run(["lsb_release", "-ds"]),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        # Host-side numbers depend on it; anything but "performance" is flagged in the report.
        "cpu_governor": governors,
        "cpu_boost": _read("/sys/devices/system/cpu/cpufreq/boost"),
        "mem_total_gb": round(mem_kb / 2**20, 1) if mem_kb else None,
        "loadavg": _read("/proc/loadavg"),
    }


def python_info():
    versions = {"python": platform.python_version()}
    for mod in ("torch", "numpy", "transformers", "ttnn"):
        try:
            versions[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:  # an import failure must not stop the record
            versions[mod] = None
    return versions


def collect(run_tt_smi=True):
    return {
        "repos": {name: git_info(name, path) for name, path in REPOS.items()},
        "ttsim": ttsim_info(),
        "device": device_info(run_tt_smi),
        "host": host_info(),
        "python": python_info(),
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)},
    }


def warnings(env):
    """Conditions that make a result unfit as a baseline."""
    out = []
    if env["host"]["cpu_governor"] != ["performance"]:
        out.append(f"CPU governor is {env['host']['cpu_governor']}, not 'performance'")
    for name, repo in env["repos"].items():
        if repo.get("dirty_files"):
            out.append(f"{name} has uncommitted changes: {', '.join(repo['dirty_files'][:5])}")
    if env["device"].get("tt_smi_error"):
        out.append(env["device"]["tt_smi_error"])
    if len(env["device"].get("firmwares", [])) > 1:
        out.append("boards report different firmware versions")
    return out


if __name__ == "__main__":
    print(json.dumps(collect(run_tt_smi=False), indent=2))
