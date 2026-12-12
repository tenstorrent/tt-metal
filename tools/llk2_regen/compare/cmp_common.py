# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for compare.py and timing.py: specs, tolerances, case files, env toggles, device, JSON.

Usage: imported by compare.py and timing.py.
"""
from __future__ import annotations

import contextlib
import datetime
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from cmp_metrics import DEFAULT_TOLERANCES, TOL_KEYS

SIDE_KEYS = (
    "kernel",
    "defines",
    "compile_args",
    "named_compile_args",
    "math_fidelity",
    "fp32_dest_acc_en",
    "math_approx_mode",
    "dst_full_sync_en",
    "bfp8_pack_precise",
    "unpack_to_dest_mode",
    "compute_rt",
)


def load_json_arg(value: str | None):
    """A JSON string, or @file / a path to a .json/.yaml file."""
    if value is None:
        return None
    v = value[1:] if value.startswith("@") else value
    p = Path(v)
    if value.startswith("@") or (p.suffix in (".json", ".yaml", ".yml") and p.exists()):
        text = p.read_text()
        if p.suffix in (".yaml", ".yml"):
            import yaml

            return yaml.safe_load(text)
        return json.loads(text)
    return json.loads(value)


def deep_merge(a: dict, b: dict | None) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def side_config(spec: dict, which: str, override: dict | None) -> dict:
    side = deep_merge(deep_merge(spec.get("common") or {}, spec.get(which) or {}), override)
    bad = set(side) - set(SIDE_KEYS)
    if bad:
        raise ValueError(f"side {which}: unknown keys {sorted(bad)}; allowed {SIDE_KEYS}")
    if "kernel" not in side:
        raise ValueError(f"side {which}: no kernel")
    return side


def resolve_tolerance(
    cli_tol: dict | None, spec_tol: dict | None, run_dir: str | None, tol_class: str
) -> tuple[dict, str]:
    if cli_tol is not None:
        return cli_tol, "cli"
    if spec_tol is not None:
        return spec_tol, "spec"
    if run_dir:
        import yaml

        cfg = yaml.safe_load((Path(run_dir) / "run.yaml").read_text()) or {}
        tols = cfg.get("tolerances") or {}
        if tol_class in ("op", "kernel") and tols.get(tol_class):
            return dict(tols[tol_class]), f"run.yaml:{tol_class}"
        if (tols.get("classes") or {}).get(tol_class):
            # run.yaml classes carry a free-text "note"; it is not a bound
            cls = {k: v for k, v in tols["classes"][tol_class].items() if k != "note"}
            return cls, f"run.yaml:classes.{tol_class}"
        if tols:
            raise ValueError(f"run.yaml has tolerances but no {tol_class!r}")
    base = "kernel" if tol_class == "kernel" else "op"
    return dict(DEFAULT_TOLERANCES[base]), f"default:{base} (docs/contracts.md example; run.yaml not frozen)"


def check_tol(tol: dict) -> dict:
    bad = set(tol) - set(TOL_KEYS)
    if bad:
        raise ValueError(f"unknown tolerance keys {sorted(bad)}; allowed {TOL_KEYS}")
    return tol


def load_case(ref: str):
    """'path/to/file.py:func' -> the function."""
    path, _, name = ref.rpartition(":")
    if not path:
        raise ValueError(f"--case wants file.py:function, got {ref!r}")
    spec = importlib.util.spec_from_file_location(f"llk2_case_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def parse_env(items: list[str] | None) -> dict:
    """['K=V', 'K='] -> {'K': 'V', 'K': None}; an empty value unsets the variable."""
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise ValueError(f"env item {it!r} must be K=V (K= unsets)")
        out[k] = v if v != "" else None
    return out


def side_envs(switch: str | None, a_env: dict, b_env: dict) -> tuple[dict, dict]:
    a, b = {}, {}
    if switch:
        a[switch] = None
        b[switch] = "1"
    a.update(a_env)
    b.update(b_env)
    return a, b


@contextlib.contextmanager
def applied_env(env: dict):
    old = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def captured_fds(lines_out: list, pattern: str = r"^.*LLK2_SWITCH_\w+.*$"):
    """Capture C++ stdout/stderr (fd 1 and 2) while the block runs, echo it, and collect lines matching pattern."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 1)
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
            tmp.seek(0)
            text = tmp.read().decode(errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            rx = re.compile(pattern)
            lines_out.extend(m.group(0).strip() for m in (rx.search(l) for l in text.splitlines()) if m)


def env_info() -> dict:
    root = os.environ.get("TT_METAL_HOME") or os.environ.get("TT_METAL_RUNTIME_ROOT")
    sha = None
    if root:
        try:
            sha = (
                subprocess.run(
                    ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
                ).stdout.strip()
                or None
            )
        except Exception:
            sha = None
    keys = (
        "TT_METAL_HOME",
        "TT_METAL_SFPI_PATH",
        "TT_METAL_CACHE",
        "TT_LLK2",
        "TT_LLK2_KEEP_1_0",
        "SFPI_EXTRA_FLAGS",
        "ARCH_NAME",
        "TT_METAL_SIMULATOR",
    )
    return {
        "tt_metal_sha": sha,
        "python": sys.executable,
        "host": os.uname().nodename,
        **{k: os.environ.get(k) for k in keys},
    }


def open_device(device_id: int = 0, mesh: str | None = None, fabric: str | None = None):
    import ttnn

    if fabric:
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, fabric))
    if mesh:
        r, c = (int(v) for v in mesh.lower().split("x"))
        return ttnn.open_mesh_device(ttnn.MeshShape(r, c))
    return ttnn.open_device(device_id=device_id)


def close_device(dev, mesh: str | None = None, fabric: str | None = None):
    import ttnn

    if mesh:
        ttnn.close_mesh_device(dev)
    else:
        ttnn.close_device(dev)
    if fabric:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def device_info(dev) -> dict:
    try:
        g = dev.compute_with_storage_grid_size()
        grid = [g.x, g.y]
    except Exception:
        grid = None
    try:
        arch = str(dev.arch())
    except Exception:
        arch = None
    try:
        n = dev.get_num_devices()
    except Exception:
        n = 1
    return {"arch": arch, "grid": grid, "num_devices": n}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: str, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(p)
