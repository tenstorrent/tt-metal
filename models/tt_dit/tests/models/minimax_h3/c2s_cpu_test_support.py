# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the C2S CPU test files (`test_c2s_keyframes_minimax_h3.py`, `test_c2s_references_minimax_h3.py`,
`test_c2s_stepcache_minimax_h3.py`, `test_c2s_presets_minimax_h3.py`, `test_c2s_bench_jobs_minimax_h3.py`): the
served sizes, the loader of the pipeline modules that works under pytest in the tree and in a plain-script run by
path, the skip helpers of the test groups, the small helpers and the plain-script runner. Standard library only
besides the optional `pytest` and `torch` probed here; `euler` imports torch when called."""

from __future__ import annotations

import ast
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path

try:
    import pytest
except ImportError:  # the plain-script run on a machine without pytest
    pytest = None

try:
    import torch
except ImportError:  # no torch here: the standard-library group only
    torch = None

HERE = Path(__file__).resolve().parent
TREE_ROOT = Path(os.environ.get("C2S_TREE_ROOT") or HERE.parents[4])
PIPELINES = TREE_ROOT / "models" / "tt_dit" / "pipelines" / "minimax_h3"
_STANDIN = "c2s_cpu_unit_pkg"

# Served sizes: 1344x768 = latent 48x84 = 24x42 tokens, 24 latent channels, patch 1x2x2.
SPATIAL = (40.81406110037094, 1.9691963311140177)
TEMPORAL = (2.684677, 1.017587)
WINDOW_FLOOR = (17, 12, 21)
TOKEN_GRIDS = ((12, 21), (16, 28), (20, 35), (24, 42))
FULL_LATENT = (48, 84)
LATENT_GRIDS = tuple((h * 2, w * 2) for h, w in TOKEN_GRIDS)
CHANNELS = 24  # vae_minimax_h3.py: latent_channels (shape only here)
PATCH = (1, 2, 2)
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
# The distilled students' raw sigma grids (before the video shift).
FLASH_RAW_GRID = (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0)
HYPERFLOW_RAW_GRID = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)


# True in a plain-script run (`run_as_script`): `skip` raises `Skip` instead of calling pytest, and the ttnn group
# is never reached.
AS_SCRIPT = False


class Skip(Exception):
    """Raised by `skip` in a plain-script run (under pytest it calls `pytest.skip`)."""


def skip(reason: str):
    if pytest is not None and not AS_SCRIPT:
        pytest.skip(reason)
    raise Skip(reason)


def need_torch():
    """The torch group runs where torch is installed (the host's venv); skipped elsewhere."""
    if torch is None:
        skip("torch is not installed here (the torch group runs on the host's venv)")


def need_ttnn():
    """The ttnn group runs under pytest in the tree only (never in a plain-script run or with C2S_NO_TTNN=1)."""
    if AS_SCRIPT or os.environ.get("C2S_NO_TTNN"):
        skip("the ttnn group runs under pytest in the tree (C2S_NO_TTNN or a plain-script run: ttnn is not imported)")
    pytest.importorskip("ttnn")


def raises(fn, kind=ValueError, match: str | None = None) -> bool:
    try:
        fn()
    except kind as error:
        if match is not None and match not in str(error):
            raise AssertionError(f"expected {match!r} in the error, got: {error}") from None
        return True
    raise AssertionError(f"expected {kind.__name__}")


def load_module(name: str):
    """A module of `models/tt_dit/pipelines/minimax_h3` by its relative import under pytest in the tree, else
    through a stand-in package pointing at that folder (its relative imports of its neighbours still work)."""
    if __package__:
        try:
            return importlib.import_module(f"{__package__.rsplit('.', 3)[0]}.pipelines.minimax_h3.{name}")
        except ModuleNotFoundError:
            # A missing dependency (the package's own __init__ chain needs ttnn and torch): the stand-in below loads
            # the module by itself. Any other import error is the module's own and is raised as it is.
            pass
    if _STANDIN not in sys.modules:
        package = types.ModuleType(_STANDIN)
        package.__path__ = [str(PIPELINES)]
        sys.modules[_STANDIN] = package
    return importlib.import_module(f"{_STANDIN}.{name}")


def source(name: str) -> str:
    return (PIPELINES / f"{name}.py").read_text(encoding="utf-8")


def module_constants(name: str, wanted: tuple[str, ...]) -> dict:
    """Module-level constants of a pipeline file read with `ast` (the file itself imports ttnn)."""
    found = {}
    for node in ast.parse(source(name)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                found[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
            found[node.target.id] = ast.literal_eval(node.value)
    missing = set(wanted) - set(found)
    assert not missing, f"{name}.py: {sorted(missing)} not found as literal module constants"
    return found


def shifted(raw, shift: float) -> list[float]:
    """`scheduler.shift_sigmas` in plain Python: `s * u / (1 + (s - 1) * u)`."""
    return [shift * u / (1.0 + (shift - 1.0) * u) for u in raw]


def clean_request(**overrides) -> dict:
    """A mode `c2s` request dict with the clean spatial law and delta 0.002, the base of the CPU tests' requests;
    `overrides` add or replace keys."""
    return {"mode": "c2s", "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]}, "delta": 0.002, **overrides}


def clean_config(schedule, eta=0.7, retime: bool = True):
    """The clean C2S setting (delta 0.002) on the served grids."""
    return schedule.C2SConfig(
        spatial=schedule.PowerLaw(*SPATIAL),
        delta=0.002,
        eta=eta,
        temporal=schedule.PowerLaw(*TEMPORAL),
        grids=TOKEN_GRIDS,
        window_floor=WINDOW_FLOOR,
        retime=retime,
    )


def euler(video_rows, audio_rows, video_sigmas, audio_sigmas, after_step=None):
    """A stand-in for the base `_denoise` loop: one Euler step per sigma interval on fabricated velocities."""
    import torch

    steps = int(video_sigmas.numel()) - 1
    for i in range(steps):
        velocity = torch.tanh(0.7 * video_rows + 0.3 * video_sigmas[i]) + 0.05 * audio_rows.mean()
        audio_velocity = 0.5 * audio_rows - 0.2 * audio_sigmas[i] + 0.01 * video_rows.mean()
        video_rows = video_rows + (video_sigmas[i + 1] - video_sigmas[i]) * velocity
        audio_rows = audio_rows + (audio_sigmas[i + 1] - audio_sigmas[i]) * audio_velocity
        if after_step is not None:
            after_step(i, steps, float(video_sigmas[i + 1]))
    return video_rows, audio_rows


def run_as_script(namespace: dict) -> int:
    """Run every `test_*` function of a test module (its `globals()`) in name order, the plain-script entry point:
    PASS / SKIP / FAIL per test, a fresh temporary folder for a test that takes `tmp_path`; 1 on any FAIL."""
    global AS_SCRIPT
    AS_SCRIPT = True
    failed = 0
    for name, function in sorted(namespace.items()):
        if not name.startswith("test_") or not callable(function):
            continue
        code = function.__code__
        with tempfile.TemporaryDirectory() as folder:
            try:
                function(Path(folder)) if "tmp_path" in code.co_varnames[: code.co_argcount] else function()
                print(f"PASS  {name}")
            except Skip as reason:
                print(f"SKIP  {name}  ({reason})")
            except Exception as error:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL  {name}  {type(error).__name__}: {error}")
    torch_text = "yes" if torch is not None else "no"
    print(f"tree root {TREE_ROOT}; torch {torch_text}; failed {failed}")
    return 1 if failed else 0
