# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the serving loop lives: the plugin tenstorrent/vllm-tt-plugin-hy4, package ``vllm_tt_plugin.hy4``.

tt-metal keeps the model (``board_engine.BoardEngine`` and below: the device steps); what decides between the steps
(the scheduler, the policy, the store's books, the prompt side, the standalone server, the simulators) is the
plugin's, and the modules that used to hold it here (``policy``, ``config``, ``engine``, ``scheduler``, ``prompt``,
``server``, ``pass_shape``, ``sim_policy``, ``sim_blocks``, ``summarize``, ``analyze_run``, ``bench_host``,
``vllm_renderer``; ``kv_store/manager.py``) are the plugin's modules under their old names: importing this module
makes the plugin importable, and each of them then IS the plugin's module (``moved``), so there is one copy of every
rule whichever name a script imports.

The plugin's ``src`` is found, in this order:
    1. already importable (the plugin is installed, or its ``src`` is on PYTHONPATH: the vLLM environment);
    2. ``$HY4_PLUGIN/src``: a checkout of the plugin named by the environment;
    3. a checkout named ``vllm-tt-plugin-hy4`` beside this tt-metal tree or beside its parent directory.
Its ``hy4`` package needs no vLLM and keeps to Python 3.10: this tree's own environment imports it from the path.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

NAME = "vllm-tt-plugin-hy4"
TREE = Path(__file__).resolve().parents[5]  # (this tt-metal checkout)


def _has_loop(src: Path) -> bool:
    return (src / "vllm_tt_plugin" / "hy4" / "scheduler.py").is_file()


def find() -> Path:
    """The plugin's ``src`` directory with the serving loop in it; it is put on ``sys.path`` when it is not there."""
    spec = importlib.util.find_spec("vllm_tt_plugin")
    here = [Path(p).parent for p in (spec.submodule_search_locations or [])] if spec is not None else []
    for src in here:
        if _has_loop(src):
            return src
    tried = [str(p) for p in here]
    env = os.environ.get("HY4_PLUGIN")
    candidates = ([Path(env) / "src"] if env else []) + [TREE.parent / NAME / "src", TREE.parent.parent / NAME / "src"]
    for src in candidates:
        tried.append(str(src))
        if _has_loop(src):
            if "vllm_tt_plugin" in sys.modules:  # (another copy was imported already: its modules would be mixed)
                raise ImportError(
                    f"vllm_tt_plugin is imported from {here} and has no hy4 package (the serving loop); put {src} "
                    "first on PYTHONPATH"
                )
            sys.path.insert(0, str(src))
            importlib.invalidate_caches()
            return src
    raise ImportError(
        "the serving loop of Hy4-preview lives in the plugin tenstorrent/vllm-tt-plugin-hy4 (package "
        f"vllm_tt_plugin.hy4) and was not found; set HY4_PLUGIN to a checkout of it. Looked in: {', '.join(tried)}"
    )


SRC = find()


def moved(old_name: str, new_name: str):
    """The plugin's module ``vllm_tt_plugin.hy4.<new_name>`` under the name ``old_name`` it had in this tree. Run as
    a script (``python -m <old name>``) it runs the plugin's module as that script."""
    target = f"vllm_tt_plugin.hy4.{new_name}"
    if old_name == "__main__":
        import runpy

        runpy.run_module(target, run_name="__main__", alter_sys=True)
        return None
    module = importlib.import_module(target)
    sys.modules[old_name] = module
    return module
