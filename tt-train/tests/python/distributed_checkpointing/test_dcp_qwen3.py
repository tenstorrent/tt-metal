# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The qwen3 example's tensor-parallel model through ``ttml.distributed_checkpointing``, saved on one world and
loaded on another: each world in its own process (``dcp_qwen3_driver.py``), as in ``test_dcp_cross_world.py``.

Every case saves after two training steps and loads onto a fresh model: on the same world, where everything must come
back exactly, or on another TP size or a DP x TP mesh, where the parameters, the AdamW moments and the train state
must come back exactly and the logits and the step after the load within the cross-world tolerances. The variants
cover what the qwen3 example declares for checkpoints:

- tied (vocab 300, saved on TP 2): the fused ``kv_proj`` and the tied LM head padded to ``32 * tp`` rows (320 rows at
  TP 2, 384 at TP 4, 512 at TP 8), loaded on the same world, on TP 4 and 8, and on DP 2 x TP 2;
- untied with attention biases (vocab 296, saved on TP 4, loaded on TP 2 and 8): the untied embedding padded the same
  way, the untied LM head keeping the logical vocab with shards that end inside a tile (148, 74 and 37 rows), and
  ``kv_proj``'s fused bias;
- LoRA adapters on every projection (tied, vocab 300, saved on TP 2, loaded on TP 4 and 8), ``lora_B`` following
  ``kv_proj``'s fused rows.

A host with too few chips for a world skips that case, as a QuietBox skips TP 8.
"""

import os
import sys

import pytest
from dcp_harness import MGD_DIR, run_checked

# Each child is one process opening a mesh and training or loading the small qwen3. From an empty kernel cache, as a CI
# runner starts, the first child (the tied save, which compiles most of the kernels) took 255 s on a loudbox and every
# other child 27-113 s. A hung child fails after 7 minutes.
CHILD_TIMEOUT_S = 420
pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(2 * CHILD_TIMEOUT_S + 60)]

DRIVER = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp_qwen3_driver.py")]

WORLDS = {  # name: (mesh dp x tp, descriptor, devices needed)
    "tp2": ("1x2", "bh_1_2_line_line.textproto", 2),
    "tp4": ("1x4", "bh_1_4_line_line.textproto", 4),
    "tp8": ("1x8", "bh_1_8_line_line.textproto", 8),
    "dp2_tp2": ("2x2", "bh_2_2_line_line.textproto", 4),
}
MODELS = {  # name: (the save world, its model flags)
    "tied": ("tp2", ("--tie", "--vocab", "300")),
    "untied": ("tp4", ("--vocab", "296", "--bias")),
    "lora": ("tp2", ("--tie", "--vocab", "300", "--lora")),
}
CASES = [
    ("tied", "tp2", ("--same-layout",)),
    ("tied", "tp4", ()),
    ("tied", "tp8", ()),
    ("tied", "dp2_tp2", ()),
    ("untied", "tp2", ()),
    ("untied", "tp8", ()),
    ("lora", "tp4", ()),
    ("lora", "tp8", ()),
]


def _world_args(name: str) -> list[str]:
    mesh, mgd, _ = WORLDS[name]
    return ["--mesh", mesh, "--mgd", os.path.join(MGD_DIR, mgd)]


def _run(args: list[str], what: str) -> str:
    lines = run_checked(DRIVER + args, what, CHILD_TIMEOUT_S, needs_tt_run=False, save=args[0] == "save")
    for line in lines:
        if "max |diff| / max |ref|" in line:
            print(f"{what}: {line}")
    return "\n".join(lines)


_SAVED: dict[str, str | None] = {}


def _saved_checkpoint(model: str, tmp_path_factory) -> str:
    """Save once per model: the cases that load the same model share its checkpoint. A save that failed fails the
    model's later cases at once instead of running it again."""
    if model not in _SAVED:
        _SAVED[model] = None
        save_world, flags = MODELS[model]
        ckpt = str(tmp_path_factory.mktemp(f"qwen3_{model}") / "step_0000002")
        _run(["save", "--dir", ckpt, *_world_args(save_world), *flags], f"{model} save on {save_world}")
        _SAVED[model] = ckpt
    if _SAVED[model] is None:
        pytest.fail(f"the {model} save failed in an earlier case")
    return _SAVED[model]


@pytest.mark.parametrize("model,load_world,flags", CASES, ids=[f"{m}_{MODELS[m][0]}->{w}" for m, w, _ in CASES])
def test_qwen3_checkpoint_loads_onto_another_world(
    tmp_path_factory, release_metal_env, skip_if_host_too_small, model, load_world, flags
):
    devices = max(WORLDS[MODELS[model][0]][2], WORLDS[load_world][2])
    skip_if_host_too_small((devices,), f"{model} saved on {MODELS[model][0]} and loaded on {load_world}")
    release_metal_env()  # the children open the chips
    ckpt = _saved_checkpoint(model, tmp_path_factory)
    out = _run(["load", "--dir", ckpt, *_world_args(load_world), *flags], f"{model} load on {load_world}")
    assert "RESULT: OK" in out, out.splitlines()[-8:]
