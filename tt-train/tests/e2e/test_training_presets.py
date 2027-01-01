# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The built-in training presets of this machine's device type, each run at its limits: a short SST-2 job at the
preset's max sequence length (and LoRA limits, when applicable), whose validation loss must fall. What a preset's
limits claim is what this ran, on a local model directory whose ``config.json`` matches the preset's ``hf_config``.

    TT_TRAINING_DEVICE_TYPE=p150 python -m pytest tt-train/tests/e2e/test_training_presets.py

``TT_TRAINING_DEVICE_TYPE`` names the device types to run (comma-separated: a machine with 4 Blackhole chips runs
p150, p300 and p300x2). Without it, nothing runs. Gated Meta Llama models are resolved through pinned public mirrors
so branch CI dispatches without an HF OIDC token exercise the exact same architecture and local ``hf_config`` matching.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

import ttml
from ttml.jobs import JobCallback, TrainingJob, apply_preset, presets
from ttml.jobs.config import read_device
from ttml.jobs.device import plan_mesh
from ttml.jobs.model import resolve_hf_dir

DEVICE_TYPES = [t.strip().lower() for t in os.environ.get("TT_TRAINING_DEVICE_TYPE", "").split(",") if t.strip()]
PRESETS = [preset for preset in presets() if preset.device_type in DEVICE_TYPES]
STEPS = 6

# Pinned public copies of gated checkpoints so branch CI dispatches without an HF OIDC token exercise the presets.
PUBLIC_MODEL_MIRRORS: dict[str, tuple[str, str]] = {
    "meta-llama/Llama-3.1-8B-Instruct": (
        "unsloth/Llama-3.1-8B-Instruct",
        "4699cc75b550f9c6f3173fb80f4703b62d946aa5",
    ),
}


def _resolve_model_dir(preset) -> str:
    model_id = preset.model_id
    if model_id in PUBLIC_MODEL_MIRRORS:
        mirror_id, revision = PUBLIC_MODEL_MIRRORS[model_id]
        return resolve_hf_dir(mirror_id, revision)
    return resolve_hf_dir(model_id)


def _job(preset, hf_dir: str) -> dict:
    """An SST-2 job at the preset's limits: every batch is padded to its max sequence length, with one sequence per
    data-parallel device."""
    length = preset.limits.max_sequence_length
    devices = plan_mesh(read_device({"training_config": {}, "device_config": dict(preset.device_config)})).dp_size
    batch = devices
    sft: dict = {"data": {"provider": "sst2", "options": {"max_validation_examples": max(2, 2 * batch)}}}
    if preset.method == "lora":
        rank = preset.max_lora_rank if preset.max_lora_rank is not None else 8
        targets = (
            list(preset.allowed_lora_targets)
            if preset.allowed_lora_targets is not None
            else ["q_proj", "k_proj", "v_proj", "o_proj"]
        )
        sft["lora"] = {"r": rank, "alpha": 2 * rank, "target_modules": targets}
    default_optimizer = {"type": "AdamW", "lr": 1.0e-4 if preset.method == "lora" else 1.0e-5}
    optimizer = {k: v for k, v in default_optimizer.items() if k not in preset.optimizer_config}
    return {
        "training_config": {
            "model_source": hf_dir,
            "seed": 0,
            "batch_size": batch,
            "validation_batch_size": batch,
            "max_steps": STEPS,
            "eval_every": 0,
            "optimizer": optimizer,
            "sft_config": sft,
        },
        "transformer_config": {"max_sequence_length": length},
    }


def test_device_type_env_names_known_presets():
    if not DEVICE_TYPES:
        return
    known = {p.device_type for p in presets()}
    unknown = sorted(set(DEVICE_TYPES) - known)
    if unknown:
        pytest.fail(f"TT_TRAINING_DEVICE_TYPE contains unknown device type(s) {unknown!r} (known: {sorted(known)})")


@pytest.mark.timeout(780)
@pytest.mark.skipif(not DEVICE_TYPES, reason="TT_TRAINING_DEVICE_TYPE is not set")
@pytest.mark.skipif(
    not (Path("/dev/tenstorrent").is_dir() and any(Path("/dev/tenstorrent").iterdir())),
    reason="requires Tenstorrent device",
)
@pytest.mark.parametrize("preset", PRESETS, ids=[preset.name for preset in PRESETS])
def test_a_preset_trains_at_its_limits(preset):
    hf_dir = _resolve_model_dir(preset)
    assert preset.hf_config and preset.covers(hf_dir), f"{preset.name}: hf_config did not match {hf_dir}"
    config = apply_preset(preset.name, _job(preset, hf_dir))

    losses: list[float] = []

    class _RecordValLoss(JobCallback):
        def on_eval_end(self, trainer, step, eval_loss):
            losses.append(float(eval_loss))

    ttml.core.distributed.release_metal_env()
    job = TrainingJob([_RecordValLoss()])
    try:
        job.setup(config)
        job.train()
    finally:
        import sys

        unwinding = sys.exc_info()[0] is not None
        job.cleanup()
        try:
            ttml.core.distributed.release_metal_env()
        except Exception:
            if not unwinding:
                raise

    print(f"{preset.name}: validation loss {losses}")
    assert len(losses) == 2, f"{preset.name}: expected validation before step 1 and after step {STEPS}, got {losses}"
    assert all(math.isfinite(x) for x in losses), f"{preset.name}: non-finite validation loss {losses}"
    assert (
        losses[1] < 0.7 * losses[0]
    ), f"{preset.name}: validation loss did not fall by >30% ({losses[0]:.4f} -> {losses[1]:.4f})"
