# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The built-in training presets of this machine's device type, each run at its limits: a short SST-2 job as long
and as wide as the preset allows, whose validation loss must fall. What a preset's limits claim is what this ran, on
the model whose config.json has the preset's hf_config.

    TT_TRAINING_DEVICE_TYPE=p150 python -m pytest tt-train/tests/e2e/test_training_presets.py

``TT_TRAINING_DEVICE_TYPE`` names the device types to run (comma-separated: a machine with 4 Blackhole chips runs
p150, p300 and p300x2). Without it, nothing runs. Each preset runs in a process of its own, through
``python -m ttml.jobs --preset``, as a user runs one: each opens its own mesh.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys

import pytest
import yaml

from ttml.jobs import presets
from ttml.jobs.config import read_device
from ttml.jobs.device import plan_mesh
from ttml.jobs.model import resolve_hf_dir

DEVICE_TYPES = [t.strip().lower() for t in os.environ.get("TT_TRAINING_DEVICE_TYPE", "").split(",") if t.strip()]
PRESETS = [preset for preset in presets() if preset.device_type in DEVICE_TYPES]
STEPS = 6


def _job(preset) -> dict:
    """An SST-2 job at the preset's limits: every batch is padded to its sequence length, and each data-parallel
    device takes as many sequences as its tokens a device allow."""
    length = preset.limits.max_sequence_length
    devices = plan_mesh(read_device({"training_config": {}, **preset.config})).dp_size
    batch = max(1, preset.limits.max_tokens_per_device // length) * devices
    sft = {"data": {"provider": "sst2", "options": {"max_validation_examples": 2 * batch}}}
    if preset.method == "lora":
        sft["lora"] = {"r": 8, "alpha": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
    return {
        "training_config": {
            "model_source": preset.models[0],
            "seed": 0,
            "batch_size": batch,
            "validation_batch_size": batch,
            "max_steps": STEPS,
            "eval_every": 0,
            "optimizer": {"type": "AdamW", "lr": 1.0e-4 if preset.method == "lora" else 1.0e-5},
            "sft_config": sft,
        },
        "transformer_config": {"max_sequence_length": length},
    }


def test_device_type_env_names_known_presets():
    if DEVICE_TYPES and not PRESETS:
        known = sorted({p.device_type for p in presets()})
        pytest.fail(f"TT_TRAINING_DEVICE_TYPE={DEVICE_TYPES!r} matched no built-in preset (known: {known})")


@pytest.mark.requires_device
@pytest.mark.skipif(not DEVICE_TYPES, reason="TT_TRAINING_DEVICE_TYPE is not set")
@pytest.mark.parametrize("preset", PRESETS, ids=[preset.name for preset in PRESETS])
def test_a_preset_trains_at_its_limits(preset, tmp_path):
    hf_dir = resolve_hf_dir(preset.models[0])  # what the run reads; downloaded once
    assert preset.hf_config and preset.covers(hf_dir), f"{preset.name}: its hf_config is {preset.models[0]}'s"
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump(_job(preset)))
    run = subprocess.run(
        [sys.executable, "-m", "ttml.jobs", "--preset", preset.name, str(job)],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert run.returncode == 0, f"{preset.name} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}"
    losses = [float(loss) for loss in re.findall(r"validation loss (\S+)", run.stdout)]
    print(f"{preset.name}: validation loss {losses}")
    assert len(losses) == 2, f"validated before the first step and after the last; stdout:\n{run.stdout[-2000:]}"
    assert all(math.isfinite(x) for x in losses), f"{preset.name}: non-finite validation loss {losses}"
    assert losses[1] < losses[0], f"{preset.name}: the validation loss falls"
