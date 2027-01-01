# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The nightly fine-tuning leg: the Llama-3.2-1B SST-2 LoRA recipe through ``TrainingJob``, then its
last adapter merged by ``peft`` onto the ``transformers`` model, as the inference server merges it.

Overrides the recipe's gated ``meta-llama/Llama-3.2-1B`` with the pinned public copy
``unsloth/Llama-3.2-1B-Instruct`` (same pin as ``grpo_ttml_model.py``, #69124) so CI runs on pull-request branches
where no Hugging Face OIDC token is issued. torch, transformers and peft are imported outright: without them the leg
fails instead of passing as skipped.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import peft
import pytest
import torch
import transformers

import ttnn
import ttml

RECIPE = Path(__file__).resolve().parents[2] / "configs" / "training_configs" / "sft_llama_3_2_1b_sst2_lora.yaml"
# Same pinned public Llama-3.2-1B copy as grpo_ttml_model.py (#69124): runs on PR branches without an HF OIDC token.
PUBLIC_MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
PUBLIC_MODEL_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
SEQ = 64
# The adapter's effect on the logits, ttml's against the peft merge's: bf16 numerics measure a few percent, an adapter
# on the wrong rows half of it or more (see tests/python/test_peft_adapters.py).
MAX_DELTA_ERROR = 0.06


def _ttml_logits(model, ids: np.ndarray) -> np.ndarray:
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    try:
        with ttml.common.utils.run_mode(model, ttml.modules.RunMode.EVAL), ttml.common.utils.no_grad():
            logits = model(tokens, None).to_numpy(ttnn.DataType.FLOAT32)
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
    return logits.reshape(ids.shape[-1], -1)


def _hf_base_and_merged_logits(model_dir, ids, adapter_dir) -> tuple[np.ndarray, np.ndarray]:
    tensor_ids = torch.from_numpy(ids)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        base = model(tensor_ids).logits[0].numpy()
        merged = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload().eval()
        after = merged(tensor_ids).logits[0].numpy()
    return base, after


@pytest.mark.timeout(780)
@pytest.mark.skipif(
    not (Path("/dev/tenstorrent").is_dir() and any(Path("/dev/tenstorrent").iterdir())),
    reason="requires Tenstorrent device",
)
def test_the_recipe_trains_and_its_adapter_merges_with_peft(tmp_path):
    from ttml.jobs import JobCallback, TrainingJob
    from ttml.jobs.__main__ import load_config
    from ttml.jobs.model import resolve_hf_dir

    config = load_config(str(RECIPE), output_dir=str(tmp_path))
    training = config["training_config"]
    training["model_source"] = PUBLIC_MODEL_ID
    training["sft_config"].setdefault("model", {})["revision"] = PUBLIC_MODEL_REVISION
    model_dir = resolve_hf_dir(training["model_source"], PUBLIC_MODEL_REVISION)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    text = " ".join(f"Review: a {w} film\nOutput:" for w in ("fine", "dull", "moving", "tedious") * 8)
    ids = np.array([tokenizer(text)["input_ids"][:SEQ]])
    assert ids.shape == (1, SEQ), f"expected {SEQ} prompt tokens, got {ids.shape}"

    captured: dict[str, np.ndarray] = {}

    class _CaptureLogits(JobCallback):
        def on_train_begin(self, trainer):
            captured["base"] = _ttml_logits(trainer.model, ids)  # lora_B starts at zero

        def on_train_end(self, trainer):
            captured["trained"] = _ttml_logits(trainer.model, ids)

    ttml.core.distributed.release_metal_env()
    job = TrainingJob([_CaptureLogits()])
    try:
        job.setup(config)
        job.train()
    finally:
        unwinding = sys.exc_info()[0] is not None
        job.cleanup()
        try:
            ttml.core.distributed.release_metal_env()
        except Exception:
            if not unwinding:
                raise

    every, steps = training["model_save_interval"], training["max_steps"]
    states = [json.loads((tmp_path / f"ckpt-step-{s}" / "trainer_state.json").read_text()) for s in (every, steps)]
    assert all(s["val_loss"] is not None and math.isfinite(s["val_loss"]) for s in states), states
    assert (
        states[1]["val_loss"] < 0.5 * states[0]["val_loss"]
    ), f"val_loss did not drop by >50%: step {every}={states[0]['val_loss']:.4f}, step {steps}={states[1]['val_loss']:.4f}"
    adapter = tmp_path / f"ckpt-step-{steps}"
    assert json.loads((adapter / "dataset_metadata.json").read_text()) == {"dataset_loader": "SST2"}

    moved = captured["trained"] - captured["base"]
    hf_base, hf_merged = _hf_base_and_merged_logits(model_dir, ids, adapter)
    expected = hf_merged - hf_base
    vocab = expected.shape[-1]
    assert np.isfinite(moved[:, :vocab]).all() and np.isfinite(expected).all()
    base_norm = float(np.linalg.norm(hf_base))
    denom = float(np.linalg.norm(expected))
    assert (
        denom > 1e-2 * base_norm
    ), f"adapter logit delta too small to compare: ||delta||={denom:.4g}, ||base||={base_norm:.4g}"
    error = float(np.linalg.norm(moved[:, :vocab] - expected) / denom)
    print(
        f"SST-2 LoRA e2e: val_loss {states[0]['val_loss']:.4f} -> {states[1]['val_loss']:.4f}, "
        f"||delta||/||base||={denom / base_norm:.4f}, rel_delta_err={error:.4f}"
    )
    assert error < MAX_DELTA_ERROR, f"the adapter's effect is {error:.1%} off the peft merge's"
