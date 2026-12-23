# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The nightly fine-tuning leg: the Llama-3.2-1B SST-2 LoRA recipe through ``python -m ttml.jobs``, then its
last adapter merged by ``peft`` onto the ``transformers`` model, as the inference server merges it.

Needs the gated Llama-3.2-1B (a Hugging Face token) and GLUE; the leg runs in the nightly ``finetuning`` category.
torch, transformers and peft are imported outright: without them the leg fails instead of passing as skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import peft
import torch
import transformers

import ttnn
import ttml

RECIPE = Path(__file__).resolve().parents[2] / "configs" / "training_configs" / "sft_llama_3_2_1b_sst2_lora.yaml"
SEQ = 64
# The adapter's effect on the logits, ttml's against the peft merge's: bf16 numerics measure a few percent, an adapter
# on the wrong rows half of it or more (see tests/python/test_peft_adapters.py).
MAX_DELTA_ERROR = 0.06


def _ttml_logits(model, ids: np.ndarray) -> np.ndarray:
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    logits = model(tokens, None).to_numpy(ttnn.DataType.FLOAT32)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return logits.reshape(SEQ, -1)


def _hf_logits(model_dir, ids, adapter_dir=None) -> np.ndarray:
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    if adapter_dir is not None:
        model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    with torch.no_grad():
        return model.eval()(torch.from_numpy(ids)).logits[0].numpy()


def test_the_recipe_trains_and_its_adapter_merges_with_peft(tmp_path):
    import yaml

    from ttml.jobs.__main__ import main
    from ttml.jobs.model import resolve_hf_dir
    from ttml.models import from_hf
    from ttml.modules import LoraConfig
    from ttml.formats.peft import load_peft

    assert main([str(RECIPE), "--output-dir", str(tmp_path)]) == 0
    recipe = yaml.safe_load(RECIPE.read_text())
    training = recipe["training_config"]
    every, steps = training["model_save_interval"], training["max_steps"]
    states = [json.loads((tmp_path / f"ckpt-step-{s}" / "trainer_state.json").read_text()) for s in (every, steps)]
    assert states[1]["val_loss"] < states[0]["val_loss"], "the validation loss falls"
    adapter = tmp_path / f"ckpt-step-{steps}"
    assert json.loads((adapter / "dataset_metadata.json").read_text()) == {"dataset_loader": "SST2"}

    model_dir = resolve_hf_dir(training["model_source"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    text = " ".join(f"Review: a {w} film\nOutput:" for w in ("fine", "dull", "moving", "tedious") * 8)
    ids = np.array([tokenizer(text)["input_ids"][:SEQ]])
    lora = training["sft_config"]["lora"]
    ttml.open_device_mesh((1, 1))
    try:
        built = from_hf(
            model_dir,
            max_sequence_length=SEQ,
            lora=LoraConfig(
                rank=lora["r"],
                alpha=lora["alpha"],
                target_modules=list(lora["target_modules"]),
                lora_dropout=lora.get("dropout", 0.0),
            ),
        )
        built.model.eval()
        base = _ttml_logits(built.model, ids)  # lora_B starts at zero
        load_peft(built.model, built.hf_spec, adapter, base_model_name_or_path=training["model_source"])
        moved = _ttml_logits(built.model, ids) - base
    finally:
        ttml.close_device_mesh()
    hf_base = _hf_logits(model_dir, ids)
    expected = _hf_logits(model_dir, ids, adapter) - hf_base
    vocab = expected.shape[-1]
    error = np.linalg.norm(moved[:, :vocab] - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the adapter's effect is {error:.1%} off the peft merge's"
