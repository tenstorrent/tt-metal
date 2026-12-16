# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 under FSDP on a [1, 2] mesh: sharded load, one packed SFTTrainer step, HF export of the sharded weights."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("safetensors.torch")

import qwen3_5_tiny as tiny  # noqa: E402
import ttml  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from ttml.datasets import InMemoryDataloader  # noqa: E402
from ttml.models.qwen3_5 import export_hf_model, from_pretrained  # noqa: E402
from ttml.models.qwen3_5.packing import pack, packed_collate  # noqa: E402
from ttml.models.qwen3_5.safetensors_loader import hf_text_tensors  # noqa: E402
from ttml.trainers import SFTConfig, SFTTrainer  # noqa: E402

pytestmark = pytest.mark.requires_device

SEQ = 256


def _load(out_dir):
    tensors = {}
    for f in sorted(out_dir.glob("*.safetensors")):
        tensors.update(load_file(str(f)))
    return tensors


@pytest.mark.parametrize("tie", [False, True], ids=["untied", "tied"])
def test_fsdp_load_train_step_and_export(fsdp_mesh, tmp_path, tie):
    src = tmp_path / "src"
    src.mkdir()
    path, _, _ = tiny.make_tiny_checkpoint(src, tie=tie)
    precision = {"master_dtype": "float32", "reduce_dtype": "float32"}
    model, cfg = from_pretrained(str(path), SEQ, fsdp=True, precision=precision)
    assert ttml.fsdp.replicated_parameters(model)  # the per-head DeltaNet gates stay replicated

    # Before training: the sharded load gathers back to the checkpoint exactly.
    export_hf_model(model, cfg, tmp_path / "loaded", hf_source_dir=path)
    source = load_file(str(path / "model.safetensors"))
    loaded = _load(tmp_path / "loaded")
    for name, t in source.items():
        torch.testing.assert_close(loaded[name].float(), t.float(), rtol=2**-7, atol=1e-6, msg=name)
    before = dict(hf_text_tensors(model, cfg))  # gathered fp32 masters

    rng = np.random.default_rng(0)
    examples = [
        (rng.integers(2, cfg.vocab_size, n_p).tolist(), rng.integers(2, cfg.vocab_size, n_a).tolist())
        for n_p, n_a in ((60, 40), (50, 30), (70, 20), (40, 40))
    ]
    packs = pack(examples, SEQ, seed=0)
    assert len(packs) == 2  # one sequence per device
    collate = lambda b: packed_collate(b, eos_id=1, seq=SEQ, mapper=fsdp_mesh.axis_mapper("fsdp", tdim=0))
    losses = []

    class Record(ttml.trainers.TrainerCallback):
        def on_after_forward(self, trainer, batch, loss):
            losses.append(loss)

    trainer = SFTTrainer(
        model=model,
        train_dataloader=InMemoryDataloader(packs, collate, 2, shuffle=False, drop_last=True),
        eval_dataloader=None,
        config=SFTConfig(max_steps=1, eval_interval=0, save_interval=0, max_seq_len=SEQ, seed=0),
        optimizer={"type": "AdamW", "lr": 1e-3, "beta1": 0.9, "beta2": 0.95, "epsilon": 1e-8, "weight_decay": 0.0},
        precision=precision,
        callbacks=[Record()],
    )
    trainer.train()
    assert len(losses) == 1 and np.isfinite(losses[0])
    # every text-model weight took a step (sharded or replicated, untied head or tied embedding)
    unchanged = [n for n, w in hf_text_tensors(model, cfg) if np.array_equal(w, before[n])]
    assert not unchanged, unchanged

    export_hf_model(model, cfg, tmp_path / "trained", hf_source_dir=path)
    trained = _load(tmp_path / "trained")
    assert set(trained) == set(source)
    for name, t in source.items():
        assert trained[name].dtype == t.dtype and trained[name].shape == t.shape, name
        assert torch.isfinite(trained[name].float()).all(), name
