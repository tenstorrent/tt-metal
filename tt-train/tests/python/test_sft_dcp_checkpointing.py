# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.trainers.DcpCheckpointing``: SFTTrainer runs saved and resumed with ``ttml.distributed_checkpointing``.

A run interrupted after a save and resumed into a freshly built model must end where the uninterrupted run ends, bit
for bit: the parameters, the optimizer state, the data order and the generators all come back.
"""

from __future__ import annotations

import os
from functools import partial

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import LoraConfig, LoraModel
from ttml.trainers import DcpCheckpointing, SFTConfig, SFTTrainer, TrainerCallback

pytestmark = pytest.mark.requires_device

VOCAB = 64
SEQ = 32
BATCH = 2
STEPS = 4


def _dataset(n: int = 24) -> list[dict]:
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, VOCAB, (n, SEQ + 1))
    return [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]


def _model(seed: int, lora: bool = False):
    ttml.manual_seed(seed)
    np.random.seed(seed)  # LoRA's A is drawn from numpy's global generator
    model = Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            intermediate_size=64,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
        )
    )
    if lora:
        model = LoraModel(model, LoraConfig(rank=4, alpha=8, target_modules=["qkv_linear", "w2"]))
    return model


def _trainer(
    model, checkpoint_dir, io: DcpCheckpointing | None, save_interval: int = 0, callbacks=None, max_steps: int = STEPS
):
    loader = InMemoryDataloader(
        _dataset(), partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=BATCH, shuffle=True, seed=1
    )
    return SFTTrainer(
        model,
        loader,
        None,
        SFTConfig(
            max_steps=max_steps,
            eval_interval=0,
            save_interval=save_interval,
            checkpoint_dir=str(checkpoint_dir),
            disable_progress_bar=True,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=lambda logits, batch: ttml.parallel.cross_entropy_loss(
            logits, batch.labels, ttml.ops.ReduceType.MEAN
        ),
        checkpoint_saver=io.saver if io else None,
        checkpoint_loader=io.loader if io else None,
        callbacks=callbacks,
    )


def _state(model) -> dict[str, bytes]:
    return {name: array.tobytes() for name, array in dcp.canonical_parameters(model)}


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_a_resumed_run_ends_where_the_uninterrupted_one_does(tmp_path, lora):
    straight = _model(seed=0, lora=lora)
    _trainer(straight, tmp_path / "unused", None).train()

    io = DcpCheckpointing(header={"run": "test"}, trainable_only=lora)
    first = _model(seed=0, lora=lora)
    _trainer(first, tmp_path / "ckpt", io, save_interval=2, max_steps=2).train()

    # A fresh process would rebuild the model (and, for LoRA, reload its base) before resuming.
    resumed = _model(seed=1 if not lora else 0, lora=lora)
    trainer = _trainer(resumed, tmp_path / "ckpt", io)
    latest = io.latest(str(tmp_path / "ckpt"))
    assert latest is not None and latest.endswith("step_0000002")
    assert trainer.load_checkpoint(latest) == 2
    trainer.train()
    assert _state(resumed) == _state(straight)


def test_lora_checkpoints_hold_only_what_trains(tmp_path):
    io = DcpCheckpointing(trainable_only=True)
    model = _model(seed=0, lora=True)
    trainer = _trainer(model, tmp_path, io, save_interval=2)
    trainer.train()
    keys = set(dcp.read_index(str(tmp_path / "step_0000002")).entries)
    params = {k for k in keys if k.startswith("model/")}
    assert params and all(k.endswith(("/lora_A", "/lora_B")) for k in params), sorted(params)
    assert any(k.startswith("optimizer/") for k in keys)


def test_the_header_names_the_step_and_the_tt_metal_build(tmp_path):
    io = DcpCheckpointing(header={"model_config": {"hidden_size": 64}})
    trainer = _trainer(_model(seed=0), tmp_path, io, save_interval=2)
    trainer.train()
    header = dcp.read_header(str(tmp_path / "step_0000004"))
    assert header["step"] == 4 and header["model_config"] == {"hidden_size": 64}
    assert header["tt_metal_version"] not in ("", "unknown")


def test_keep_last_rotates_and_a_save_cut_short_is_skipped(tmp_path):
    saves = []

    class Saves(TrainerCallback):
        def on_save(self, trainer, step, path):
            saves.append(path)

    io = DcpCheckpointing(keep_last=2)
    _trainer(_model(seed=0), tmp_path, io, save_interval=1, callbacks=[Saves()]).train()
    assert sorted(os.listdir(tmp_path)) == ["step_0000003", "step_0000004"]
    assert saves == [str(tmp_path / dcp.step_dir_name(step)) for step in range(1, STEPS + 1)], "on_save gets the dir"
    (tmp_path / "step_0000009").mkdir()  # a save that died before writing its index
    assert io.latest(str(tmp_path)).endswith("step_0000004")


def test_the_pickle_default_is_deprecated(tmp_path):
    trainer = _trainer(_model(seed=0), tmp_path, None, save_interval=STEPS)
    with pytest.warns(DeprecationWarning, match="DcpCheckpointing"):
        trainer.train()
