# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTTrainer.evaluate``: the loop's validation pass, callable before and after ``train``."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

import ttml
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

pytestmark = pytest.mark.requires_device

VOCAB = 64
SEQ = 32


def _loader(seed: int, n: int = 8) -> InMemoryDataloader:
    tokens = np.random.default_rng(seed).integers(0, VOCAB, (n, SEQ + 1))
    data = [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]
    return InMemoryDataloader(data, partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=2, shuffle=False)


class _Evals(TrainerCallback):
    def __init__(self) -> None:
        self.seen: list[tuple[int, float]] = []

    def on_eval_end(self, trainer, step, eval_loss):
        self.seen.append((step, eval_loss))


def _trainer(eval_loader, eval_interval: int, callbacks) -> SFTTrainer:
    ttml.manual_seed(0)
    model = Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=64,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
        )
    )
    return SFTTrainer(
        model,
        _loader(seed=0),
        eval_loader,
        SFTConfig(max_steps=2, eval_interval=eval_interval, save_interval=0, disable_progress_bar=True),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=lambda logits, batch: ttml.parallel.cross_entropy_loss(
            logits, batch.labels, ttml.ops.ReduceType.MEAN
        ),
        callbacks=callbacks,
    )


def test_evaluate_runs_before_and_after_training_as_the_loop_does():
    loop_evals = _Evals()
    _trainer(_loader(seed=1), eval_interval=2, callbacks=[loop_evals]).train()

    evals = _Evals()
    trainer = _trainer(_loader(seed=1), eval_interval=0, callbacks=[evals])
    assert trainer.last_eval_loss is None
    before = trainer.evaluate()
    trainer.train()
    after = trainer.evaluate()

    assert [step for step, _ in evals.seen] == [0, 2]
    assert evals.seen == [(0, before), (2, after)] and trainer.last_eval_loss == after
    assert loop_evals.seen == [(2, after)], "the loop's evaluation at step 2 is the same pass"


def test_evaluate_needs_an_eval_dataloader(expect_error):
    with expect_error(ValueError, "needs an eval_dataloader"):
        _trainer(None, eval_interval=0, callbacks=[]).evaluate()
