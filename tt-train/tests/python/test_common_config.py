# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from ttml.common.config import DeviceConfig, TrainingConfig, TransformerConfig


@pytest.fixture(autouse=True)
def runtime_root(monkeypatch):
    monkeypatch.setenv("TT_METAL_RUNTIME_ROOT", str(Path(__file__).resolve().parents[3]))


_CONFIG_YAML = """
device_config:
  mesh_shape: [1, 4]
  enable_ddp: true
training_config:
  seed: 123
  batch_size: 7
  validation_batch_size: 3
  max_steps: 12
  num_epochs: 3
  eval_every: 4
  model_save_interval: 5
  gradient_accumulation_steps: 2
  tokenizer_type: char
  checkpoint_dir: test_checkpoints
transformer_config:
  model_type: llama
  num_heads: 8
  embedding_dim: 128
  num_blocks: 2
  vocab_size: 100
  dropout_prob: 0.1
  max_sequence_length: 64
  intermediate_dim: 256
  theta: 500000.0
  num_groups: 2
  head_dim: 16
"""


def _write_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(_CONFIG_YAML, encoding="utf-8")
    return str(path)


def test_device_config_reads_the_device_section_from_a_yaml_path(tmp_path):
    cfg = DeviceConfig(_write_config(tmp_path))
    assert cfg.mesh_shape == [1, 4]
    assert cfg.enable_ddp is True
    assert cfg.total_devices() == 4


def test_training_config_reads_the_training_section_from_a_yaml_path(tmp_path):
    cfg = TrainingConfig(_write_config(tmp_path))
    assert cfg.seed == 123
    assert cfg.batch_size == 7
    assert cfg.steps == 12
    assert cfg.epochs == 3
    assert cfg.eval_every == 4
    assert cfg.save_every == 5
    assert cfg.gradient_accumulation_steps == 2
    assert cfg.use_bpe is False
    assert cfg.checkpoint_dir == "test_checkpoints"


def test_transformer_config_reads_the_transformer_section_from_a_yaml_path(tmp_path):
    cfg = TransformerConfig(_write_config(tmp_path))
    assert cfg.model_type == "llama"
    assert cfg.num_heads == 8
    assert cfg.embedding_dim == 128
    assert cfg.num_blocks == 2
    assert cfg.vocab_size == 100
    assert cfg.max_sequence_length == 64
    assert cfg.intermediate_dim == 256
    assert cfg.num_groups == 2
    assert cfg.head_dim == 16
