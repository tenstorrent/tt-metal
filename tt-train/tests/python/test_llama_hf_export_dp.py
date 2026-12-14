# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A Llama on a ``[2, 2]`` DP x TP mesh exports the files it was loaded from, live and from its dcp checkpoint.

Its own module, since ``dp_tp_mesh`` is a module-scoped ``[2, 2]`` mesh fixture.
"""

from __future__ import annotations

import ml_dtypes
import pytest
from llama_safetensors_helpers import (
    VOCAB,
    assert_same_tensors,
    e2e_config,
    hf_tensors,
    read_safetensors_dir,
    write_hf_checkpoint,
)

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing.formats import hf
from ttml.models import EmbeddingPlacement, WeightTyingType
from ttml.models.llama import Llama, load_from_safetensors
from ttml.parallel import TPStrategy

pytestmark = pytest.mark.requires_device


@pytest.fixture(scope="module")
def dp_tp_parallel_mesh(dp_tp_mesh):
    """Initialize DDP + TP parallelism once for the module-scoped ``[2, 2]`` ``dp_tp_mesh``."""
    ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
        ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=True)
    )
    yield dp_tp_mesh


@pytest.mark.parametrize("tying", [WeightTyingType.Disabled, WeightTyingType.Enabled], ids=["untied", "tied"])
def test_dp_tp_model_and_checkpoint_export_bit_for_bit(dp_tp_parallel_mesh, tmp_path, tying):
    vocab = VOCAB - 8
    tied = tying == WeightTyingType.Enabled
    source = tmp_path / "source"
    source.mkdir()
    expected = write_hf_checkpoint(source, hf_tensors(vocab=vocab, dtype=ml_dtypes.bfloat16, tied=tied))
    config = e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel, tying, vocab_size=vocab)
    model = Llama(config)
    load_from_safetensors(model, source)

    assert_same_tensors(read_safetensors_dir(hf.export(model, tmp_path / "export")), expected)

    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline")
    assert_same_tensors(read_safetensors_dir(offline), expected)
