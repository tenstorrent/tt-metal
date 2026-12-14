# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A Llama on a ``[1, 4]`` tensor-parallel mesh exports the files it was loaded from.

Four shards, where ``test_llama_safetensors_loader`` has two: every shard holds a piece of each fused segment (GQA's
unequal q, k and v, and gate and up), and the vocab is padded for four shards. The model and the dcp checkpoint it
saves both export, the second on the host with no device. Its own module, since the loader tests hold a ``[1, 2]``
mesh open for theirs.
"""

import ml_dtypes
import pytest
from llama_safetensors_helpers import (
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

# Head dim 32: each of the four shards holds 64 q rows and 32 k and 32 v rows of a fused [q; k; v] weight.
HIDDEN, HEADS, KV_HEADS = 256, 8, 4


@pytest.fixture(scope="module")
def tp4_mesh(fresh_device_mesh):
    """A ``[1, 4]`` mesh with axes ``("dp", "tp")``; skips on a host with fewer than four devices."""
    with fresh_device_mesh((1, 4), ("dp", "tp"), what="tp=4", require_mgd=True) as mesh:
        ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
            ttml.autograd.DistributedConfig(enable_ddp=False, enable_tp=True)
        )
        yield mesh


@pytest.mark.parametrize("tying", [WeightTyingType.Disabled, WeightTyingType.Enabled], ids=["untied", "tied"])
def test_a_tp4_model_and_its_checkpoint_export_the_files_it_was_loaded_from(tp4_mesh, tmp_path, tying):
    vocab = 72  # padded to 128 rows at TP=4 (32 per shard) vs 96 at TP=1, spreading padding across shards
    tied = tying == WeightTyingType.Enabled
    source = tmp_path / "source"
    source.mkdir()
    hf_expected = write_hf_checkpoint(
        source,
        hf_tensors(vocab=vocab, dtype=ml_dtypes.bfloat16, tied=tied, hidden=HIDDEN, heads=HEADS, kv_heads=KV_HEADS),
    )
    config = e2e_config(
        TPStrategy.TENSOR,
        EmbeddingPlacement.VocabParallel,
        tying,
        vocab_size=vocab,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
    )
    model = Llama(config)
    load_from_safetensors(model, source)
    assert_same_tensors(read_safetensors_dir(hf.export(model, tmp_path / "export")), hf_expected)

    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline")
    assert_same_tensors(read_safetensors_dir(offline), hf_expected)
