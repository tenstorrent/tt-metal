# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel vocab padding, in every place that implements it.

The rule is one invariant with two implementations -- ``Llama.padded_vocab_size`` in
``ttml.models.llama`` and ``DeepSeek.padded_vocab_size`` in ``ttml.models.deepseek`` --
so both are covered here.

The padded vocab must be divisible by ``tp_size`` (ColumnParallelLinear and
VocabParallelEmbedding both shard dim 2 across TP) *and* each resulting shard must be
a multiple of 32 for the tile layout. That means a multiple of ``32 * tp_size``.

``lcm(32, tp_size)`` looks like it satisfies both but does not -- it only makes the
*global* size divisible by both. At TP=8 it is 32, so Qwen3's 151936 came back
unpadded with an 18992-row shard, which is not a whole number of tiles.

The tests run at TP=2 with a vocab chosen to reproduce that exact arithmetic
(96 % 32 == 0 but 96 / 2 = 48 is not tile-aligned), and cover it at two levels:
the padding formula, and a DeepSeek forward and backward whose logits stay
vocab-sharded.
"""

import numpy as np
import pytest
import ttml
import ttnn
from ttml.models.deepseek import DeepSeek, DeepSeekConfig
from ttml.models.llama import EmbeddingPlacement, Llama, LlamaConfig
from ttml.parallel import TPStrategy

pytestmark = pytest.mark.requires_device

TP_AXIS_SIZE = 2

# 96 % 32 == 0 (so the naive lcm formula pads nothing) but 96 / 2 = 48 is not a
# multiple of 32 -- the shape of Qwen3's 151936 at TP=8.
MISALIGNED_VOCAB = 96
HIDDEN = 64


# ---------------------------------------------------------------------------
# 1. The padding formula, in both implementations
# ---------------------------------------------------------------------------


def _assert_shards_tile_aligned(padded, vocab, tp):
    assert padded >= vocab, "padding must not truncate the vocabulary"
    assert padded % tp == 0, f"{padded} not divisible by tp_size {tp}"
    assert (padded // tp) % 32 == 0, f"shard {padded // tp} is not tile-aligned"
    assert padded - vocab < 32 * tp, "padded more than one alignment block"


@pytest.mark.parametrize("vocab", [64, 96, 151936])
def test_llama_padded_vocab_gives_tile_aligned_shards(tp_mesh, vocab):
    """``ttml.models.llama`` carries the same rule and had the same ``lcm`` bug.

    Latent rather than live there -- llama shards a global tensor, so the per-device
    logical shape stays ``V / tp`` and self-consistent -- but the padding still has to
    honour the tile constraint it claims to.
    """
    cfg = LlamaConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=TP_AXIS_SIZE,
        num_key_value_heads=TP_AXIS_SIZE,
        intermediate_size=128,
        vocab_size=vocab,
        max_position_embeddings=32,
        tp_strategy=TPStrategy.TENSOR,
        embedding_placement=EmbeddingPlacement.VocabParallel,
    )
    _assert_shards_tile_aligned(Llama(cfg).padded_vocab_size, vocab, tp_mesh.axis_size("tp"))


def _deepseek_tp_config(vocab):
    """One dense DeepSeek block with full-model TP on the mesh's "tp" axis."""
    return DeepSeekConfig(
        vocab_size=vocab,
        dim=HIDDEN,
        inter_dim=128,
        n_layers=1,
        n_dense_layers=1,
        n_heads=TP_AXIS_SIZE,
        q_lora_rank=0,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
        max_seq_len=32,
        use_tp=True,
    )


@pytest.mark.parametrize("vocab", [64, 96, 100, 129280])
def test_deepseek_padded_vocab_gives_tile_aligned_shards(tp_mesh, vocab):
    """``ttml.models.deepseek`` padded with ``lcm(32, tp_size)`` too, and there it is live: its TP LM head keeps the
    logits vocab-sharded, so each rank's share must be whole tiles (see the end-to-end test below).
    129280 is DeepSeek-V3's vocab."""
    _assert_shards_tile_aligned(DeepSeek(_deepseek_tp_config(vocab)).padded_vocab_size, vocab, tp_mesh.axis_size("tp"))


# ---------------------------------------------------------------------------
# 2. DeepSeek end to end
# ---------------------------------------------------------------------------


def test_deepseek_tp_trains_with_a_vocab_lcm_padding_misaligns(tp_mesh):
    """Forward and backward of a TP DeepSeek with the 96-token vocab.

    The LM head keeps its logits vocab-sharded, which needs every rank's share to be whole tiles. Under
    ``lcm(32, tp_size)`` the vocab stayed at 96, 48 columns a rank.
    """
    model = DeepSeek(_deepseek_tp_config(MISALIGNED_VOCAB))
    seq = 32
    rng = np.random.default_rng(0)
    ids = rng.integers(0, MISALIGNED_VOCAB, (1, 1, 1, seq)).astype(np.uint32)
    targets = rng.integers(0, MISALIGNED_VOCAB, (1, seq)).astype(np.uint32)
    logits = model(ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32))
    shard_width = ttnn.get_device_tensors(logits.get_value())[0].shape[-1]
    assert shard_width == model.padded_vocab_size // tp_mesh.axis_size("tp"), "the logits are not vocab-sharded"
    loss = ttml.ops.distributed.vocab_parallel_cross_entropy_loss(
        logits,
        ttml.autograd.Tensor.from_numpy(targets, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        cluster_axis=tp_mesh.axis_index("tp"),
        reduce=ttml.ops.ReduceType.MEAN,
    )
    loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    head = next(param for name, param in model.parameters().items() if name.split("/")[-2:] == ["head", "weight"])
    assert head.is_grad_initialized(), "the LM head got no gradient"
