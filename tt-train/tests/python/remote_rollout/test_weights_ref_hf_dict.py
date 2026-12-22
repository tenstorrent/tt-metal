# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""One-device check of ``weights_ref_hf_dict``."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml
from ttml.models import WeightTyingType
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules.linear import fused_segments_of
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict

pytestmark = pytest.mark.requires_device

HIDDEN = 64
NUM_HEADS = 2
NUM_KV_HEADS = 1
KV_DIM = NUM_KV_HEADS * HIDDEN // NUM_HEADS
INTERMEDIATE = 128
NUM_LAYERS = 2


def to_numpy(tensor: ttnn.Tensor) -> np.ndarray:
    return ttml.autograd.create_tensor(tensor).to_numpy(ttnn.DataType.FLOAT32)


def bf16_block(rng: np.random.Generator, rows: int) -> np.ndarray:
    """A (1, 1, rows, HIDDEN) block, rounded through bf16 so it survives the trip to the device unchanged."""
    return rng.standard_normal((1, 1, rows, HIDDEN), dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _llama() -> Llama:
    config = LlamaConfig(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        vocab_size=64,
        max_position_embeddings=64,
        weight_tying=WeightTyingType.Enabled,
    )
    return Llama(config)


def test_weights_ref_hf_dict_slices_fused_projections():
    model = _llama()
    params = model.parameters()
    rng = np.random.default_rng(0)
    # Every gamma starts at ones, which would let a swapped pair of norms pass.
    for name, param in params.items():
        if name.endswith("/gamma"):
            ttml.autograd.assign_numpy(param, bf16_block(rng, 1))

    expected: dict[str, np.ndarray] = {}
    for i in range(NUM_LAYERS):
        p = f"Llama/blocks/{i}"
        hf = f"model.layers.{i}"
        block = model.blocks[i]
        if i == 1:
            # The export slices by what the layers declare: declared in another order, each segment's rows still go
            # to the projection it is named for.
            block.attention.qkv_linear.weight.checkpoint_layout = {
                "fused": (2, (("v", KV_DIM), ("q", HIDDEN), ("k", KV_DIM)))
            }
            block.mlp.w_gate_up.weight.checkpoint_layout = {
                "fused": (2, (("up", INTERMEDIATE), ("gate", INTERMEDIATE)))
            }
        projections = {
            "q": bf16_block(rng, HIDDEN),
            "k": bf16_block(rng, KV_DIM),
            "v": bf16_block(rng, KV_DIM),
            "gate": bf16_block(rng, INTERMEDIATE),
            "up": bf16_block(rng, INTERMEDIATE),
        }
        for layer, name, hf_module in (
            (block.attention.qkv_linear, f"{p}/attention/qkv_linear/weight", "self_attn"),
            (block.mlp.w_gate_up, f"{p}/mlp/w_gate_up/weight", "mlp"),
        ):
            segments = [segment for segment, _ in fused_segments_of(layer.weight)[1]]
            ttml.autograd.assign_numpy(params[name], np.concatenate([projections[s] for s in segments], axis=2))
            for segment in segments:
                expected[f"{hf}.{hf_module}.{segment}_proj.weight"] = projections[segment]
        # The rest are passed through as they are.
        for hf_name, name in [
            ("self_attn.o_proj", "attention/out_linear"),
            ("mlp.down_proj", "mlp/w2"),
            ("input_layernorm", "attention_norm"),
            ("post_attention_layernorm", "mlp_norm"),
        ]:
            param = "gamma" if hf_name.endswith("layernorm") else "weight"
            expected[f"{hf}.{hf_name}.weight"] = params[f"{p}/{name}/{param}"].to_numpy(ttnn.DataType.FLOAT32)

    fc = params["Llama/fc/weight"].to_numpy(ttnn.DataType.FLOAT32)
    expected["model.embed_tokens.weight"] = fc
    expected["lm_head.weight"] = fc
    expected["model.norm.weight"] = params["Llama/ln_fc/gamma"].to_numpy(ttnn.DataType.FLOAT32)

    exported = weights_ref_hf_dict(model)

    assert sorted(exported) == sorted(expected)
    for key, value in expected.items():
        np.testing.assert_array_equal(to_numpy(exported[key]), value, err_msg=key)


def test_weights_ref_hf_dict_refuses_a_declaration_that_does_not_cut_the_rows(expect_error):
    """The export slices the rows by the declared sizes, so segments that do not cover the weight's rows exactly, or
    that are declared on another dim, would drop rows or cut the wrong axis: refused."""
    model = _llama()
    qkv = model.blocks[0].attention.qkv_linear.weight
    rows = HIDDEN + 2 * KV_DIM
    for declared in ((2, (("q", HIDDEN), ("k", KV_DIM))), (3, (("q", HIDDEN), ("k", KV_DIM), ("v", KV_DIM)))):
        qkv.checkpoint_layout = {"fused": declared}
        with expect_error(RuntimeError, rf"self_attn: the fused declaration .* does not cut the weight's {rows} rows"):
            weights_ref_hf_dict(model)
