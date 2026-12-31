# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Weight and KV cache formats the Llama 3.2 1B recipes get on Quasar (no device needed)."""

from dataclasses import replace

import pytest

import ttnn
from models.experimental.llama32_1b_quasar.models.llama32_1b.model import (
    LLAMA32_1B_ACCURACY,
    LLAMA32_1B_PERFORMANCE,
    _quasar_precision,
)


@pytest.mark.parametrize(
    "recipe, w2_dtype",
    [(LLAMA32_1B_PERFORMANCE, ttnn.mxint8), (LLAMA32_1B_ACCURACY, ttnn.bfloat16)],
    ids=["performance", "accuracy"],
)
def test_quasar_precision(recipe, w2_dtype):
    """Every block-float weight becomes MXINT8, except w2 of `accuracy`; the KV cache is bf16; fidelities stay."""
    assert _quasar_precision(recipe) == replace(
        recipe,
        wqkv_dtype=ttnn.mxint8,
        wo_dtype=ttnn.mxint8,
        kv_cache_dtype=ttnn.bfloat16,
        mlp_w1_w3_dtype=ttnn.mxint8,
        mlp_w2_dtype=w2_dtype,
        lm_head_dtype=ttnn.mxint8,
    )


def test_quasar_precision_keeps_supported_dtypes():
    """Formats Quasar has are not replaced, and bf16 w1 / w3 keep w2 in bf16 too."""
    recipe = replace(LLAMA32_1B_ACCURACY, wo_dtype=ttnn.bfloat16, mlp_w1_w3_dtype=ttnn.bfloat16)
    precision = _quasar_precision(recipe)
    assert (precision.wo_dtype, precision.mlp_w1_w3_dtype, precision.mlp_w2_dtype) == (ttnn.bfloat16,) * 3
    assert precision.wqkv_dtype == ttnn.mxint8
