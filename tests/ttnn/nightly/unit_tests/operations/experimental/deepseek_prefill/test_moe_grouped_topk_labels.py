# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped_topk with an expert label table emits ``labels[labels_row, e]`` for every selected expert e.

The reference is the same gate without labels on the same inputs: its indices mapped through the table must equal
the labelled call's indices on every real row, pad rows keep the sentinel (= the expert count), and the weights are
unchanged. Each label row is a random permutation, so a row read from the wrong page or an index remapped twice
fails. An identity table must give exactly the no-labels output. The row is a runtime argument: walking every row
of the table compiles one program, and a row past the table is rejected on a program cache hit too.
"""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.validation_helpers import build_padding_config

LABEL_ROWS = 3


def _inputs(device, shape, seed):
    """Random fp32 gate scores and bias of ``shape``."""
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn(shape, generator=generator)
    bias = torch.randn(shape, generator=generator) * 0.1
    return tuple(ttnn.from_torch(x, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for x in (scores, bias))


def _labels(device, table):
    """``table`` as the uint32 row-major DRAM label tensor."""
    return ttnn.from_torch(
        table, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _gate(inputs, k, groups, padding_config, **kwargs):
    """Ergo's gate call on ``inputs``; returns host weights and indices."""
    weights, indices = ttnn.experimental.deepseek_prefill.moe_grouped_topk(
        *inputs,
        n_groups=groups,
        summed_experts_per_group=2 if groups == 8 else 1,
        topk_groups=4 if groups == 8 else 1,
        n_activated_experts=k,
        route_scale=2.5,
        stable_sort=True,
        epsilon=1e-20,
        score_func="sigmoid",
        padding_config=padding_config,
        weights_layout=ttnn.ROW_MAJOR_LAYOUT,
        **kwargs,
    )
    return ttnn.to_torch(weights), ttnn.to_torch(indices).long()


@pytest.mark.parametrize(
    "shape,k,groups,real",
    [((1, 1, 640, 256), 8, 1, 601), ((1, 1, 33, 256), 8, 8, 17), ((1, 1, 64, 256), 8, 1, None)],
    ids=["ergo", "grouped_face_cross", "unpadded"],
)
def test_labels_remap_indices(device, shape, k, groups, real):
    device.enable_program_cache()
    experts = shape[-1]
    inputs = _inputs(device, shape, 1049)
    padding = build_padding_config(device, real) if real is not None else None
    ref_weights, ref_indices = _gate(inputs, k, groups, padding)
    generator = torch.Generator().manual_seed(7)
    table = torch.stack([torch.randperm(experts, generator=generator) for _ in range(LABEL_ROWS)])
    labels = _labels(device, table)
    programs = None
    for row in range(LABEL_ROWS):
        weights, indices = _gate(inputs, k, groups, padding, expert_labels=labels, labels_row=row)
        if programs is None:
            programs = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == programs, f"row {row} compiled a new program"
        sentinel = ref_indices == experts
        expected = torch.where(sentinel, ref_indices, table[row][ref_indices.clamp(max=experts - 1)])
        assert torch.equal(indices, expected), f"row {row}: indices are not labels[row][reference]"
        assert torch.equal(weights, ref_weights), f"row {row}: weights changed"
    if real is not None:
        assert bool((ref_indices[..., real:, :k] == experts).all()), "pad rows must carry the sentinel"

    identity = _labels(device, torch.arange(experts).repeat(LABEL_ROWS, 1))
    weights, indices = _gate(inputs, k, groups, padding, expert_labels=identity, labels_row=LABEL_ROWS - 1)
    assert torch.equal(indices, ref_indices) and torch.equal(weights, ref_weights), "identity labels changed output"


def test_labels_reject_bad_table(device, expect_error):
    device.enable_program_cache()
    inputs = _inputs(device, (1, 1, 32, 256), 1)
    labels = _labels(device, torch.arange(256)[None])
    _gate(inputs, 8, 1, None, expert_labels=labels, labels_row=0)
    with expect_error(RuntimeError, "labels_row"):
        _gate(inputs, 8, 1, None, expert_labels=labels, labels_row=1)
    with expect_error(RuntimeError, "UINT32"):
        _gate(
            inputs,
            8,
            1,
            None,
            expert_labels=ttnn.from_torch(
                torch.zeros(1, 256), device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
        )
