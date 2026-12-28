# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Test for ttnn.experimental.deepseek_prefill.routed_expert_combine at Amazon Ergo's expert sizes.

The op runs the routed experts, their output RMSNorm and combine as one program. Its output must match the three
separate ops on the same dispatched tokens. One dispatch group of four chips holds 32 experts, so every top-k slot
of every token is written. Some experts get no tokens. The op runs twice with different tokens, counts and buffers:
the second run must reuse the first one's program.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.reference.tt.moe.dispatch import TorchDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    ExpertMapping,
    compute_constants,
    extract_mesh_config,
    get_ep_mesh_composer,
    get_ep_mesh_mapper,
    get_expert_token_counts_mesh_mapper,
    get_gate_outputs,
    initialize_test_inputs,
)

EMB = 8192
HIDDEN = 4096
NUM_EXPERTS = 32
# One chip's first expert and every chip's last.
IDLE_EXPERTS = (0, 7, 15, 23, 31)
TOP_K = 8
# Every pick of every token may land on one chip.
CAPACITY_FACTOR = TOP_K
NUM_LINKS = 2
UP_SCALE = 0.02
DOWN_SCALE = 0.01
EPSILON = 1e-6
PCC = 0.9999
# PCC ignores scale; the separate ops round through bfloat8_b.
MAX_RELATIVE_ERROR = 0.02


def _replicated(mesh_device, tensor, dtype):
    return ttnn.from_torch(
        tensor,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _dispatched(mesh_device, seq_len_per_chip, mesh_config, constants):
    """Device tensors of a torch dispatch: buffer, metadata, region offsets and token counts."""
    experts_per_chip, metadata_len, max_buffer, max_tokens = constants
    group_size, num_groups = mesh_config.dispatch_group_size, mesh_config.num_dispatch_groups
    busy = torch.tensor([expert for expert in range(NUM_EXPERTS) if expert not in IDLE_EXPERTS])
    x, weights, indices = initialize_test_inputs(
        group_size, seq_len_per_chip, EMB, len(busy), TOP_K, max_tokens, num_dispatch_groups=num_groups
    )
    indices = busy[indices.long()].to(indices.dtype)
    table = ExpertMapping.create_dispatch_table(
        num_routed_experts=NUM_EXPERTS, dispatch_group_size=group_size, num_dispatch_groups=num_groups
    )
    expert_offsets, counts, region_offsets, _ = get_gate_outputs(
        indices, group_size, NUM_EXPERTS, experts_per_chip, seq_len_per_chip, TOP_K, expert_dispatch_table=table
    )
    dispatch = TorchDispatchModule(
        dispatch_group_size=group_size,
        experts_per_chip=experts_per_chip,
        num_routed_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        metadata_len=metadata_len,
        max_dispatched_tokens_per_expert=max_tokens,
        max_dispatch_buffer_token_size=max_buffer,
        seq_len_per_chip=seq_len_per_chip,
        emb_dim=EMB,
        num_dispatch_groups=num_groups,
        expert_dispatch_table=table,
    )
    buffer, metadata = dispatch(x, weights, indices, expert_offsets)
    logger.info(f"tokens per expert: {counts.flatten().tolist()}")

    def to_device(tensor, mapper, dtype):
        return ttnn.from_torch(
            tensor, mesh_mapper=mapper, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, dtype=dtype
        )

    per_chip = get_ep_mesh_mapper(mesh_device)
    per_group = get_expert_token_counts_mesh_mapper(mesh_device)
    return (
        to_device(buffer, per_chip, ttnn.bfloat16),
        to_device(metadata, per_chip, ttnn.int32),
        ttnn.squeeze(to_device(region_offsets, per_group, ttnn.uint32), 0),
        ttnn.squeeze(to_device(counts, per_group, ttnn.uint32), 0),
    )


@pytest.mark.parametrize("seq_len_per_chip", [32, 160])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 1), {"fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="4x1-fabric_1d")],
    indirect=True,
)
def test_routed_expert_combine(mesh_device, device_params, seq_len_per_chip):
    torch.manual_seed(0)
    mesh_config = extract_mesh_config(mesh_device)
    constants = compute_constants(
        seq_len_per_chip,
        NUM_EXPERTS,
        TOP_K,
        mesh_device.get_num_devices(),
        mesh_config.dispatch_group_size,
        CAPACITY_FACTOR,
    )
    experts_per_chip, _, _, max_tokens = constants
    ups, downs, norm_scales = [], [], []
    for _ in range(experts_per_chip):
        ups.append(_replicated(mesh_device, torch.randn(EMB, HIDDEN) * UP_SCALE, ttnn.bfloat4_b))
        downs.append(_replicated(mesh_device, torch.randn(HIDDEN, EMB) * DOWN_SCALE, ttnn.bfloat4_b))
        norm_scales.append(_replicated(mesh_device, torch.randn(1, 1, 1, EMB), ttnn.bfloat16))
    global_expert_idx = ttnn.from_torch(
        ExpertMapping.create_global_expert_idx_table(
            experts_per_chip=experts_per_chip,
            dispatch_group_size=mesh_config.dispatch_group_size,
            num_dispatch_groups=mesh_config.num_dispatch_groups,
        ),
        mesh_mapper=get_ep_mesh_mapper(mesh_device),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        dtype=ttnn.uint32,
    )
    global_expert_idx = ttnn.squeeze(global_expert_idx, 0)
    expert_compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    combine_args = dict(
        dispatch_group_size=mesh_config.dispatch_group_size,
        num_experts_per_tok=TOP_K,
        seq_len_per_chip=seq_len_per_chip,
        cluster_axis=0,
        num_links=NUM_LINKS,
        topology=ttnn.Topology.Linear,
    )
    ops = ttnn.experimental.deepseek_prefill

    def separate_ops(buffer, metadata, offsets, counts):
        out = ops.unified_routed_expert_moe(
            ttnn.squeeze(ttnn.squeeze(buffer, 0), 0),
            offsets,
            counts,
            global_expert_idx,
            [],
            ups,
            downs,
            max_dispatched_tokens_per_expert=max_tokens,
            compute_kernel_config=expert_compute,
            activation=ttnn.RoutedExpertActivation.ReluSquared,
        )
        out = ops.routed_expert_rms_norm(out, offsets, counts, global_expert_idx, norm_scales, epsilon=EPSILON)
        return ops.combine(
            ttnn.unsqueeze(ttnn.unsqueeze(out, 0), 0),
            metadata,
            counts,
            offsets,
            experts_per_chip=experts_per_chip,
            init_zeros=False,
            **combine_args,
        )

    composer = get_ep_mesh_composer(mesh_device)
    kept = []
    for run in range(2):
        inputs = _dispatched(mesh_device, seq_len_per_chip, mesh_config, constants)
        expected = ttnn.to_torch(separate_ops(*inputs), mesh_composer=composer).float()
        entries_before = mesh_device.num_program_cache_entries()
        out = ops.routed_expert_combine(
            *inputs,
            global_expert_idx,
            ups,
            downs,
            norm_scales,
            epsilon=EPSILON,
            max_dispatched_tokens_per_expert=max_tokens,
            compute_kernel_config=expert_compute,
            **combine_args,
        )
        entries = mesh_device.num_program_cache_entries() - entries_before
        assert run == 0 or entries == 0, "the second run did not reuse the program"
        # Kept alive so the next run gets other addresses.
        kept.append((inputs, out))
        actual = ttnn.to_torch(out, mesh_composer=composer).float()
        assert torch.isfinite(actual).all()
        for chip in range(mesh_config.dispatch_group_size):
            passing, pcc = comp_pcc(expected[:, chip], actual[:, chip], PCC)
            logger.info(f"run {run}, chip {chip}: PCC {pcc}")
            assert passing, f"run {run}, chip {chip}: PCC {pcc} < {PCC}"
            reference = expected[:, chip]
            error = torch.linalg.vector_norm(actual[:, chip] - reference) / torch.linalg.vector_norm(reference)
            logger.info(f"run {run}, chip {chip}: relative error {error}")
            assert error < MAX_RELATIVE_ERROR, f"run {run}, chip {chip}: relative error {error}"
