# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Test for TTNN MoE prefill dispatch operation in isolation.

This test verifies that the TTNN dispatch operation produces the same output as the
PyTorch reference implementation when dispatching tokens to experts.
"""

import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.gpt_oss_120b_config import GptOss120BConfig
from models.demos.deepseek_v3_d_p.reference.tt.moe.dispatch import TorchDispatchModule
from models.demos.deepseek_v3_d_p.tests.operator_shapes import FlashShape, Moe3072x1536, Moe7168x2048, ProShape
from models.demos.deepseek_v3_d_p.tests.pcc.mesh_configs import ALL_MESH_CONFIGS
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    ExpertMapping,
    compute_constants,
    extract_mesh_config,
    get_dispatch_input_mesh_mapper,
    get_ep_mesh_composer,
    get_gate_outputs,
    initialize_predictable_test_inputs,
    initialize_test_inputs,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.validation_helpers import (
    assert_output_shape,
    validate_dispatch_buffer,
    validate_dispatch_metadata,
)
from models.demos.deepseek_v3_d_p.tt.moe.visualization_helpers import log_expert_dispatch_table, log_validation_results
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

# =====
# mesh 4x2
#
# ---------
# | X0  | X0 |
# | W0  | W0 |
# | I0  | I0 |
# ------------
# | X1  | X1 |
# | W1  | W1 |
# | I1  | I1 |
# ------------
# | X2  | X2 |
# | W2  | W2 |
# | I2  | I2 |
# ------------
# | X3  | X3 |
# | W3  | W3 |
# | I3  | I3 |
# ------------
#                   MeshDevice(rows=4, cols=2)
# ┌──────────────────────────────┬──────────────────────────────┐
# │          Dev. ID: 4          │          Dev. ID: 6          │
# │            (0, 0)            │            (0, 1)            │
# │       LinMeshCoord=0         │       LinMeshCoord=1         │
# │       LogicalCoord=0         |       LogicalCoord=0         │
# │                              │                              │
# ├──────────────────────────────┼──────────────────────────────┤
# │          Dev. ID: 2          │          Dev. ID: 3          │
# │            (1, 0)            │            (1, 1)            │
# │       LinMeshCoord=2         │       LinMeshCoord=3         │
# │       LogicalCoord=1         |       LogicalCoord=1         │
# │                              │                              │
# ├──────────────────────────────┼──────────────────────────────┤
# │          Dev. ID: 1          │          Dev. ID: 0          │
# │            (2, 0)            │            (2, 1)            │
# │       LinMeshCoord=4         │       LinMeshCoord=5         │
# │       LogicalCoord=2         |       LogicalCoord=2         │
# │                              │                              │
# ├──────────────────────────────┼──────────────────────────────┤
# │          Dev. ID: 5          │          Dev. ID: 7          │
# │            (3, 0)            │            (3, 1)            │
# │       LinMeshCoord=6         │       LinMeshCoord=7         │
# │       LogicalCoord=3         |       LogicalCoord=3         │
# │                              │                              │
# └──────────────────────────────┴──────────────────────────────┘
# Dev. ID is physical mapping
# LinMeshCoord is used for fabric transfers
# LogicalCoord is coordinate in withing a2a dispatch group


def run_dispatch(
    mesh_device,
    model_name,
    seq_len_per_chip,
    emb_dim,
    num_routed_experts,
    num_experts_per_tok,
    dispatch_buffer_capacity_factor,
    num_links,
    topology,
    use_predictable_data,
    input_layout,
    verbose,
    run_pcc_check,
    sp_axis=0,
):
    """Run the TTNN dispatch op in isolation against the torch reference. Shared body for the
    per-model test entrypoints below — they differ only on the (emb_dim, num_routed_experts,
    num_experts_per_tok) shape axis."""
    num_devices = mesh_device.get_num_devices()
    if num_routed_experts % num_devices != 0:
        pytest.skip(f"{num_routed_experts} experts do not divide across {mesh_device.shape} devices")

    if num_devices >= 8 and not run_pcc_check and use_predictable_data:
        pytest.skip("8-chip perf only runs with random data")

    torch.manual_seed(42)

    mesh_config = extract_mesh_config(mesh_device, sp_axis)
    dispatch_group_size = mesh_config.dispatch_group_size
    num_dispatch_groups = mesh_config.num_dispatch_groups

    logger.debug(
        f"Testing with {sp_axis=}, {mesh_device.shape=}, {num_devices=} {dispatch_group_size=} {num_dispatch_groups=}"
    )
    ttnn.visualize_mesh_device(mesh_device)

    signpost(
        f"Dispatch {mesh_device=} {num_devices=} {dispatch_group_size=} {num_dispatch_groups=} {seq_len_per_chip=} {emb_dim=} {num_routed_experts=} {num_experts_per_tok=} {use_predictable_data=} {num_links=} {topology=}"
    )

    (
        experts_per_chip,
        metadata_len,
        max_dispatch_buffer_token_size,
        max_dispatched_tokens_per_expert,
    ) = compute_constants(
        seq_len_per_chip,
        num_routed_experts,
        num_experts_per_tok,
        num_devices,
        dispatch_group_size,
        dispatch_buffer_capacity_factor,
    )
    logger.debug(
        f"{experts_per_chip=}, {metadata_len=}, {max_dispatch_buffer_token_size=}, {max_dispatched_tokens_per_expert=}"
    )

    # Initialize inputs using helper function
    if use_predictable_data:
        x, _, indices = initialize_predictable_test_inputs(
            dispatch_group_size=dispatch_group_size,
            seq_len_per_chip=seq_len_per_chip,
            emb_dim=emb_dim,
            num_routed_experts=num_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            max_dispatched_tokens_per_expert=max_dispatched_tokens_per_expert,
            num_dispatch_groups=num_dispatch_groups,
        )
        logger.debug("Using PREDICTABLE test data for debugging")
    else:
        x, _, indices = initialize_test_inputs(
            dispatch_group_size=dispatch_group_size,
            seq_len_per_chip=seq_len_per_chip,
            emb_dim=emb_dim,
            num_routed_experts=num_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            max_dispatched_tokens_per_expert=max_dispatched_tokens_per_expert,
            num_dispatch_groups=num_dispatch_groups,
        )
        logger.debug("Using RANDOM test data")

    logger.debug(f"Input shapes: {x.shape=}, {indices.shape=}")

    # x and indices: sharded across SP axis, replicated across EP ranks
    mesh_mapper_replicated = get_dispatch_input_mesh_mapper(mesh_device, sp_axis)

    tt_x = ttnn.from_torch(
        x, mesh_mapper=mesh_mapper_replicated, layout=input_layout, device=mesh_device, dtype=ttnn.bfloat16
    )
    tt_indices = ttnn.from_torch(
        indices,
        mesh_mapper=mesh_mapper_replicated,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        dtype=ttnn.uint16,
    )

    # Create expert dispatch table
    expert_dispatch_table = ExpertMapping.create_dispatch_table(
        num_routed_experts=num_routed_experts,
        dispatch_group_size=dispatch_group_size,
        num_dispatch_groups=num_dispatch_groups,
    )
    log_expert_dispatch_table(
        expert_dispatch_table=expert_dispatch_table,
        num_dispatch_groups=num_dispatch_groups,
        dispatch_group_size=dispatch_group_size,
        num_routed_experts=num_routed_experts,
    )

    # Initialize torch dispatch module with num_dispatch_groups support
    torch_dispatch_module = TorchDispatchModule(
        dispatch_group_size=dispatch_group_size,
        experts_per_chip=experts_per_chip,
        num_routed_experts=num_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        metadata_len=metadata_len,
        max_dispatched_tokens_per_expert=max_dispatched_tokens_per_expert,
        max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
        seq_len_per_chip=seq_len_per_chip,
        emb_dim=emb_dim,
        num_dispatch_groups=num_dispatch_groups,
        expert_dispatch_table=expert_dispatch_table,
    )

    tt_dispatch_module = TtDispatchModule(
        dispatch_group_size=dispatch_group_size,
        experts_per_chip=experts_per_chip,
        num_routed_experts=num_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        metadata_len=metadata_len,
        max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
        cluster_axis=sp_axis,
        num_links=num_links,
        topology=topology,
    )

    # Compute gate outputs (offsets and token counts) before dispatch
    expert_offsets, expert_token_counts, expert_region_offsets, _ = get_gate_outputs(
        indices,
        dispatch_group_size,
        num_routed_experts,
        experts_per_chip,
        seq_len_per_chip,
        num_experts_per_tok,
        expert_dispatch_table=expert_dispatch_table,
    )

    # Forward pass through TTNN dispatch
    tt_expert_offsets = TtDispatchModule.shard_expert_offsets(mesh_device, expert_offsets, sp_axis)
    tt_expert_dispatch_table = TtDispatchModule.shard_expert_dispatch_table(mesh_device, expert_dispatch_table, sp_axis)

    tt_dispatched, tt_metadata = tt_dispatch_module(tt_x, tt_indices, tt_expert_offsets, tt_expert_dispatch_table)

    if not run_pcc_check:
        ttnn.synchronize_device(mesh_device)
        logger.debug("Skipping PCC validation (run_pcc_check=False)")
        return

    # Run torch reference for all EP ranks at once
    torch_dispatched, torch_metadata = torch_dispatch_module(x, indices, expert_offsets)

    # Convert TTNN outputs to torch for comparison
    mesh_composer = get_ep_mesh_composer(mesh_device, sp_axis)
    tt_out_dispatched = ttnn.to_torch(tt_dispatched, mesh_composer=mesh_composer, dtype=torch.float32)
    tt_out_metadata = ttnn.to_torch(tt_metadata, mesh_composer=mesh_composer)

    assert_output_shape(tt_out_dispatched, num_dispatch_groups, dispatch_group_size, "dispatched buffer")

    # Quick sanity check of first elements (verbose mode only)
    if verbose:
        logger.debug(f"{tt_out_dispatched[0][0][0][0][0]=} | {tt_out_dispatched[0][1][0][0][0]=}")
        logger.debug(f"{torch_dispatched[0][0][0][0][0]=} | {torch_dispatched[0][1][0][0][0]=}")
        logger.debug(f"{tt_out_metadata[0][0][0][0][0:4]=} | {tt_out_metadata[0][1][0][0][0:4]=}")
        logger.debug(f"{torch_metadata[0][0][0][0][0:4]=} | {torch_metadata[0][1][0][0][0:4]=}")
        logger.debug(f"{expert_token_counts.shape=}, {expert_token_counts=}")
        logger.debug(f"{expert_offsets.shape=}, {expert_offsets=}")

    # Verify dispatched data matches reference (each EP rank against its torch reference).
    buffer_result = validate_dispatch_buffer(
        torch_dispatched,
        tt_out_dispatched,
        expert_region_offsets,
        expert_token_counts,
        expert_dispatch_table,
        num_dispatch_groups,
        dispatch_group_size,
        experts_per_chip,
        verbose=verbose,
    )

    # The op writes each token's source as a row-major mesh index; re-encode the reference's to match.
    metadata_result = validate_dispatch_metadata(
        ExpertMapping.metadata_source_for_sp_axis(torch_metadata, num_dispatch_groups, dispatch_group_size, sp_axis),
        tt_out_metadata,
        expert_region_offsets,
        expert_token_counts,
        expert_dispatch_table,
        num_dispatch_groups,
        dispatch_group_size,
        experts_per_chip,
        verbose=verbose,
    )

    # Log summaries and visualization
    log_validation_results(
        results=[buffer_result, metadata_result],
        num_dispatch_groups=num_dispatch_groups,
        dispatch_group_size=dispatch_group_size,
        title="Dispatch Validation Results",
    )

    assert (
        buffer_result.passed and metadata_result.passed
    ), f"Some slots did not match! buffer={buffer_result.passed} metadata={metadata_result.passed} Check logs for details."

    logger.debug("✅ TTNN dispatch operation matches torch reference!")


# Per-model dispatch shapes as (id_prefix, config, extended_model). Each model contributes two
# param sets sharing the same scaling rationale: these models deploy their routed experts across a
# 32-chip Galaxy (experts/chip = NUM_ROUTED_EXPERTS // num_devices), but this op test runs on at
# most 8 chips. The perf param scales experts down by 32/8 = 4 to preserve per-chip load; the PCC
# param shrinks further (// 16 experts, half experts/token) to keep the full comparison cheap.
# dispatch_buffer_capacity_factor is ceil(N/2) of the most conservative integer N such that
# dgs*seq*N >= worst-case dispatch buffer; real traffic stays well under.
#
# DeepSeek V3 is the baseline shape and runs by default; every other model is gated behind
# @pytest.mark.extended_model.
DISPATCH_MODELS = [
    ("dsv3", DeepSeekV3Config, False),
    ("glm_53", GLM53Config, True),
    ("moe_7168x2048", Moe7168x2048, True),
    ("moe_3072x1536", Moe3072x1536, True),
    ("dsv4_pro", ProShape, True),
    ("dsv4_flash", FlashShape, True),
    ("gptoss_120b", GptOss120BConfig, True),
]


def dispatch_shape_params():
    """Build the shape and PCC cases, marking non-baseline models as extended."""
    params = []
    for name, config, extended in DISPATCH_MODELS:
        marks = []
        if extended:
            marks.append(pytest.mark.extended_model)
        marks = tuple(marks)
        # (model_name, seq_len_per_chip, emb_dim, num_routed_experts, num_experts_per_tok,
        #  dispatch_buffer_capacity_factor, run_pcc_check)
        params.append(
            pytest.param(
                name, 32, config.EMB_SIZE, config.NUM_ROUTED_EXPERTS // 16, 4, 4, True, marks=marks, id=f"{name}-pcc"
            )
        )
        params.append(
            pytest.param(
                name,
                640,
                config.EMB_SIZE,
                config.NUM_ROUTED_EXPERTS // 4,
                2,
                8,
                False,
                marks=marks,
                id=f"{name}-perf_no_pcc",
            )
        )
    return params


# Two-link subset of the shared dispatch/combine mesh table. The 1-link rows are redundant
# coverage here; everything else about the profiles stays owned by ALL_MESH_CONFIGS.
_MESH_IDS = (
    "fabric2d-torus-y-4x1-2link",
    "fabric2d-torus-y-8x1-2link",
    "fabric2d-torus-x-4x4-2link",
    "fabric2d-torus-xy-4x4-2link",
    "fabric2d-torus-xy-8x4-2link",
)
_MESH_CONFIGS = [param for param in ALL_MESH_CONFIGS if param.id in _MESH_IDS]
assert len(_MESH_CONFIGS) == len(_MESH_IDS), "dispatch mesh configs missing from ALL_MESH_CONFIGS"


def _ci_unsupported_param_combos(**params):
    mesh_device = params["mesh_device"]
    run_pcc_check = params["run_pcc_check"]
    use_predictable_data = params["use_predictable_data"]
    on_ci = params["is_ci_env"] or params["is_ci_v2_env"]
    num_devices = mesh_device[0] * mesh_device[1]
    if num_devices >= 8 and not run_pcc_check and use_predictable_data:
        return True
    if on_ci:
        # Perf (no-pcc) variants prove nothing without a correctness check, so direct CI
        # collection drops them. Perf CI enters through wrapper tests whose
        # --wrapper-invocation flag bypasses this predicate entirely, so they still run there.
        if not run_pcc_check:
            return True

    return False


@pytest.mark.uncollect_if(pred=_ci_unsupported_param_combos)
@pytest.mark.parametrize(
    "model_name, seq_len_per_chip, emb_dim, num_routed_experts, num_experts_per_tok, dispatch_buffer_capacity_factor, run_pcc_check",
    dispatch_shape_params(),
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    _MESH_CONFIGS,
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("use_predictable_data", [True, False], ids=["predictable", "random"])
@pytest.mark.parametrize(
    "input_layout",
    [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    ids=["tile", "row_major"],
)
@pytest.mark.parametrize("verbose", [False])
def test_ttnn_dispatch(
    mesh_device,
    device_params,
    model_name,
    seq_len_per_chip,
    emb_dim,
    num_routed_experts,
    num_experts_per_tok,
    dispatch_buffer_capacity_factor,
    num_links,
    use_predictable_data,
    input_layout,
    verbose,
    run_pcc_check,
):
    topology = per_axis_topology(device_params["fabric_config"])[0]
    run_dispatch(
        mesh_device,
        model_name,
        seq_len_per_chip,
        emb_dim,
        num_routed_experts,
        num_experts_per_tok,
        dispatch_buffer_capacity_factor,
        num_links,
        topology,
        use_predictable_data,
        input_layout,
        verbose,
        run_pcc_check,
    )
