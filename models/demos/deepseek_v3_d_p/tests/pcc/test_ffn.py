# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
PCC test for TtFFN module (TP=4).

Compares TorchExpert (reference) against TtFFN (multi-chip TTNN)
to verify correctness with DeepSeek 671B FFN dimensions.
"""

import os
import statistics

import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.trace import device_samples_us, measure_replays
from models.demos.deepseek_v3_d_p.tests.operator_shapes import ProShape
from models.demos.deepseek_v3_d_p.tests.prefill_cases import mistral_5_flash as flash
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import (
    ACTIVATION_CLAMPED_SILU_GLU,
    ACTIVATION_SILU,
    ACTIVATION_SITU,
)
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_ffn import EMB_DIM, HIDDEN_DIM, TtFfn, tile_pair_interleave
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.tt_transformers.tt.ccl import get_num_links
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32], ids=["bf8", "bf16", "fp32"])
@pytest.mark.parametrize("lead", [(), (2,)], ids=["2d", "lead2"])
def test_tile_pair_interleave(mesh_device, dtype, lead):
    """The fused GLU's gate|up weight, interleaved on device, equals the host interleave of the same device weights bit
    for bit: whole tiles only change places, so a block-float weight is not requantized differently and an fp32 one is
    not rounded. Leading dims are kept."""
    torch.manual_seed(0)
    k, h = 256, 384
    rows = k * (lead[0] if lead else 1)
    device_weight = lambda w: ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(rows, -1)
    gate, up = device_weight(torch.randn(*lead, k, h)), device_weight(torch.randn(*lead, k, h))
    interleaved = tile_pair_interleave(gate, up)
    assert list(interleaved.shape) == [*lead, k, 2 * h]
    got = host(interleaved)
    tiles = h // ttnn.TILE_SIZE
    want = torch.stack([host(gate).reshape(rows, tiles, 32), host(up).reshape(rows, tiles, 32)], dim=2).reshape(
        rows, 2 * h
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "batch_seq_len, emb_dim, hidden_dim, activation",
    [
        (PREFILL_CHUNK_TOKENS_PER_CHIP, EMB_DIM, HIDDEN_DIM, ACTIVATION_SILU),
        # Kimi-K3's layer-0 dense FFN: 33792 wide, on the checkpoint's SiTU-GLU (#53625). Both the
        # width and the activation are new here — 33792 is 1.8x DSv3's 18432, and it is far past
        # ttnn.situ_glu's 3072 L1 cutoff, so every intermediate is a full-size DRAM tensor.
        (PREFILL_CHUNK_TOKENS_PER_CHIP, EMB_DIM, KimiK3Config.INTERMEDIATE_SIZE, ACTIVATION_SITU),
        # The same over a packed forward's rows (4 chunks): more rows per chip than the fused gather was tuned at.
        (4 * PREFILL_CHUNK_TOKENS_PER_CHIP, EMB_DIM, KimiK3Config.INTERMEDIATE_SIZE, ACTIVATION_SITU),
        # TtFfn's clamped branch at the DeepSeek default width. No shipped config selects it --
        # V4, the only clamped model, is MoE on every layer -- so this is its only coverage.
        (PREFILL_CHUNK_TOKENS_PER_CHIP, EMB_DIM, HIDDEN_DIM, ACTIVATION_CLAMPED_SILU_GLU),
        # GLM-5.3's dense layers 0-2: 6144 -> 12288, SiLU-GLU.
        (PREFILL_CHUNK_TOKENS_PER_CHIP, GLM53Config.EMB_SIZE, GLM53Config.INTERMEDIATE_SIZE, ACTIVATION_SILU),
        (4 * PREFILL_CHUNK_TOKENS_PER_CHIP, GLM53Config.EMB_SIZE, GLM53Config.INTERMEDIATE_SIZE, ACTIVATION_SILU),
    ],
    ids=[
        "isl_5k",
        "isl_5k-k3-33792-situ",
        "isl_20k-k3-33792-situ",
        "isl_5k-v4-18432-clamped",
        "isl_5k-glm-12288",
        "isl_20k-glm-12288",
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links, tp_axis",
    [
        pytest.param(
            (1, 4),
            torus_x_device_params(),
            1,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 4), topology="ring"),
            id="torus-x-1x4",
        ),
        # The only param an 8-device box can run; torus-x needs a 4-device ring.
        pytest.param(
            (2, 4),
            fabric2d_device_params(),
            2,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-mesh-2x4",
        ),
        # BH Galaxy, the production shape.
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=KimiK3Config.FABRIC_PAYLOAD_SIZE),
            2,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        # One 4x4 prefill stage (a Galaxy tray half): TP=4 on the axis-1 ring, SP on the axis-0 line.
        pytest.param(
            (4, 4),
            torus_x_device_params(fabric_payload_size=KimiK3Config.FABRIC_PAYLOAD_SIZE),
            2,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(fabric_payload_size=KimiK3Config.FABRIC_PAYLOAD_SIZE),
            2,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("fuse_tp_collectives", [False, True], ids=["unfused", "fused"])
def test_ffn_pcc(
    mesh_device,
    device_params,
    batch_seq_len: int,
    emb_dim: int,
    hidden_dim: int,
    activation: str,
    num_links: int,
    tp_axis: int,
    fuse_tp_collectives: bool,
):
    """
    Test TtFfn PCC against TorchExpert reference.

    Uses DeepSeek 671B dimensions:
        - emb_dim: 7168
        - hidden_dim: 18432
        - activations: bfloat16
        - weights bfloat8_b (explore bfp4 in future)

    ``hidden_dim`` / ``activation`` are parametrized so Kimi-K3's dense layer 0 (33792 wide, SiTU)
    is covered alongside the DeepSeek default.
    """
    if activation == ACTIVATION_SITU and not is_blackhole():
        pytest.skip("SiTU-GLU needs ttnn.softcap, which is Blackhole-only")
    if fuse_tp_collectives and hidden_dim not in (KimiK3Config.INTERMEDIATE_SIZE, GLM53Config.INTERMEDIATE_SIZE):
        pytest.skip("the fused TP collectives run in production on Kimi-K3 and GLM-5.3's dense layers only")
    if fuse_tp_collectives and not is_blackhole():
        pytest.skip("the fused TP collectives need a core column free of the matmul grid (Blackhole)")

    activations_dtype = ttnn.bfloat16
    weights_dtype = ttnn.bfloat8_b
    # Only read on the SiTU path; reference and device must share one pair of betas.
    situ_betas = dict(
        situ_beta=KimiK3Config.ACTIVATION_SITU_BETA,
        situ_linear_beta=KimiK3Config.ACTIVATION_SITU_LINEAR_BETA,
    )
    # Only read on the clamped path. The reference's default weight init leaves the projections
    # far short of the clamp, so the gate and up weights are scaled up to reach it.
    is_clamped = activation == ACTIVATION_CLAMPED_SILU_GLU
    clamp_limit = ProShape.SWIGLU_LIMIT
    gate_up_scale = 4.5 if is_clamped else 1.0

    topology = per_axis_topology(device_params["fabric_config"])[tp_axis]
    num_devices = mesh_device.get_num_devices()
    mesh_shape = mesh_device.shape
    logger.debug(f"Testing with mesh_shape={mesh_shape}, num_devices={num_devices}")
    logger.debug(f"batch_seq_len={batch_seq_len}, emb_dim={emb_dim}, hidden_dim={hidden_dim}, {activation=}")

    signpost(f"FFN PCC test - {mesh_shape=} {batch_seq_len=} {hidden_dim=} {activation=} {num_links=} {topology=}")

    actual_num_links = get_num_links(mesh_device, cluster_axis=tp_axis)
    logger.debug(f"Available ethernet links along the TP axis: {actual_num_links}")
    logger.debug(f"Using num_links={num_links}, topology={topology}")

    # Create PyTorch reference model with FFN dimensions
    logger.debug("Creating TorchExpert reference with FFN dimensions")
    torch_model = TorchExpert(emb_dim, hidden_dim, activation=activation, **situ_betas)

    # In place, so both sides are graded on one set of weights. down_proj only rescales the
    # output, so it is left alone.
    if gate_up_scale != 1.0:
        with torch.no_grad():
            torch_model.gate_proj.mul_(gate_up_scale)
            torch_model.up_proj.mul_(gate_up_scale)

    torch_weights = {
        "gate_proj": torch_model.gate_proj.data,
        "up_proj": torch_model.up_proj.data,
        "down_proj": torch_model.down_proj.data,
    }

    # Create TTNN FFN model
    logger.debug("Creating TtFfn with same weights")
    tt_model = TtFfn(
        mesh_device=mesh_device,
        torch_weights=torch_weights,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        num_links=num_links,
        topology=topology,
        activations_dtype=activations_dtype,
        weights_dtype=weights_dtype,
        activation=activation,
        clamped_silu_glu_limit=clamp_limit,
        tp_axis=tp_axis,
        fuse_tp_collectives=fuse_tp_collectives,
        **situ_betas,
    )
    if fuse_tp_collectives:
        assert tt_model.fuses_tp_collectives, "the fused path was not taken on this mesh"

    # Create input tensor (replicated across all devices)
    torch_input = torch.randn(batch_seq_len, emb_dim, dtype=torch.float32)
    logger.debug(f"Created torch input: {torch_input.shape}")

    # The fused path takes the TP-sharded input (it gathers inside its first matmul); the plain one the gathered.
    tt_input = ttnn.from_torch(
        torch_input,
        mesh_mapper=(
            ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=mesh_device.shape, dims=(None, -1) if tp_axis == 1 else (-1, None)
            )
            if fuse_tp_collectives
            else ttnn.ReplicateTensorToMesh(mesh_device)
        ),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=activations_dtype,
    )
    logger.debug(f"Created ttnn input: {tt_input.shape}")

    # Run forward passes
    logger.debug("Running torch forward pass")
    torch_output = torch_model(torch_input)
    logger.debug(f"Torch output shape: {torch_output.shape}")

    logger.debug("Running ttnn forward pass")
    tt_output = tt_model(tt_input)
    logger.debug(f"TTNN output shape (sharded): {tt_output.shape}")
    if fuse_tp_collectives:
        # A second call, from an input at another address, reuses the gather's persistent buffer, counters and
        # barrier: it must give the same result.
        again = tt_model(ttnn.clone(tt_input))
        for a, b in zip(ttnn.get_device_tensors(tt_output), ttnn.get_device_tensors(again)):
            assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)), "a second fused call gave a different output"
        ttnn.deallocate(again)

    # Convert and compare
    logger.debug("Converting TTNN output to torch for comparison")
    tt_output_torch = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(
            mesh_device, mesh_shape=mesh_device.shape, dims=(0, -1) if tp_axis == 1 else (-1, 0)
        ),
    )
    logger.debug(f"TTNN output converted to torch: {tt_output_torch.shape}")

    # The input is replicated across the non-TP axis (only the TP axis is sharded), so composing
    # dim 0 stacks mesh_shape[1 - tp_axis] copies of the same result. Tile the reference to match rather than
    # slicing off one copy: a row that diverged would then still show up in the PCC. No-op on a
    # single-row mesh, which is what every non-Galaxy param here is.
    #
    # Tile once and only once -- at K3's 3200x7168 each fp32 copy is ~92 MB, ~734 MB tiled across a
    # Galaxy's 8 rows, in a test that is already multi-gigabyte on the host.
    torch_reference = torch_output.repeat(mesh_shape[1 - tp_axis], 1)

    logger.debug("Comparing outputs with PCC")
    pcc_passed, pcc_message = assert_with_pcc(
        torch_reference.to(torch.float32),
        tt_output_torch.to(torch.float32),
        pcc=0.97,
    )

    logger.debug(f"PCC comparison: {pcc_message}")
    assert pcc_passed, f"PCC test failed: {pcc_message}"

    logger.debug("PCC test passed!")


@pytest.mark.parametrize(
    "mesh_device, device_params, num_links, tp_axis",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=KimiK3Config.FABRIC_PAYLOAD_SIZE),
            2,
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("forward_chunks", [2, 4], ids=["f2", "f4"])
def test_ffn_fused_rows_position_invariant(mesh_device, device_params, num_links, tp_axis, forward_chunks):
    """The fused dense FFN must give a row the same bits wherever it sits, as packed forwards require.

    Rolling the input by one chunk and the output back must be bit-identical.
    """
    if not is_blackhole():
        pytest.skip("the fused TP collectives need a core column free of the matmul grid (Blackhole)")
    rows = forward_chunks * PREFILL_CHUNK_TOKENS_PER_CHIP
    emb_dim, hidden_dim = EMB_DIM, KimiK3Config.INTERMEDIATE_SIZE
    torch.manual_seed(0)
    torch_model = TorchExpert(
        emb_dim,
        hidden_dim,
        activation=ACTIVATION_SITU,
        situ_beta=KimiK3Config.ACTIVATION_SITU_BETA,
        situ_linear_beta=KimiK3Config.ACTIVATION_SITU_LINEAR_BETA,
    )
    tt_model = TtFfn(
        mesh_device=mesh_device,
        torch_weights={
            "gate_proj": torch_model.gate_proj.data,
            "up_proj": torch_model.up_proj.data,
            "down_proj": torch_model.down_proj.data,
        },
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"])[tp_axis],
        activations_dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        activation=ACTIVATION_SITU,
        tp_axis=tp_axis,
        fuse_tp_collectives=True,
        situ_beta=KimiK3Config.ACTIVATION_SITU_BETA,
        situ_linear_beta=KimiK3Config.ACTIVATION_SITU_LINEAR_BETA,
    )
    assert tt_model.fuses_tp_collectives, "the fused path was not taken on this mesh"

    def run(x):
        tt_x = ttnn.from_torch(
            x,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=mesh_device.shape, dims=(None, -1) if tp_axis == 1 else (-1, None)
            ),
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            dtype=ttnn.bfloat16,
        )
        y = tt_model(tt_x)
        out = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(y)]
        ttnn.deallocate(y)
        ttnn.deallocate(tt_x)
        return out

    x = torch.randn(rows, emb_dim, dtype=torch.float32).to(torch.bfloat16)
    shift = PREFILL_CHUNK_TOKENS_PER_CHIP
    base = run(x)
    # The down projection must take the plan the regression lived in, or this test covers nothing.
    plan = dict(ttnn._ttnn.operations.experimental.ccl_experimental._matmul_reduce_scatter_prefill_last_plan())
    assert (
        plan["schedule"] == "ring_balanced" and plan["xblock"] == "stream" and min(plan["grid"]) >= 2
    ), f"down projection plan changed, the test no longer covers a streamed balanced-ring plan: {plan}"
    assert plan["half_split"] == "n", f"a row-dependent half split makes rows round by position: {plan}"
    rolled = run(torch.roll(x, shifts=shift, dims=0))
    for device, (a, b) in enumerate(zip(base, rolled)):
        b = torch.roll(b, shifts=-shift, dims=-2)
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs()
            pytest.fail(
                f"device {device}: {int((diff != 0).sum())} elements differ after moving rows by one chunk "
                f"(max |diff| {diff.max().item():.3e}): the fused FFN's result depends on a row's position"
            )


def _fused_ffn(mesh_device, device_params, rows, config=GLM53Config, activation=None):
    tp_axis = 1
    emb_dim, hidden_dim = config.EMB_SIZE, config.INTERMEDIATE_SIZE
    torch.manual_seed(0)
    weights = {}
    options = {}
    if activation:
        from models.demos.deepseek_v3_d_p.tt.projections import hifi4_fp32_config

        options.update(
            activation=config.FFN_ACTIVATION,
            activation_tanh_clamp_scale=config.ACTIVATION_TANH_CLAMP_SCALE,
            compute_kernel_config=hifi4_fp32_config(mesh_device),
        )
    else:
        weights["gate_proj"] = torch.randn(hidden_dim, emb_dim) * emb_dim**-0.5
    weights["up_proj"] = torch.randn(hidden_dim, emb_dim) * emb_dim**-0.5
    weights["down_proj"] = torch.randn(emb_dim, hidden_dim) * hidden_dim**-0.5
    tt_model = TtFfn(
        mesh_device=mesh_device,
        torch_weights=weights,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        num_links=2,
        topology=per_axis_topology(device_params["fabric_config"])[tp_axis],
        activations_dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        **options,
        tp_axis=tp_axis,
        fuse_tp_collectives=True,
    )
    assert tt_model.fuses_tp_collectives, "the fused path was not taken on this mesh"
    x = torch.randn(rows, emb_dim)
    tt_input = ttnn.from_torch(
        x,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, -1)),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )
    expected = None
    if activation:
        assert not tt_model.gated
        z = activation((x @ weights["up_proj"].T).bfloat16(), config.ACTIVATION_TANH_CLAMP_SCALE)
        expected = z.float() @ weights["down_proj"].T
    return tt_model, tt_input, expected


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.parametrize(
    "mesh_device, device_params, config, activation",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE),
            GLM53Config,
            None,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        pytest.param(
            (4, 4),
            torus_x_device_params(
                fabric_payload_size=FlashConfig.FABRIC_PAYLOAD_SIZE, l1_small_size=FlashConfig.L1_SMALL_SIZE
            ),
            FlashConfig,
            flash.ffn_activation,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="flash-torus-x-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_ffn_packed_prefix_matches_full(mesh_device, device_params, config, activation):
    """A change of pack height must not perturb the inputs to the next MoE router."""
    chunk = PREFILL_CHUNK_TOKENS_PER_CHIP
    model, x, expected = _fused_ffn(mesh_device, device_params, 4 * chunk, config, activation)
    model.prepare_fused(4 * chunk if model.gated else chunk)
    full = model(x, packed=True)
    if expected is not None:
        from tt_py_test_utils_common.measure.accuracy import assert_accurate

        assert model.gate_up_proj.dtype == model.down_proj.dtype == ttnn.bfloat8_b
        assert model.compute_kernel_config.math_fidelity == ttnn.MathFidelity.HiFi4
        assert model.compute_kernel_config.fp32_dest_acc_en
        shards = expected.chunk(mesh_device.shape[1], -1)
        for j, part in enumerate(ttnn.get_device_tensors(full)):
            assert_accurate(
                shards[j % len(shards)],
                ttnn.to_torch(part).float(),
                name="dense",
                pcc_threshold=0.99,
                nrmse_threshold=0.10,
            )

        # Check rounding at the soft cap separately, before the down projection can hide it.
        a = ttnn.from_torch(
            torch.linspace(-40, 40, 4096).reshape(32, 128),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
        )
        capped = ttnn.typecast(ttnn.unary_chain(a, model.relu2[:3]), ttnn.bfloat16)
        separate = ttnn.unary_chain(
            capped, [ttnn.UnaryWithParam(op) for op in (ttnn.UnaryOpType.RELU, ttnn.UnaryOpType.SQUARE)]
        )
        fused = ttnn.unary_chain(a, model.relu2)
        assert torch.equal(
            ttnn.to_torch(ttnn.get_device_tensors(fused)[0]), ttnn.to_torch(ttnn.get_device_tensors(separate)[0])
        )
    for count in (1, 2, 3):
        rows = count * chunk
        prefix = ttnn.slice(x, (0, 0), (rows, x.shape[-1]))
        y = model(prefix, packed=True)
        for ref, got in zip(ttnn.get_device_tensors(full), ttnn.get_device_tensors(y)):
            assert torch.equal(ttnn.to_torch(ref)[:rows], ttnn.to_torch(got)), f"{count} live chunks"
        ttnn.deallocate(y)
        ttnn.deallocate(prefix)


# GLM-5.3's dense layers on the [RING, RING] 4x4 stage, one 2,560-token chunk (640 rows a SP chip), the fused TP collectives
# (all_gather_minimal_matmul_async for gate/up, matmul_reduce_scatter_prefill for down): the forward's device time, each
# program's slowest chip summed. Ceiling in us: the slowest median over three runs on three 14 kW Galaxies (431-441 us) plus 10%.
# Override with TT_METAL_FFN_RING_RING_4X4_MAX_US.
FFN_RING_RING_4X4_CEILING_US = 485


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 4),
            torus_xy_device_params(fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_ffn_ring_ring_4x4_perf(mesh_device, device_params):
    require_high_power("[RING, RING] 4x4 dense FFN perf")
    require_realtime_profiler("dense FFN perf")
    rows = PREFILL_CHUNK_TOKENS_PER_CHIP
    tt_model, tt_input, _ = _fused_ffn(mesh_device, device_params, rows)

    samples = device_samples_us(mesh_device, lambda: tt_model(tt_input))
    median_us = statistics.median(samples)
    print(
        f"FFN_PERF mesh={tuple(mesh_device.shape)} rows={rows} median={median_us:.1f}us "
        f"min={min(samples):.1f}us max={max(samples):.1f}us samples_us={[round(v, 1) for v in samples]}"
    )
    ceiling_us = float(os.environ.get("TT_METAL_FFN_RING_RING_4X4_MAX_US", FFN_RING_RING_4X4_CEILING_US or 0))
    assert ceiling_us > 0, f"no ceiling yet; measured median {median_us:.1f} us"
    assert_perf_gate(
        median_us <= ceiling_us, f"dense FFN forward median {median_us:.1f} us over its ceiling {ceiling_us} us"
    )


# Two HiFi4 matrices on line × ring. Keep the seven-sample device clock used above.
checkpoint_layer = pytest.fixture(flash.recorded_layer)


@flash.checkpoint("ffn", 0)
def test_ffn_checkpoint_perf(mesh_device, device_params, layer, checkpoint_layer, block_case):
    from models.demos.deepseek_v3_d_p.tests.measure.gate import median_ceiling
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
    from tt_py_test_utils_common.measure.accuracy import assert_accurate
    from tt_py_test_utils_common.moe_block_op_checks import assert_no_perf_failures

    block, values = checkpoint_layer
    x = chunk_to_device(mesh_device, values["ffn_norm"].bfloat16()[None, None], [2, 3])
    actual, times = measure_replays(mesh_device, lambda: block.feed_forward(x))
    label = f"{block_case.NAME} F1 L{layer} FFN"
    assert_accurate(values["mlp_out"], actual, name=label, pcc_threshold=0.99, nrmse_threshold=0.10)
    print(label, times)
    assert_no_perf_failures([median_ceiling(label + " device", times["device_us"], block_case.FFN_US, count=7)])
