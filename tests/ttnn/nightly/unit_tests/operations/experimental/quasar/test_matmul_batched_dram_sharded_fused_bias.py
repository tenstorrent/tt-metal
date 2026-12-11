# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DRAM-sharded matmul factories of the Quasar matmul copy.

Batched HEIGHT_SHARDED DRAM matmul with batches_per_core > 1: fused-bias hang and packer L1 acc partials CB sizing.
fp32 partials over several K blocks, and the plain (width-sharded) DRAM-sharded factory with bias and activations.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device

# Program-config types are bound on the C++ submodule, not ttnn.experimental.quasar.
qsr = ttnn._ttnn.operations.experimental.quasar


@pytest.mark.parametrize(
    "n_tiles",
    [
        pytest.param(1, id="bias_one_tile"),
        pytest.param(None, id="bias_all_dram_banks"),
    ],
)
def test_quasar_batched_dram_sharded_matmul_fused_bias_multi_batch(device, n_tiles):
    """FUSE_BIAS with batches_per_core > 1, through the device operation: public linear adds a batched-in1 bias
    as a separate op."""
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(workers)
    tile = 32
    m = k = tile
    n = tile * (num_banks if n_tiles is None else n_tiles)
    batches_per_core = 2
    batch = batches_per_core * num_banks

    worker_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers]
    )
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})
    in0_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, (batches_per_core * m, k), ttnn.ShardOrientation.ROW_MAJOR),
    )
    in1_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, (batches_per_core * k, n), ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, (batches_per_core * m, n), ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch.manual_seed(12345)
    in0 = torch.rand([1, batch, m, k], dtype=torch.bfloat16)
    in1 = torch.rand([1, batch, k, n], dtype=torch.bfloat16)
    bias = torch.rand([1, 1, 1, n], dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in0_mc)
    in1_t = ttnn.from_torch(in1, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in1_mc)
    bias_t = ttnn.from_torch(
        bias, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    params = qsr.MatmulParams()
    params.program_config = qsr.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=k // tile,
        per_core_M=m // tile,
        per_core_N=n // tile,
        fused_activation=None,
    )
    params.output_mem_config = out_mc
    params.output_dtype = ttnn.bfloat16

    attributes = qsr.create_matmul_attributes(in0_t, in1_t, params, [])
    tensor_args = qsr.MatmulInputs()
    tensor_args.input_tensors = [in0_t, in1_t]
    tensor_args.optional_input_tensors = [bias_t]

    factory = qsr.matmul_select_program_factory(attributes, tensor_args)
    assert isinstance(
        factory, qsr.MatmulMultiCoreReuseBatchedHSDRAMShardedProgramFactory
    ), f"Expected batched HS DRAM factory, got {type(factory)}"

    output = qsr.MatmulDeviceOperation.invoke(in0_t, in1_t, bias_t, attributes)
    got = ttnn.to_torch(output[0])
    ref = torch.matmul(in0, in1) + bias
    assert_with_pcc(ref, got, pcc=0.999)


@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "fused_bias"])
@pytest.mark.parametrize("fill", ["ones", "rand"])
def test_quasar_batched_dram_sharded_matmul_packer_l1_acc_multi_batch(device, fill, use_bias):
    """Packer L1 acc with batches_per_core > 1 must not alias the partials CB onto the full output shard."""
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(workers)
    tile = 32
    m = tile
    k = 4 * tile
    n = 12 * tile
    batches_per_core = 2
    batch = batches_per_core * num_banks

    worker_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers]
    )
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})
    in0_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, (batches_per_core * m, k), ttnn.ShardOrientation.ROW_MAJOR),
    )
    in1_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, (batches_per_core * k, n), ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, (batches_per_core * m, n), ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch.manual_seed(0)
    make = torch.ones if fill == "ones" else torch.rand
    in0 = make([1, batch, m, k], dtype=torch.bfloat16)
    in1 = make([1, batch, k, n], dtype=torch.bfloat16)
    bias = make([1, 1, 1, n], dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in0_mc)
    in1_t = ttnn.from_torch(in1, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in1_mc)
    bias_t = (
        ttnn.from_torch(
            bias, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if use_bias
        else None
    )

    params = qsr.MatmulParams()
    params.program_config = qsr.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=1,
        per_core_M=m // tile,
        per_core_N=n // tile,
        fused_activation=None,
    )
    params.output_mem_config = out_mc
    params.output_dtype = ttnn.bfloat16
    # fp32_dest_acc_en=False keeps the partials format equal to the bf16 output, the case that shared the CB.
    params.compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )

    attributes = qsr.create_matmul_attributes(in0_t, in1_t, params, [])
    tensor_args = qsr.MatmulInputs()
    tensor_args.input_tensors = [in0_t, in1_t]
    tensor_args.optional_input_tensors = [bias_t]

    factory = qsr.matmul_select_program_factory(attributes, tensor_args)
    assert isinstance(
        factory, qsr.MatmulMultiCoreReuseBatchedHSDRAMShardedProgramFactory
    ), f"Expected batched HS DRAM factory, got {type(factory)}"

    output = qsr.MatmulDeviceOperation.invoke(in0_t, in1_t, bias_t, attributes)
    got = ttnn.to_torch(output[0]).float()
    ref = torch.matmul(in0.float(), in1.float())
    if use_bias:
        ref = ref + bias.float()
    if fill == "ones":
        assert torch.equal(got, ref), f"Expected all {ref.flatten()[0].item()}, got {torch.unique(got).tolist()}"
    else:
        # Partials are rounded to bf16 after each of the k // tile blocks.
        bf16_ulp = torch.exp2(torch.floor(torch.log2(ref.abs())) - 7)
        ulp_err = ((got - ref).abs() / bf16_ulp).max().item()
        assert ulp_err <= 4, f"Max per-element error {ulp_err} bf16 ULPs exceeds 4"


def _batched_ds_fp32_matmul(device, packer_l1_acc):
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(workers)
    tile = 32
    m, k, n = tile, 4 * tile, 2 * tile
    worker_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers]
    )
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})

    def height_sharded(grid, buffer_type, shard_shape):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            buffer_type,
            ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        )

    torch.manual_seed(0)
    in0_t = ttnn.from_torch(
        torch.rand([1, num_banks, m, k]),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=height_sharded(worker_grid, ttnn.BufferType.L1, (m, k)),
    )
    in1_t = ttnn.from_torch(
        torch.rand([1, num_banks, k, n]),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=height_sharded(dram_grid, ttnn.BufferType.DRAM, (k, n)),
    )
    out = ttnn.experimental.quasar.matmul(
        in0_t,
        in1_t,
        program_config=qsr.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
            in0_block_w=1, per_core_M=m // tile, per_core_N=n // tile, fused_activation=None
        ),
        memory_config=height_sharded(worker_grid, ttnn.BufferType.L1, (m, n)),
        dtype=ttnn.float32,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=packer_l1_acc,
        ),
    )
    golden = ttnn.to_torch(in0_t).double() @ ttnn.to_torch(in1_t).double()
    return ttnn.to_torch(out).double(), golden


@pytest.mark.parametrize("packer_l1_acc", [False, True], ids=["reload_every_K_block", "packer_l1_acc"])
def test_quasar_batched_dram_sharded_matmul_fp32_partials(device, packer_l1_acc):
    """fp32 Dest over four K blocks without a bias: the partials reload to Dest in fp32, not through SrcA as TF32."""
    out, golden = _batched_ds_fp32_matmul(device, packer_l1_acc)
    max_err = ((out - golden).abs().max() / golden.abs().max()).item()
    assert max_err < 2e-4, f"max error {max_err:.3g} of the largest output"


def run_dram_sharded_matmul(
    device, *, bias, fused_activation, fp32_dest_acc_en=False, in1_dtype=ttnn.bfloat16, bias_interleaved=False
):
    """Plain DRAM-sharded matmul: in0 width-sharded in L1, in1 (and the bias row) width-sharded over the DRAM banks,
    four K blocks per bank. Returns (output, golden before the activation) as float64."""
    num_banks = device.dram_grid_size().x
    grid = device.compute_with_storage_grid_size()
    if num_banks > grid.x * grid.y:
        pytest.skip(f"needs one worker core per DRAM bank: {num_banks} banks, {grid.x}x{grid.y} grid")
    tile = 32
    m, k, n = tile, 4 * tile * num_banks, 2 * tile * num_banks
    workers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(num_banks)]
    worker_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})

    def width_sharded(grid, buffer_type, shard_shape):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            buffer_type,
            ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        )

    torch.manual_seed(0)
    rand = torch.rand if fp32_dest_acc_en else torch.randn
    a_t = ttnn.from_torch(
        rand(1, 1, m, k),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=width_sharded(worker_grid, ttnn.BufferType.L1, [m, k // num_banks]),
    )
    b_t = ttnn.from_torch(
        rand(1, 1, k, n),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=width_sharded(dram_grid, ttnn.BufferType.DRAM, [k, n // num_banks]),
    )
    golden = ttnn.to_torch(a_t).double() @ ttnn.to_torch(b_t).double()
    kwargs = dict(
        program_config=qsr.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=1, per_core_M=m // tile, per_core_N=n // tile // num_banks, fused_activation=fused_activation
        ),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1),
        dtype=ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=False,
        ),
    )
    if bias:
        bias_t = ttnn.from_torch(
            torch.randn(1, 1, 1, n),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=(
                ttnn.DRAM_MEMORY_CONFIG
                if bias_interleaved
                else width_sharded(dram_grid, ttnn.BufferType.DRAM, [tile, n // num_banks])
            ),
        )
        golden = golden + ttnn.to_torch(bias_t)[..., :1, :].double()
        out = ttnn.experimental.quasar.linear(a_t, b_t, bias=bias_t, **kwargs)
    else:
        out = ttnn.experimental.quasar.matmul(a_t, b_t, **kwargs)
    return ttnn.to_torch(out).double(), golden


@pytest.mark.parametrize(
    "activation, torch_activation",
    [(ttnn.UnaryOpType.RELU, torch.relu), (ttnn.UnaryOpType.SILU, torch.nn.functional.silu)],
    ids=["relu", "silu"],
)
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_quasar_dram_sharded_matmul_activation(device, expect_error, bias, activation, torch_activation):
    """RELU runs in the packer on every arch; SFPU activations run on WH/BH, and Quasar rejects them."""
    fused_activation = ttnn.UnaryWithParam(activation)
    if activation != ttnn.UnaryOpType.RELU and device.arch() == ttnn.device.Arch.QUASAR:
        with expect_error(RuntimeError, "only supports RELU"):
            run_dram_sharded_matmul(device, bias=bias, fused_activation=fused_activation)
        return
    out, golden = run_dram_sharded_matmul(device, bias=bias, fused_activation=fused_activation)
    assert_with_pcc(torch_activation(golden), out, 0.999)


def test_quasar_dram_sharded_matmul_fp32_partials(device):
    """fp32 Dest over K blocks without a bias: the partials reload to Dest in fp32."""
    out, golden = run_dram_sharded_matmul(device, bias=False, fused_activation=None, fp32_dest_acc_en=True)
    max_err = ((out - golden).abs().max() / golden.abs().max()).item()
    assert max_err < 2e-4, f"max error {max_err:.3g} of the largest output"


def test_quasar_dram_sharded_matmul_interleaved_bias(device):
    """The reader reads a fused bias by DRAM bank like the weights, so an interleaved bias is added after the matmul."""
    out, golden = run_dram_sharded_matmul(device, bias=True, fused_activation=None, bias_interleaved=True)
    assert_with_pcc(golden, out, 0.999)
