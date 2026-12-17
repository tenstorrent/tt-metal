// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_minimal_matmul_async_nanobind.hpp"

#include <optional>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "all_gather_minimal_matmul_async.hpp"
#include "ttnn-nanobind/decorators.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::operations::experimental::ccl {

void bind_all_gather_minimal_matmul_async(nb::module_& mod) {
    ttnn::bind_function<"experimental.all_gather_minimal_matmul_async">(
        mod,
        R"doc(
        all_gather_minimal_matmul_async(input_tensor, weight_tensor, bias_tensor=None, *, fused_activation=None, config=None, memory_config=None, dtype=None, compute_kernel_config=None, fuse_swiglu=False, situ_beta=None, situ_linear_beta=None, swiglu_mode=SwigluMode.Off)

        Experimental, high-performance matrix multiply (A @ B [+ bias]) with optional fused activation.
        This op expects TILE layout tensors on device and operates in tile units internally. It is designed
        to be minimal and fast, with a small set of required constraints explicitly validated at runtime.

        Parameters
        ----------
        input_tensor : ttnn.Tensor
            Activation/input matrix A.
            - Layout: TILE (required).
            - Device: must be on device and allocated in a device buffer.
            - DType: one of {DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT4_B}.
            - Shape: [..., M, K]. Upper (leading) dimensions are broadcast over rows (folded into M).

        weight_tensor : ttnn.Tensor
            Weight matrix B.
            - Layout: TILE (required).
            - Device: same device as `input_tensor`; must be allocated in a device buffer.
            - DType: must match `input_tensor` dtype (same set of supported dtypes).
            - Shape: [..., K, N] with no batching; all leading dimensions (dims < -2) must be 1.

        bias_tensor : Optional[ttnn.Tensor], default: None
            Optional row-broadcast bias added to the matmul result before the optional activation.
            - Layout: TILE (required if provided).
            - Device: same device as inputs; must be allocated in a device buffer.
            - DType: one of {DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT4_B}.
            - Shape: [..., N] where all dims except the last are 1. The last dim must equal N.

        scalar : Optional[float], default: None
            Scalar constant multiplier for the addcmul operation.
            Typically 1.0 in DiT transformer blocks.

        addcmul_input_tensor1 : Optional[ttnn.Tensor]
            Residual/base for addcmul.
            - Layout: TILE (required).
            - Device: same device as matmul tensors.
            - Shape: [..., M, N] - must match matmul output shape.

        addcmul_input_tensor2 : ttnn.Tensor
            Gate/multiplier tensor for addcmul: one row broadcast over all M rows, or a full gate.
            - Layout: TILE (required).
            - Device: same device as matmul tensors.
            - Shape: [1, ..., 1, N] (every upper dim 1) - broadcast; or [..., M, N] - one gate row per output row.

        fused_activation : Optional[ttnn.operations.eltwise.unary.common.UnaryWithParam], default: None
            Optional fused unary activation applied per output tile during packing. See ttnn unary utilities
            for supported ops and parameters. Typical examples include relu/gelu/etc. If provided, it is applied
            after bias (if any) and before the tile is written out.

        fuse_swiglu : bool, default: False
            If True, applies SwiGLU activation fused into the matmul: the weight tensor's N columns are
            interpreted as a tile-pair-interleaved [gate|up] layout — column tile 2p is the gate and 2p+1 is
            the up projection for each pair p (``models.tt_dit.utils.tensor.prepare_for_fused_swiglu``
            can be used to produce this layout). The op computes silu(gate) * up and the output width is therefore N/2.
            The bias (if provided) must use the same column layout. N must be divisible by 2*32 (two
            tile-aligned halves). Mutually exclusive with fused_activation.

        situ_beta, situ_linear_beta : Optional[float], default: None
            With fuse_swiglu=True, both set: the fused GLU is SiTU-GLU instead of SwiGLU (Kimi-K3's activation,
            ``ttnn.situ_glu``), on the same tile-pair-interleaved [gate|up] weight:
            situ_beta * tanh(gate / situ_beta) * sigmoid(gate) * situ_linear_beta * tanh(up / situ_linear_beta).
            Both positive; compile-time constants of the compute kernel (a program per pair). Blackhole only.

        swiglu_mode : ttnn.experimental.SwigluMode, default: SwigluMode.Off
            As minimal_matmul's: Silu or Oai applies SwiGLU fused into the matmul on the tile-pair-interleaved
            [gate|up] weight (see fuse_swiglu; the output is N/2 wide).
            - Silu: silu(gate) * up, the same as fuse_swiglu=True.
            - Oai: the clamped SwiGLU of gpt-oss: g = min(gate, 7), u = clamp(up, -7, 7),
              output = g * sigmoid(1.702 * g) * (u + 1). Not with fuse_swiglu or situ_beta / situ_linear_beta.

        config : Optional[MinimalMatmulConfig], default: None
            Execution configuration in tile units. If omitted, reasonable defaults are selected based on tensor
            sizes and kernel flags.
            Fields (all values are in tiles):
            - M_block_size: Number of output tiles along M per block.
            - K_block_size: Number of K tiles per block (inner dimension chunk).
            - N_block_size: Number of output tiles along N per block.
            - subblock_h: Sub-block height (M dimension) used by compute kernel within a block.
            - subblock_w: Sub-block width (N dimension) used by compute kernel within a block.
            - compute_with_storage_grid_size: Core grid (x, y) to run the op on.

            Required invariants:
            - All block/subblock sizes must be > 0.
            - M_block_size % subblock_h == 0.
            - N_block_size % subblock_w == 0.
            - Grid size must be within the device grid; typically at least 2x2 is recommended.
            - Internally, K is rounded up to a multiple of K_block_size as needed (zero-padded reads).

            Defaults behavior (when `config` is None):
            - Block sizes and subblock sizes are chosen automatically; subblocks are typically 2x2, and may switch
              to 2x4 or 4x2 depending on aspect ratio and accumulation mode to balance NOC/dataflow.
            - The core grid defaults to the device compute-with-storage grid.

        multi_device_global_semaphore: std::vector<GlobalSemaphore>,
            A vector of 2 GlobalSemaphores used to synchronize communication between multiple devices during the all
            gather phase of the operation.

        topology (ttnn.Topology): The topology configuration to run the operation in. Valid options are Ring and Linear.

        memory_config : Optional[ttnn.MemoryConfig], default: None
            Memory configuration for the output tensor. If not provided, the output inherits the memory configuration
            of `input_tensor`. The output is produced in TILE layout.

        dtype : Optional[ttnn.DataType], default: None
            Data type of the output tensor. If not provided, the output inherits the data type
            of `input_tensor`.

        compute_kernel_config : Optional[ttnn.operations.core.compute_kernel.DeviceComputeKernelConfig], default: None
            Compute kernel configuration. If omitted, defaults are selected via `init_device_compute_kernel_config`
            (e.g., tt::tt_metal::MathFidelity::HiFi2, fp32 accumulation enabled, packer accumulation enabled).

        persistent_output_buffer : Optional[ttnn.Tensor], default: None
            This is used to store the output of the all gather portion of the op.  This should have the dimensions of
            M x (K x n), where n is the number of devices we are gathering over (the cluster axis dim).  Either this or
            barrier_semaphore needs to be used.

        num_links : int
            Number of links to use for the all-gather operation. Defaults to `1`.

        cluster_axis : Optional[int], default: None
            Provided a MeshTensor, the axis corresponding to MeshDevice to perform the line-all-gather operation on.

        barrier_semaphore: Optional[GlobalSemaphore], default : None
            Used to guarantee correctness of the output of the all gather portion of the operation by ensuring that the
            tensor for the all gather output is ready to be written.  Either this or persistent_output_buffer needs to be
            used.

        force_transpose : Optional[bool], default: true
            Minimal matmul has better performance in transpose when M > N, so the core grid is normally
            oriented by that heuristic. Leaving this true forces transpose regardless of shape, which
            alleviates NOC congestion and satisfies grid-divisibility constraints (e.g. a full 12-wide
            core grid) at the cost of the wrong orientation for M <= N shapes.
            Set it to false to let the (M > N) heuristic pick the orientation -- worth measuring on
            M <= N shapes. Note the non-transposed grid moves the in0 mux cores from the bottom row to
            the right column, so the caller's matmul core grid must leave that column free instead.

        transpose_core_grid : Optional[bool], default: None
            Pins the core-grid orientation: True transposes (M on grid.x), False does not (M on grid.y).
            None keeps the `force_transpose or M > N` rule (on Fabric2D `force_transpose` alone: the M > N
            rule does not apply). Pin it when the same program must serve
            several row counts M: the program cache ignores M, so a pinned orientation keeps one
            cache entry per layer while the rule would re-orient (and rebuild) once M crosses N.

        use_mcast : bool, default: False
            Each input block reaches its whole row or column of the matmul grid in one NoC multicast instead of a
            core-to-core relay. Not supported with FSDP, nor on the transposed grid on Fabric2D.

        gather_in1 : bool, default: False
            Gather in1 instead of in0. `weight_tensor` is then in1, [..., K / n, N], sharded along dim -2 over
            `cluster_axis`, `input_tensor` is the whole [..., M, K], and the op returns input @ gathered(weight),
            [..., M, N]. `persistent_output_buffer` is then the gather buffer, [..., N, K]. Not supported with a bias,
            addcmul, SwiGLU, an activation, chunks, FSDP fusion, use_mcast or the transposed core grid: pass
            `transpose_core_grid=False`.
            `config` is then read with M and N exchanged: `M_block_size` and `subblock_h` count tiles of in1's N,
            `N_block_size` and `subblock_w` tiles of the input's rows M, and the core grid is laid out for an N x M
            product. It needs `subblock_h >= subblock_w` or `subblock_h == 1`.

        transpose_b : bool, default: False
            Only with `gather_in1`: `weight_tensor` holds in1 as its transpose, [..., N, K / n], sharded along its
            last dim, and the op returns input @ gathered(weight)^T.

        num_workers_per_link : Optional[int], default: 1
            The number of worker cores per link to use for the all gather portion of the operation.  More than 1 typically
            alleviates DRAM-bound shapes, as long as there is enough tiles to justify more than 1 worker.  More than 2 workers
            per link begins to have diminished benefits.

        num_buffers_per_channel : Optional[int], default: 1
            The number of buffers per channel for the mux cores used for all gather.

        swiglu_last_chunk : bool, default: False
            The last chunk gets the fused SwiGLU (see fuse_swiglu): its weight columns are a tile-pair-interleaved
            [gate|up] block (models.tt_dit.utils.tensor.prepare_for_fused_swiglu) and its output is half as wide; the
            chunks before it are plain (e.g. QKV and a gated MLP input in one op). Each N core computes an equal share
            of the plain chunks and of the SwiGLU chunk. Needs chunks >= 2 with explicit chunk_sizes, the transposed
            core grid, and a Ring on the 1D fabric without use_mcast. In tiles, the plain chunks' total and the SwiGLU
            chunk must each split evenly over the N cores; N_block_size must be even and divide every plain chunk and
            both per-core shares; an odd SwiGLU block count per core needs a single M block per core. Does not combine
            with fuse_swiglu, fused_activation, addcmul, bias or FSDP.

        Returns
        -------
        std::vector<ttnn.Tensor>
            Output tensor in TILE layout with dtype specified by `dtype` (or same as `input_tensor` if not provided).
            - fuse_swiglu=False: shape [..., M, N].
            - fuse_swiglu=True: shape [..., M, N/2] (SwiGLU halves the output width).

        Shape Semantics
        ----------------
        - input_tensor: [..., M, K]
        - weight_tensor: [..., K, N]
        - bias_tensor (optional): [..., N] (row-broadcast)
        - addcmul_input_tensor1: [..., M, N] (full output shape)
        - addcmul_input_tensor2: [1, ..., 1, N] (every upper dim 1, broadcast over the rows) or [..., M, N] (full)
        - output: [..., M, N] normally; [..., M, N/2] when fuse_swiglu=True
        Note: All leading dims (dims < -2) are required to be 1 (no batching). Tensors are read/written in tile units;
        if logical sizes are not tile-aligned, padding is handled internally (reads fill zeros; writes skip outside
        logical bounds).

        Limitations & Requirements
        --------------------------
        - All tensors must be on the same device and allocated in device buffers.
        - All tensors must be in TILE layout (sharded tensors must be tile-aligned at shard boundaries).
        - Supported dtypes for inputs: BF16, BF8_B, BF4_B, FLOAT32. Bias (if present)
          must be one of the supported dtypes. The dtype of the output can be specified via the `dtype` parameter,
          otherwise it defaults to the dtype of `input_tensor`.
        - The only transpose flag is `transpose_b`, with `gather_in1`; otherwise provide `weight_tensor` with logical
          shape [..., K, N].
        - Weight and bias must have 1 in all leading dimensions (dims < -2). Activation may have arbitrary
          upper dimensions; these are broadcast across rows (internally folded into M for execution).
        - Performance and memory footprint are sensitive to block sizes and subblock shapes. Providing non-sensible
          values in `config` may degrade performance. Defaults are generally a good starting point.

        Notes on Implementation
        -----------------------
        - Data movement reads A in MxK blocks and B in KxN blocks in row-major order with in0 and reuse when
          striding across N blocks; writes are deferred to reduce congestion.
        - K is processed in blocks of size `K_block_size`, with zero-padding as needed when K is not a multiple.
        - If `fused_activation` is provided, it is applied per tile just before packing to the output buffer.

        Example
        -------
        >>> import ttnn
        >>> a = ...  # TILE tensor with shape [M, K], dtype=ttnn.bfloat16, on device
        >>> b = ...  # TILE tensor with shape [K, N], same dtype/device as `a`
        >>> bias = ...  # Optional TILE tensor with shape [N]
        >>> y = ttnn.experimental.all_gather_minimal_matmul_async(
        ...     input_tensor=a,
        ...     weight_tensor=b,
        ...     bias_tensor=bias,
        ...     fused_activation=(ttnn.UnaryOpType.GELU, False),
        ...     config=ttnn.MinimalMatmulConfig(
        ...         M_block_size=8,
        ...         K_block_size=8,
        ...         N_block_size=8,
        ...         subblock_h=2,
        ...         subblock_w=2,
        ...         compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        ...     ),
        ... )
        >>> y.shape  # [M, N]
        )doc",
        ttnn::overload_t{
            &all_gather_minimal_matmul_async,
            nb::arg("input_tensor"),
            nb::arg("weight_tensor"),
            nb::kw_only(),
            nb::arg("bias_tensor") = nb::none(),
            nb::arg("scalar") = nb::none(),
            nb::arg("addcmul_input_tensor1") = nb::none(),
            nb::arg("addcmul_input_tensor2") = nb::none(),
            nb::arg("fused_activation") = nb::none(),
            nb::arg("config") = nb::none(),
            nb::arg("multi_device_global_semaphore"),
            nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
            nb::arg("memory_config") = nb::none(),
            nb::arg("dtype") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("persistent_output_buffer") = nb::none(),
            nb::arg("num_links") = 1,
            nb::arg("cluster_axis") = nb::none(),
            nb::arg("barrier_semaphore") = nb::none(),
            nb::arg("force_transpose") = true,
            nb::arg("num_workers_per_link") = 1,
            nb::arg("num_buffers_per_channel") = 1,
            nb::arg("chunks") = 1,
            nb::arg("dim") = -1,
            nb::arg("fsdp_cluster_axis") = nb::none(),
            nb::arg("fsdp_multi_device_global_semaphore") = std::vector<GlobalSemaphore>{},
            nb::arg("persistent_weight_buffer") = nb::none(),
            nb::arg("fsdp_topology") = nb::none(),
            nb::arg("fuse_swiglu") = false,
            nb::arg("chunk_sizes") = std::vector<uint32_t>{},
            nb::arg("transpose_core_grid") = nb::none(),
            nb::arg("use_mcast") = false,
            nb::arg("gather_in1") = false,
            nb::arg("transpose_b") = false,
            nb::arg("swiglu_last_chunk") = false,
            nb::arg("situ_beta") = nb::none(),
            nb::arg("situ_linear_beta") = nb::none(),
            nb::arg("swiglu_mode") = ttnn::experimental::prim::SwigluMode::Off});
}

}  // namespace ttnn::operations::experimental::ccl
