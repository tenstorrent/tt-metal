// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernels and argument slots of the aten_mm kernels; the host and the kernels index through these
// names. Addresses that are the same on every core (A / B / bias on the reader, OUT / A on the writer) are common
// runtime args; everything else stays per core in the Python's order.
namespace aten_mm_args {

// The generic op's ids, unchanged (5 was op_design's cb_partial_handoff, never allocated).
namespace cb {
constexpr uint32_t A_CHUNK = 0;
constexpr uint32_t B_CHUNK = 1;
constexpr uint32_t PARTIAL_ACC = 2;
constexpr uint32_t OUT_BLOCK = 3;
constexpr uint32_t A_STORED = 4;  // alias of A_CHUNK (bf16 transpose_a)
constexpr uint32_t PARTIAL_GATHER = 6;
constexpr uint32_t A_TOKEN = 7;
constexpr uint32_t SPLAT_WORDS = 8;
constexpr uint32_t BIAS = 9;
constexpr uint32_t A_LANDED = 10;
constexpr uint32_t RESIDUAL = 11;    // the epilogue's residual tiles (the writer reads them, compute adds them)
constexpr uint32_t LAST = RESIDUAL;  // highest id, checked against hal::get_num_dataflow_buffers()
// cb::RESIDUAL's ring: this many epilogue chunks, each in a slot of EPI_CHUNK_TILES pages (a chunk may hold fewer).
constexpr uint32_t RESIDUAL_SLOTS = 4;
}  // namespace cb

// Kernel order in the ProgramDescriptor (= handle in the cached Program).
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Named-CT-arg prefixes of the multicast channels (channel s > 0: "<prefix>_s<s>").
constexpr const char* A_MCAST_PREFIX = "a_mcast";    // writer
constexpr const char* B_MCAST_PREFIX = "b_mcast";    // reader (resident panel) or writer (the K-streamed ring)
constexpr const char* A_STREAM_PREFIX = "a_stream";  // reader

// ---- Reader (NCRISC) ----
// Compile-time: fixed head, then TensorAccessorArgs(a), (b), then reader_bias_ct, TensorAccessorArgs(bias or b), then
// reader_tail_ct.
namespace reader_ct {
enum : uint32_t {
    BM,
    BN,
    NUM_BLOCKS_M,
    NUM_BLOCKS_N,
    GROUP_M_TILES,
    TENSOR_N_TILES,
    TENSOR_K_TILES,
    K_CHUNK_TILES,
    A_BATCH_STRIDE_TILES,
    B_BATCH_STRIDE_TILES,
    TRANSPOSE_B,
    CB_A_IN,
    CB_B_CHUNK,
    K_PAD_VALID,
    A_FROM_WRITER,
    TRANSPOSE_A,
    M_TILES_PER_IMAGE,
    NUM_K_SLICES,
    CB_PARTIAL_GATHER,
    SEM_PARTIAL_GATHER,
    B_COLUMN_MAJOR_ISSUE,
    B_NOC1_PERIOD,
    COUNT  // TensorAccessorArgs(a) starts here
};
}  // namespace reader_ct
namespace reader_bias_ct {  // relative to the slot after TensorAccessorArgs(b)
enum : uint32_t { HAS_BIAS, CB_BIAS, COUNT };
}  // namespace reader_bias_ct
namespace reader_tail_ct {  // relative to the slot after the bias accessor args
enum : uint32_t {
    B_MCAST_SLICES,
    A_READ_SLICES,
    CB_A_LANDED,
    A_SLICE_UNIT_ROWS,
    A_READ_AHEAD,
    A_READ_SPLIT,
    A_READ_AFTER_B,
    A_STREAM_DEPTH,
    A_STREAM_SLICE_ROWS,
    A_STREAM_AHEAD,
    B_STREAM_DEPTH,
    A_TRIM_ROWS,          // 1..31: every A tile holds only rows [0, A_TRIM_ROWS) (M <= 32 per image); 0: whole tiles
    A_TRIM_ZERO_TILES,    // cb_a_in's pages, zeroed once at the start when A is trimmed
    PIPE_DEPTH,           // pipelined 1D window stream: windows on the wire ahead (rings of PIPE_DEPTH + 1); 0: off
    B_STRIDE_BANKS,       // bank-strided B columns (Plan::b_stride_banks): the DRAM bank count; 0: contiguous n-blocks
    BLOCK_RUN,            // K-streamed map's block rectangle: a core's blocks per block-row (num_blocks_n apart)
    KSTREAM_B_ON_WRITER,  // K-streamed map with its B ring on the writer (NoC1): this reader streams A only
    COUNT
};
}  // namespace reader_tail_ct
namespace reader_common {
enum : uint32_t {
    A_ADDR,
    B_ADDR,
    BIAS_ADDR,  // Buffer* (0 without a bias)
    COUNT
};
}  // namespace reader_common
namespace reader_rt {  // per core
enum : uint32_t {
    BLOCK_START,
    NUM_BLOCKS,
    K_TILE_BEGIN,
    K_TILE_END,
    NUM_K_CHUNKS,
    LAST_K_CHUNK_TILES,
    K_SLICE_ROLE,
    B_ISSUE_ROTATION,
    NUM_CHILDREN,
    B_NOC1_SHARE,
    B_NOC1_PHASE,
    K_ROTATION,
    ROW_BEGIN,
    ROW_END,
    A_INJECTOR,
    COUNT  // multicast channels' args follow (Mcast::attach)
};
}  // namespace reader_rt

// ---- Writer (BRISC) ----
// Compile-time: fixed head, then TensorAccessorArgs(out), (a), then writer_tail_ct.
namespace writer_ct {
enum : uint32_t {
    BM,
    BN,
    NUM_BLOCKS_M,
    NUM_BLOCKS_N,
    GROUP_M_TILES,
    TENSOR_N_TILES,
    C_BATCH_STRIDE_TILES,
    CB_OUT_BLOCK,
    TENSOR_K_TILES,
    K_CHUNK_TILES,
    A_BATCH_STRIDE_TILES,
    CB_A_CHUNK,
    K_PAD_VALID,
    TRANSPOSE_A,
    M_TILES_PER_IMAGE,
    CB_PARTIAL,  // peer partial: cb::PARTIAL_ACC (bf16) or cb::OUT_BLOCK (fp32)
    NUM_K_SLICES,
    CB_PARTIAL_GATHER,
    SEM_PARTIAL_GATHER,
    A_MCAST_SLICES,
    TRANSPOSE_A_SLICE,
    CB_A_STORED,
    CB_A_TOKEN,
    COUNT  // TensorAccessorArgs(out) starts here
};
}  // namespace writer_ct
namespace writer_tail_ct {  // relative to the slot after TensorAccessorArgs(a)
enum : uint32_t {
    A_MULTI_INJECTOR,
    A_ISSUE_STAGGER,
    A_READ_SPLIT,
    CB_A_LANDED,
    A_SLICE_UNIT_ROWS,
    A_READ_AHEAD,
    EARLY_DRAIN,
    OUT_STRIDE_BANKS,  // bank-strided B columns: block column c is output column r + S * (q0 + c) (S this; 0: n0 + c)
    BLOCK_RUN,         // as the reader's
    B_STREAM_DEPTH,    // K-streamed map: the B ring's slots, run by this kernel on NoC1 (0: no B ring here)
    CB_B_CHUNK,
    TRANSPOSE_B,
    HAS_RESIDUAL,  // the epilogue's residual: this kernel reads its tiles, chunk by chunk, in compute's order
    CB_RESIDUAL,
    RES_RG_ROWS,           // a chunk's tile rows (the compute's out_subblock_h)
    EPI_CHUNK_TILES,       // as compute's
    LAST_WINDOW_EPILOGUE,  // as compute's: a block's residual is consumed during its last K window
    COUNT                  // TensorAccessorArgs(b), then TensorAccessorArgs(residual or the output) follow
};
}  // namespace writer_tail_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, A_ADDR, B_ADDR, RESIDUAL_ADDR, COUNT };
}  // namespace writer_common
namespace writer_rt {  // per core
enum : uint32_t {
    BLOCK_START,
    NUM_BLOCKS,
    K_TILE_BEGIN,
    K_TILE_END,
    NUM_K_CHUNKS,
    LAST_K_CHUNK_TILES,
    K_SLICE_ROLE,
    ROOT_X,
    ROOT_Y,
    GATHER_SLOT,
    ROW_BEGIN,
    ROW_END,
    ROW_SLABS,
    COUNT  // multicast channels' args follow
};
}  // namespace writer_rt

// ---- Compute, bfloat16 (aten_mm_compute.cpp) ----
namespace compute_ct {
enum : uint32_t {
    IN0_NUM_SUBBLOCKS,
    IN1_NUM_SUBBLOCKS,
    OUT_SUBBLOCK_H,
    OUT_SUBBLOCK_W,
    K_CHUNK_TILES,
    TRANSPOSE_B,
    CB_A_CHUNK,
    CB_B_CHUNK,
    CB_PARTIAL_ACC,
    CB_OUT_BLOCK,
    TRANSPOSE_A_WINDOW,
    CB_A_STORED,
    NUM_K_SLICES,
    CB_PARTIAL_GATHER,
    TRANSPOSE_A_SLICE,
    A_MCAST_SLICES,
    CB_A_TOKEN,
    HAS_BIAS,
    CB_BIAS,
    BIAS_EXACT,
    A_SLICE_UNIT_ROWS,
    A_STREAM_SLICE_ROWS,
    ACTIVATION,    // the output's activation (AtenMmActivation): 0 none, 1 gelu, 2 gelu (tanh form), 3 silu, 4 relu
    HAS_RESIDUAL,  // the epilogue's residual: added to the product (+ bias) before the activation
    CB_RESIDUAL,
    EPI_CHUNK_TILES,  // DEST tiles an epilogue chunk holds (out_subblock_h rows x up to this / out_subblock_h columns)
    // K-major blocks: the last K window packs the output (kmajor_last_window_block)
    LAST_WINDOW_EPILOGUE,
    COUNT
};
}  // namespace compute_ct

// ---- Compute, float32 (aten_mm_compute_fp32.cpp) ----
namespace compute_fp32_ct {
enum : uint32_t {
    BM,
    BN,
    K_CHUNK_TILES,
    NUM_K_CHUNKS,
    LAST_K_CHUNK_TILES,
    TRANSPOSE_B,
    CB_A_CHUNK,
    CB_B_CHUNK,
    CB_OUT_BLOCK,
    A_TILE_BYTES,
    TRANSPOSE_A,
    M_TILES_PER_IMAGE,
    M_ROWS_LAST,
    GROUP_M_TILES,
    NUM_BLOCKS_M,
    NUM_BLOCKS_N,
    NUM_K_SLICES,
    CB_PARTIAL_GATHER,
    A_PANEL_RESIDENT,
    TENSOR_K_TILES,
    SPLAT_WORDS,
    CB_SPLAT_WORDS,
    ROW_SLABS,
    HAS_BIAS,
    CB_BIAS,
    COUNT
};
}  // namespace compute_fp32_ct

// Per-core runtime args of both compute kernels.
namespace compute_rt {
enum : uint32_t {
    NUM_BLOCKS,
    NUM_K_CHUNKS,
    LAST_K_CHUNK_TILES,
    K_SLICE_ROLE,
    BLOCK_START,
    NUM_CHILDREN,
    A_INJECTOR,
    K_ROTATION,
    K_TILE_END,
    ROW_BEGIN,
    ROW_END,
    COUNT
};
}  // namespace compute_rt

}  // namespace aten_mm_args
