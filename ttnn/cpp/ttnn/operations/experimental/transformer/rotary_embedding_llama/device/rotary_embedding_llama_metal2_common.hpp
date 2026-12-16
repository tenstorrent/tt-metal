// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>

#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/scratchpad_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

// Shared Metal 2.0 named-resource vocabulary for the three rotary_embedding_llama program
// factories. Hoisted into a header (with inline linkage) because ttnn enables unity builds:
// the factory .cpp files concatenate into one TU, and per-.cpp anonymous-namespace constants
// of the same name would collide. The three factories also share kernel sources (writer and
// compute/rotary_embedding_llama.cpp across factories 1 & 2), so their DFB / tensor accessor
// names must be defined once and reused.

namespace ttnn::experimental::prim::rope_metal2 {

using tt::tt_metal::DFBSpecName;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ScratchpadSpecName;
using tt::tt_metal::TensorParamName;

// TT_ROPE_KC1=1 (default off): the prefill readers / writer of RELOAD_IMPL == 1 walk sequence tiles outer and heads
// inner (the ROPE_KC1 define), so a sequence tile's cos / sin rows come from DRAM once, for its first head; later heads
// copy them from the previous row's CB slot in L1. Same tiles into the same compute: the output is bit-identical.
inline bool rope_kc1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TT_ROPE_KC1");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// Kernels
inline const KernelSpecName READER{"reader"};
inline const KernelSpecName WRITER{"writer"};
inline const KernelSpecName COMPUTE{"compute"};

// Dataflow buffers (one per legacy CB index)
inline const DFBSpecName INPUT_DFB{"input"};                    // c_0
inline const DFBSpecName COS_DFB{"cos"};                        // c_1
inline const DFBSpecName SIN_DFB{"sin"};                        // c_2
inline const DFBSpecName TRANS_MAT_DFB{"trans_mat"};            // c_3
inline const DFBSpecName ROTATED_INTERM_DFB{"rotated_interm"};  // c_24
inline const DFBSpecName COS_INTERM_DFB{"cos_interm"};          // c_25
inline const DFBSpecName SIN_INTERM_DFB{"sin_interm"};          // c_26
inline const DFBSpecName OUT_DFB{"out"};                        // c_16

// Scratchpads. The writer's zero-fill staging region (legacy c_27) was ported as a self-looped
// DFB (the writer bound both PRODUCER and CONSUMER); Gen2 rejects DM self-loop DFBs, so it is a
// Scratchpad (per ai/post_port/semantic/dm_self_loop_dfbs.md) — a plain node-local L1 region with
// no FIFO semantics, which is all the kernel ever used it as.
inline const ScratchpadSpecName ZERO_SCRATCH{"zero"};  // c_27

// Retained for deepseek_prefill/rotary_embedding_indexed, which shares this vocabulary and still
// binds a self-looped zero DFB (its Gen2 uplift is tracked separately). Not used by the three
// rotary_embedding_llama factories.
inline const DFBSpecName ZERO_DFB{"zero"};  // c_27

// Tensor parameters
inline const TensorParamName INPUT_PARAM{"input"};
inline const TensorParamName COS_PARAM{"cos"};
inline const TensorParamName SIN_PARAM{"sin"};
inline const TensorParamName TRANS_MAT_PARAM{"trans_mat"};
inline const TensorParamName OUTPUT_PARAM{"output"};

// Runtime args of the two prefill factories' reader and writer kernels: each core's (batch, sequence tile, head)
// ranges. The compute kernel only counts heads, so it takes n_heads instead of the head range (the same contract
// rotary_embedding_indexed uses for this compute source).
inline const tt::tt_metal::Group<std::string> kPrefillRangeArgNames{
    "batch_start", "batch_end", "seq_t_start", "seq_t_end", "head_start", "head_end"};
inline const tt::tt_metal::Group<std::string> kPrefillComputeArgNames{
    "batch_start", "batch_end", "seq_t_start", "seq_t_end", "n_heads"};

// Kernel source paths. Defined once here (uniquely named, inline) rather than in each factory's
// anonymous namespace: under unity builds the factory .cpp files can share a translation unit, where
// duplicate anon-namespace names collide. The writer and prefill compute source are shared by
// factories 1 & 2.
inline const std::filesystem::path kReaderInterleavedSource{
    "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/device/kernels/dataflow/"
    "reader_rotary_embedding_llama_interleaved_start_id.cpp"};
inline const std::filesystem::path kReaderPrefillShardedSource{
    "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/device/kernels/dataflow/"
    "reader_rotary_embedding_llama_prefill_sharded.cpp"};
inline const std::filesystem::path kWriterSource{
    "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/device/kernels/dataflow/"
    "writer_rotary_embedding_llama_interleaved_start_id.cpp"};
inline const std::filesystem::path kComputeSource{
    "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/device/kernels/compute/"
    "rotary_embedding_llama.cpp"};
inline const std::filesystem::path kComputeShardedSource{
    "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/device/kernels/compute/"
    "rotary_embedding_llama_sharded.cpp"};

}  // namespace ttnn::experimental::prim::rope_metal2
