// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>
#include <vector>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

// ============================================================
// 1. Ct2Swiglu (also serves Ct2GluMask via is_glu + lengths)
// ============================================================
struct Ct2SwigluParams {
    bool fused_gu{false};
    bool out_bfp8{false};
    bool in_place{false};
    bool mul_only{false};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2SwigluInputs {
    Tensor g_raw;
    Tensor u;
    std::optional<Tensor> bias_g;
    std::optional<Tensor> bias_u;
};

struct Ct2SwigluProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        tt::tt_metal::KernelHandle compute_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
        std::vector<uint32_t> bank_offsets;
        bool direct_l1{false};
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2SwigluParams& op_attrs, const Ct2SwigluInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2SwigluParams& op_attrs,
        const Ct2SwigluInputs& tensor_args,
        Tensor& output);
};

struct Ct2SwigluDeviceOperation {
    using operation_attributes_t = Ct2SwigluParams;
    using tensor_args_t = Ct2SwigluInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SwigluProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 2. Ct2GluMask: sigmoid(b_raw) * a masked by L3[b]
// ============================================================
struct Ct2GluMaskParams {
    uint32_t batch_size{};
    uint32_t seq_len{};
    uint32_t len_offset{};
    bool fused_ab{false};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2GluMaskInputs {
    Tensor a;
    Tensor b_raw;
    Tensor lengths;
};

struct Ct2GluMaskProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2GluMaskParams& op_attrs, const Ct2GluMaskInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2GluMaskParams& op_attrs,
        const Ct2GluMaskInputs& tensor_args,
        Tensor& output);
};

struct Ct2GluMaskDeviceOperation {
    using operation_attributes_t = Ct2GluMaskParams;
    using tensor_args_t = Ct2GluMaskInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2GluMaskProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 3. Ct2AddRmsNorm: x += delta (in-place), returns rms_norm(x, weight, eps)
// ============================================================
struct Ct2AddRmsNormParams {
    float eps{1e-6f};
    bool out_bfp8{false};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2AddRmsNormInputs {
    Tensor x;
    Tensor delta;
    Tensor weight;
};

struct Ct2AddRmsNormProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2AddRmsNormParams& op_attrs, const Ct2AddRmsNormInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2AddRmsNormParams& op_attrs,
        const Ct2AddRmsNormInputs& tensor_args,
        Tensor& output);
};

struct Ct2AddRmsNormDeviceOperation {
    using operation_attributes_t = Ct2AddRmsNormParams;
    using tensor_args_t = Ct2AddRmsNormInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2AddRmsNormProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 4. Ct2SubDw1: fused m1 + dw1 (3x3 s=2, groups=256, W2=32->W3=16) + m2
// ============================================================
struct Ct2SubDw1Params {
    uint32_t batch_size{};
    uint32_t input_height{};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2SubDw1Inputs {
    Tensor input;
    Tensor lengths;
    Tensor w_packed;
    Tensor e_sel;
    Tensor pw1_w;
    Tensor pw1_b;
};

struct Ct2SubDw1ProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2SubDw1Params& op_attrs, const Ct2SubDw1Inputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2SubDw1Params& op_attrs,
        const Ct2SubDw1Inputs& tensor_args,
        Tensor& output);
};

struct Ct2SubDw1DeviceOperation {
    using operation_attributes_t = Ct2SubDw1Params;
    using tensor_args_t = Ct2SubDw1Inputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SubDw1ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 5. Ct2ScatterKv: in-place batched KV cache scatter [B_enc,H,Ts,D] -> [B_dec,H,Td,D]
// ============================================================
struct Ct2ScatterKvParams {};

struct Ct2ScatterKvInputs {
    Tensor src;
    Tensor dst;
    Tensor slots;
};

struct Ct2ScatterKvProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2ScatterKvParams& op_attrs, const Ct2ScatterKvInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2ScatterKvParams& op_attrs,
        const Ct2ScatterKvInputs& tensor_args,
        Tensor& output);
};

struct Ct2ScatterKvDeviceOperation {
    using operation_attributes_t = Ct2ScatterKvParams;
    using tensor_args_t = Ct2ScatterKvInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2ScatterKvProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 6. Ct2QkvNormRope: fused QKV head split + QK-RMSNorm + Llama RoPE
// ============================================================
struct Ct2QkvNormRopeParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    uint32_t seq_len{};
    float eps{1e-6f};
    bool out_bfp8{false};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2QkvNormRopeInputs {
    Tensor qkv;
    Tensor qn_w;
    Tensor kn_w;
    Tensor cos;
    Tensor sin;
    Tensor trans_mat;
};

struct Ct2QkvNormRopeProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2QkvNormRopeParams& op_attrs,
        const Ct2QkvNormRopeInputs& tensor_args,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2QkvNormRopeParams& op_attrs,
        const Ct2QkvNormRopeInputs& tensor_args,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
};

struct Ct2QkvNormRopeDeviceOperation {
    using operation_attributes_t = Ct2QkvNormRopeParams;
    using tensor_args_t = Ct2QkvNormRopeInputs;
    using spec_return_value_t = std::tuple<TensorSpec, TensorSpec, TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor, Tensor>;
    using program_factory_t = std::variant<Ct2QkvNormRopeProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 7. Ct2DecQkv: fused decode QKV split + QK-RMSNorm + RoPE + transpose + HEIGHT_SHARDED
// ============================================================
struct Ct2DecQkvParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    uint32_t num_kv_heads{};
    bool use_rope{true};
    float eps{1e-6f};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2DecQkvInputs {
    Tensor qkv;
    Tensor qn_w;
    Tensor kn_w;
    Tensor cos;
    Tensor sin;
    Tensor trans_mat;
    std::optional<Tensor> self_k_cache;
    std::optional<Tensor> self_v_cache;
    std::optional<Tensor> cur_pos;
};

struct Ct2DecQkvProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        std::optional<tt::tt_metal::KernelHandle> writer_kernel_id{};
        tt::tt_metal::CBHandle cb_q_out_handle{};
        std::optional<tt::tt_metal::CBHandle> cb_k_out_handle{};
        std::optional<tt::tt_metal::CBHandle> cb_v_out_handle{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecQkvParams& op_attrs,
        const Ct2DecQkvInputs& tensor_args,
        std::vector<Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2DecQkvParams& op_attrs,
        const Ct2DecQkvInputs& tensor_args,
        std::vector<Tensor>& outputs);
};

struct Ct2DecQkvDeviceOperation {
    using operation_attributes_t = Ct2DecQkvParams;
    using tensor_args_t = Ct2DecQkvInputs;
    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<Ct2DecQkvProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 8. Ct2DecConcat: fused decode transpose(1,2) + nlp_concat_heads
// ============================================================
struct Ct2DecConcatParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2DecConcatInputs {
    Tensor attn;
};

struct Ct2DecConcatProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecConcatParams& op_attrs,
        const Ct2DecConcatInputs& tensor_args,
        Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2DecConcatParams& op_attrs,
        const Ct2DecConcatInputs& tensor_args,
        Tensor& output);
};

struct Ct2DecConcatDeviceOperation {
    using operation_attributes_t = Ct2DecConcatParams;
    using tensor_args_t = Ct2DecConcatInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DecConcatProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 9. Ct2CrossKvNormScatter: fused cross-KV head split + K-RMSNorm + BFP8 pack + KV cache scatter
// ============================================================
struct Ct2CrossKvNormScatterParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    uint32_t seq_len{};
    float eps{1e-6f};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2CrossKvNormScatterInputs {
    Tensor kv;
    Tensor k_norm_w;
    Tensor slots;
    Tensor cross_k_cache;
    Tensor cross_v_cache;
};

struct Ct2CrossKvNormScatterProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2CrossKvNormScatterParams& op_attrs,
        const Ct2CrossKvNormScatterInputs& tensor_args,
        std::tuple<Tensor, Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2CrossKvNormScatterParams& op_attrs,
        const Ct2CrossKvNormScatterInputs& tensor_args,
        std::tuple<Tensor, Tensor>& outputs);
};

struct Ct2CrossKvNormScatterDeviceOperation {
    using operation_attributes_t = Ct2CrossKvNormScatterParams;
    using tensor_args_t = Ct2CrossKvNormScatterInputs;
    using spec_return_value_t = std::tuple<TensorSpec, TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;
    using program_factory_t = std::variant<Ct2CrossKvNormScatterProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 10. Ct2ArgmaxFeedback: dual-RISC multicore argmax + in-place toks_out / cur_pos / rope_idx update
// ============================================================
struct Ct2ArgmaxFeedbackParams {
    uint32_t batch_size{};
    bool update_pos{true};
    bool use_row_indices{false};
};

struct Ct2ArgmaxFeedbackInputs {
    Tensor logits;
    Tensor toks_out;
    Tensor cur_pos;
    Tensor rope_idx;
    Tensor row_indices;
};

struct Ct2ArgmaxFeedbackProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2ArgmaxFeedbackParams& op_attrs,
        const Ct2ArgmaxFeedbackInputs& tensor_args,
        Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2ArgmaxFeedbackParams& op_attrs,
        const Ct2ArgmaxFeedbackInputs& tensor_args,
        Tensor& output);
};

struct Ct2ArgmaxFeedbackDeviceOperation {
    using operation_attributes_t = Ct2ArgmaxFeedbackParams;
    using tensor_args_t = Ct2ArgmaxFeedbackInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2ArgmaxFeedbackProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 11. Ct2EncConcat: dual-RISC pure-dataflow head concatenation [B,H,T,hd] -> [1,1,B*T,H*hd]
// ============================================================
struct Ct2EncConcatParams {
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2EncConcatInputs {
    Tensor attn;
};

struct Ct2EncConcatProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle brisc_kernel_id{};
        tt::tt_metal::KernelHandle ncrisc_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2EncConcatParams& op_attrs, const Ct2EncConcatInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2EncConcatParams& op_attrs,
        const Ct2EncConcatInputs& tensor_args,
        Tensor& output);
};

struct Ct2EncConcatDeviceOperation {
    using operation_attributes_t = Ct2EncConcatParams;
    using tensor_args_t = Ct2EncConcatInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2EncConcatProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 12. Ct2BuildEncMasks: dual-RISC pure-dataflow encoder mask builder from sub_lengths_dev
// ============================================================
struct Ct2BuildEncMasksParams {
    uint32_t batch_size{};
    uint32_t seq_len{};
    uint32_t len_offset{};
};

struct Ct2BuildEncMasksInputs {
    Tensor lengths;
    Tensor row_mask;
    Tensor attn_mask_small;
};

struct Ct2BuildEncMasksProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle brisc_kernel_id{};
        tt::tt_metal::KernelHandle ncrisc_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2BuildEncMasksParams& op_attrs, const Ct2BuildEncMasksInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2BuildEncMasksParams& op_attrs,
        const Ct2BuildEncMasksInputs& tensor_args,
        Tensor& output);
};

struct Ct2BuildEncMasksDeviceOperation {
    using operation_attributes_t = Ct2BuildEncMasksParams;
    using tensor_args_t = Ct2BuildEncMasksInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2BuildEncMasksProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 13. Ct2PfQkv: fused decoder prompt-prefill QKV split + QK-RMSNorm + RoPE + KV cache scatter
// ============================================================
struct Ct2PfQkvParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    uint32_t num_kv_heads{};
    bool use_rope{true};
    float eps{1e-6f};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2PfQkvInputs {
    Tensor qkv;
    Tensor qn_w;
    Tensor kn_w;
    Tensor cos;
    Tensor sin;
    Tensor trans_mat;
    std::optional<Tensor> slots;
    std::optional<Tensor> self_k_cache;
    std::optional<Tensor> self_v_cache;
};

struct Ct2PfQkvProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2PfQkvParams& op_attrs, const Ct2PfQkvInputs& tensor_args, std::vector<Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2PfQkvParams& op_attrs,
        const Ct2PfQkvInputs& tensor_args,
        std::vector<Tensor>& outputs);
};

struct Ct2PfQkvDeviceOperation {
    using operation_attributes_t = Ct2PfQkvParams;
    using tensor_args_t = Ct2PfQkvInputs;
    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<Ct2PfQkvProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// ============================================================
// 14. Ct2SdpaDecode: Dual-RISC (NoC 0 K + NoC 1 V) Flash-Decoding SDPA for B=110/220
// ============================================================
struct Ct2SdpaDecodeParams {
    uint32_t batch_size{};
    uint32_t num_heads{};
    uint32_t num_kv_heads{};
    float scale{1.0f};
    uint32_t k_chunk_size{128};
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2SdpaDecodeInputs {
    Tensor q;
    Tensor k_cache;
    Tensor v_cache;
    Tensor cur_pos;
};

struct Ct2SdpaDecodeProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id{};
        tt::tt_metal::KernelHandle writer_kernel_id{};
        tt::tt_metal::CBHandle cb_q_in_handle{};
        std::vector<tt::tt_metal::CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2SdpaDecodeParams& op_attrs, const Ct2SdpaDecodeInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2SdpaDecodeParams& op_attrs,
        const Ct2SdpaDecodeInputs& tensor_args,
        Tensor& output);
};

struct Ct2SdpaDecodeDeviceOperation {
    using operation_attributes_t = Ct2SdpaDecodeParams;
    using tensor_args_t = Ct2SdpaDecodeInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SdpaDecodeProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_swiglu(
    const Tensor& g_raw,
    const Tensor& u,
    bool fused_gu,
    bool out_bfp8,
    bool in_place,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& bias_g = std::nullopt,
    const std::optional<Tensor>& bias_u = std::nullopt,
    bool mul_only = false);

Tensor ct2_glu_mask(
    const Tensor& a,
    const Tensor& b_raw,
    const Tensor& lengths,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset,
    bool fused_ab,
    const tt::tt_metal::MemoryConfig& output_mem_config);

Tensor ct2_add_rms_norm(
    const Tensor& x,
    const Tensor& delta,
    const Tensor& weight,
    float eps,
    bool out_bfp8,
    const tt::tt_metal::MemoryConfig& output_mem_config);

Tensor ct2_sub_dw1(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w_packed,
    const Tensor& e_sel,
    const Tensor& pw1_w,
    const Tensor& pw1_b,
    uint32_t batch_size,
    uint32_t input_height,
    const tt::tt_metal::MemoryConfig& output_mem_config);

Tensor ct2_scatter_kv(const Tensor& src, const Tensor& dst, const Tensor& slots);

std::tuple<Tensor, Tensor, Tensor> ct2_qkv_norm_rope(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    bool out_bfp8,
    const tt::tt_metal::MemoryConfig& output_mem_config);

std::vector<Tensor> ct2_dec_qkv_norm_rope_shard(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& self_k_cache = std::nullopt,
    const std::optional<Tensor>& self_v_cache = std::nullopt,
    const std::optional<Tensor>& cur_pos = std::nullopt);

Tensor ct2_dec_concat_heads(
    const Tensor& attn,
    uint32_t batch_size,
    uint32_t num_heads,
    const tt::tt_metal::MemoryConfig& output_mem_config);

std::tuple<Tensor, Tensor> ct2_cross_kv_norm_scatter(
    const Tensor& kv,
    const Tensor& k_norm_w,
    const Tensor& slots,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config);

Tensor ct2_argmax_feedback(
    const Tensor& logits,
    const Tensor& toks_out,
    const Tensor& cur_pos,
    const Tensor& rope_idx,
    const Tensor& row_indices,
    uint32_t batch_size,
    bool update_pos,
    bool use_row_indices);

Tensor ct2_enc_concat_heads(
    const Tensor& attn,
    const tt::tt_metal::MemoryConfig& output_mem_config);

Tensor ct2_build_enc_masks(
    const Tensor& lengths,
    const Tensor& row_mask,
    const Tensor& attn_mask_small,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset);

std::vector<Tensor> ct2_pf_qkv_norm_rope_scatter(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& slots = std::nullopt,
    const std::optional<Tensor>& self_k_cache = std::nullopt,
    const std::optional<Tensor>& self_v_cache = std::nullopt);

Tensor ct2_sdpa_decode(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& cur_pos,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float scale,
    uint32_t k_chunk_size,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
