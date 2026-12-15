// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

// =========================================================================
// Op 1: Ct2Conv0Dw0
// =========================================================================
struct Ct2Conv0Dw0Params {
    bool out_bfp8 = true;
    bool fuse_pw = false;
};

struct Ct2Conv0Dw0Inputs {
    Tensor mel;
    Tensor w0_mat;
    Tensor wd0;
    Tensor bd0;
    Tensor s_kw;
    Tensor l0_lens;
    std::optional<Tensor> wp0;
    std::optional<Tensor> bp0;
};

struct Ct2Conv0Dw0ProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
        tt::tt_metal::CoreRangeSet core_group_1;
        tt::tt_metal::CoreRangeSet core_group_2;
        uint32_t units_g1;
        uint32_t units_g2;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2Conv0Dw0Params& attrs, const Ct2Conv0Dw0Inputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2Conv0Dw0Params& attrs, const Ct2Conv0Dw0Inputs& inputs, Tensor& output);
};

struct Ct2Conv0Dw0DeviceOperation {
    using operation_attributes_t = Ct2Conv0Dw0Params;
    using tensor_args_t = Ct2Conv0Dw0Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2Conv0Dw0ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2Conv0Dw0ProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 2: Ct2SubDw1
// =========================================================================
struct Ct2SubDw1Params {
    uint32_t B = 8;
    uint32_t H1 = 896;
    bool out_bfp8 = true;
    bool fuse_pw = false;
};

struct Ct2SubDw1Inputs {
    Tensor y_in;
    Tensor wd1;
    Tensor bd1;
    Tensor s_kw1;
    Tensor l1_lens;
    std::optional<Tensor> wp1;
    std::optional<Tensor> bp1;
};

struct Ct2SubDw1ProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
        tt::tt_metal::CoreRangeSet core_group_1;
        tt::tt_metal::CoreRangeSet core_group_2;
        uint32_t units_g1;
        uint32_t units_g2;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2SubDw1Params& attrs, const Ct2SubDw1Inputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2SubDw1Params& attrs, const Ct2SubDw1Inputs& inputs, Tensor& output);
};

struct Ct2SubDw1DeviceOperation {
    using operation_attributes_t = Ct2SubDw1Params;
    using tensor_args_t = Ct2SubDw1Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SubDw1ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2SubDw1ProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 3: Ct2DwConv1dK9Silu
// =========================================================================
struct Ct2DwConv1dK9SiluParams {
    uint32_t B = 8;
    uint32_t Tp = 448;
    bool out_bfp8 = true;
};

struct Ct2DwConv1dK9SiluInputs {
    Tensor x_in;
    Tensor w_dw;
    Tensor b_dw;
    Tensor p_shift;
    Tensor t_valids;
};

struct Ct2DwConv1dK9SiluProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
        tt::tt_metal::CoreRangeSet core_group_1;
        tt::tt_metal::CoreRangeSet core_group_2;
        uint32_t units_g1;
        uint32_t units_g2;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DwConv1dK9SiluParams& attrs, const Ct2DwConv1dK9SiluInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2DwConv1dK9SiluParams& attrs,
        const Ct2DwConv1dK9SiluInputs& inputs,
        Tensor& output);
};

struct Ct2DwConv1dK9SiluDeviceOperation {
    using operation_attributes_t = Ct2DwConv1dK9SiluParams;
    using tensor_args_t = Ct2DwConv1dK9SiluInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DwConv1dK9SiluProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DwConv1dK9SiluProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 4: Ct2DecQkvRope (fused QKV split + QK-norm + RoPE + height-shard)
// =========================================================================
struct Ct2DecQkvRopeParams {
    float eps = 1e-6f;
    uint32_t B_dec = 96;
    uint32_t H = 8;
    uint32_t KV = 4;
};

struct Ct2DecQkvRopeInputs {
    Tensor qkv;
    Tensor sqn;
    Tensor skn;
    Tensor cos_tbl;
    Tensor sin_tbl;
    Tensor tm_one;
    Tensor pos_dev;
};

struct Ct2DecQkvRopeProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle compute_id;
        tt::tt_metal::CBHandle cb_out_q;
        tt::tt_metal::CBHandle cb_out_k;
        tt::tt_metal::CBHandle cb_out_v;
        uint32_t B_dec;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecQkvRopeParams& attrs,
        const Ct2DecQkvRopeInputs& inputs,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2DecQkvRopeParams& attrs,
        const Ct2DecQkvRopeInputs& inputs,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
};

struct Ct2DecQkvRopeDeviceOperation {
    using operation_attributes_t = Ct2DecQkvRopeParams;
    using tensor_args_t = Ct2DecQkvRopeInputs;
    using spec_return_value_t =
        std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor, Tensor>;
    using program_factory_t = std::variant<Ct2DecQkvRopeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DecQkvRopeProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 5: Ct2DecQNorm (fused cross-attn Q split + Q-norm + height-shard)
// =========================================================================
struct Ct2DecQNormParams {
    float eps = 1e-6f;
    uint32_t B_dec = 96;
    uint32_t H = 8;
};

struct Ct2DecQNormInputs {
    Tensor cq;
    Tensor cqn;
};

struct Ct2DecQNormProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle compute_id;
        tt::tt_metal::CBHandle cb_out_q;
        uint32_t B_dec;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecQNormParams& attrs, const Ct2DecQNormInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2DecQNormParams& attrs, const Ct2DecQNormInputs& inputs, Tensor& output);
};

struct Ct2DecQNormDeviceOperation {
    using operation_attributes_t = Ct2DecQNormParams;
    using tensor_args_t = Ct2DecQNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DecQNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DecQNormProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 6: Ct2DecConcatHeads (L1 TILE -> L1 TILE head concatenation)
// =========================================================================
struct Ct2DecConcatHeadsParams {
    uint32_t B_dec = 96;
    uint32_t H = 8;
};

struct Ct2DecConcatHeadsInputs {
    Tensor o_in;
};

struct Ct2DecConcatHeadsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecConcatHeadsParams& attrs, const Ct2DecConcatHeadsInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2DecConcatHeadsParams& attrs,
        const Ct2DecConcatHeadsInputs& inputs,
        Tensor& output);
};

struct Ct2DecConcatHeadsDeviceOperation {
    using operation_attributes_t = Ct2DecConcatHeadsParams;
    using tensor_args_t = Ct2DecConcatHeadsInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DecConcatHeadsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DecConcatHeadsProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 7: Ct2ActMul (fused silu(a)*b or a*sigmoid(b) in L1 TILE BF16)
// =========================================================================
struct Ct2ActMulParams {
    uint32_t mode = 0;  // 0: silu(a)*b, 1: a*sigmoid(b)
};

struct Ct2ActMulInputs {
    Tensor a;
    Tensor b;
};

struct Ct2ActMulProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2ActMulParams& attrs, const Ct2ActMulInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2ActMulParams& attrs, const Ct2ActMulInputs& inputs, Tensor& output);
};

struct Ct2ActMulDeviceOperation {
    using operation_attributes_t = Ct2ActMulParams;
    using tensor_args_t = Ct2ActMulInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2ActMulProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2ActMulProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 8: Ct2TileArgmax (multi-core L1 TILE BF16 argmax -> L1 RM UINT32)
// =========================================================================
struct Ct2TileArgmaxParams {
    uint32_t B_dec = 96;
    uint32_t V = 16384;
    uint32_t eos_id = 0xffffffffu;
    uint32_t max_pos = 0xffffffffu;
    bool update_state = false;
};

struct Ct2TileArgmaxInputs {
    Tensor logits;
    std::optional<Tensor> pos_dev = std::nullopt;
    std::optional<Tensor> cpos_dev = std::nullopt;
};

struct Ct2TileArgmaxProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        uint32_t B_dec;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& inputs, Tensor& output);
};

struct Ct2TileArgmaxShardedProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        std::vector<CoreCoord> cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& inputs, Tensor& output);
};

struct Ct2TileArgmaxDeviceOperation {
    using operation_attributes_t = Ct2TileArgmaxParams;
    using tensor_args_t = Ct2TileArgmaxInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2TileArgmaxProgramFactory, Ct2TileArgmaxShardedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t& attrs, const tensor_args_t& in) {
        if (in.logits.is_sharded() &&
            in.logits.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
            attrs.B_dec >= 16 &&
            in.logits.shard_spec().has_value() &&
            in.logits.shard_spec()->grid.num_cores() >= 4) {
            return Ct2TileArgmaxShardedProgramFactory{};
        }
        return Ct2TileArgmaxProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 9: Ct2AddRmsNorm (in-place x += res + RMSNorm -> h_out)
// =========================================================================
struct Ct2AddRmsNormParams {
    float eps = 1e-5f;
    bool out_bfp8 = false;
};

struct Ct2AddRmsNormInputs {
    Tensor x;
    Tensor res;
    Tensor w;
};

struct Ct2AddRmsNormProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2AddRmsNormParams& attrs, const Ct2AddRmsNormInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2AddRmsNormParams& attrs, const Ct2AddRmsNormInputs& inputs, Tensor& output);
};

struct Ct2AddRmsNormDeviceOperation {
    using operation_attributes_t = Ct2AddRmsNormParams;
    using tensor_args_t = Ct2AddRmsNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2AddRmsNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2AddRmsNormProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 10: Ct2EncQkvRope (tile-aligned encoder QKV split + QK-norm + RoPE)
// =========================================================================
struct Ct2EncQkvRopeParams {
    float eps = 1e-5f;
    uint32_t B = 8;
    uint32_t Tp = 448;
    uint32_t H = 12;
    bool out_bfp8 = false;
    bool skip_v = false;
};

struct Ct2EncQkvRopeInputs {
    Tensor qkv;
    Tensor qn;
    Tensor kn;
    Tensor cos;
    Tensor sin;
    Tensor tm_one;
};

struct Ct2EncQkvRopeProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle reader_id_odd;
        tt::tt_metal::KernelHandle writer_id_odd;
        bool has_odd;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2EncQkvRopeParams& attrs,
        const Ct2EncQkvRopeInputs& inputs,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2EncQkvRopeParams& attrs,
        const Ct2EncQkvRopeInputs& inputs,
        std::tuple<Tensor, Tensor, Tensor>& outputs);
};

struct Ct2EncQkvRopeDeviceOperation {
    using operation_attributes_t = Ct2EncQkvRopeParams;
    using tensor_args_t = Ct2EncQkvRopeInputs;
    using spec_return_value_t =
        std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor, Tensor>;
    using program_factory_t = std::variant<Ct2EncQkvRopeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2EncQkvRopeProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 11: Ct2EncCrossKvFill (cross-KV head split + K-norm + BFP8 paged fill)
// =========================================================================
struct Ct2EncCrossKvFillParams {
    float eps = 1e-6f;
    uint32_t B = 8;
    uint32_t Tp = 448;
    uint32_t H = 8;
    bool skip_4d = false;
};

struct Ct2EncCrossKvFillInputs {
    Tensor ck;
    Tensor cv;
    Tensor ckn;
    Tensor cross_k_cache;
    Tensor cross_v_cache;
    Tensor cross_pt;
};

struct Ct2EncCrossKvFillProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2EncCrossKvFillParams& attrs,
        const Ct2EncCrossKvFillInputs& inputs,
        std::tuple<Tensor, Tensor>& outputs);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2EncCrossKvFillParams& attrs,
        const Ct2EncCrossKvFillInputs& inputs,
        std::tuple<Tensor, Tensor>& outputs);
};

struct Ct2EncCrossKvFillDeviceOperation {
    using operation_attributes_t = Ct2EncCrossKvFillParams;
    using tensor_args_t = Ct2EncCrossKvFillInputs;
    using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;
    using program_factory_t = std::variant<Ct2EncCrossKvFillProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2EncCrossKvFillProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 12: Ct2BatchedPagedFillBfp8 (prompt self-KV BF16->BFP8 paged fill)
// =========================================================================
struct Ct2BatchedPagedFillBfp8Params {
    uint32_t B = 8;
    uint32_t KV = 4;
};

struct Ct2BatchedPagedFillBfp8Inputs {
    Tensor pk;
    Tensor pv;
    Tensor self_k_cache;
    Tensor self_v_cache;
    Tensor self_pt;
};

struct Ct2BatchedPagedFillBfp8ProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2BatchedPagedFillBfp8Params& attrs, const Ct2BatchedPagedFillBfp8Inputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached,
        const Ct2BatchedPagedFillBfp8Params& attrs,
        const Ct2BatchedPagedFillBfp8Inputs& inputs,
        Tensor& output);
};

struct Ct2BatchedPagedFillBfp8DeviceOperation {
    using operation_attributes_t = Ct2BatchedPagedFillBfp8Params;
    using tensor_args_t = Ct2BatchedPagedFillBfp8Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2BatchedPagedFillBfp8ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2BatchedPagedFillBfp8ProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 13: Ct2DecQkvCache (fused QKV split + QK-norm + RoPE + BFP8 self-KV update -> q_rot)
// =========================================================================
struct Ct2DecQkvCacheParams {
    float eps = 1e-6f;
    uint32_t B_dec = 110;
    uint32_t H = 8;
    uint32_t KV = 4;
};

struct Ct2DecQkvCacheInputs {
    Tensor qkv;
    Tensor sqn;
    Tensor skn;
    Tensor cos_tbl;
    Tensor sin_tbl;
    Tensor tm_one;
    Tensor pos_dev;
    Tensor self_k_cache;
    Tensor self_v_cache;
    Tensor self_pt;
};

struct Ct2DecQkvCacheProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        tt::tt_metal::CBHandle cb_out_q;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecQkvCacheParams& attrs, const Ct2DecQkvCacheInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2DecQkvCacheParams& attrs, const Ct2DecQkvCacheInputs& inputs, Tensor& output);
};

struct Ct2DecQkvCacheDeviceOperation {
    using operation_attributes_t = Ct2DecQkvCacheParams;
    using tensor_args_t = Ct2DecQkvCacheInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DecQkvCacheProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DecQkvCacheProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 14: Ct2SubReshapeMask (TILE-to-TILE subsampler reshape + tv row mask)
// =========================================================================
struct Ct2SubReshapeMaskParams {
    uint32_t B = 10;
    uint32_t Tp = 448;
};

struct Ct2SubReshapeMaskInputs {
    Tensor y_pw;
    Tensor tv_lens;
};

struct Ct2SubReshapeMaskProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2SubReshapeMaskParams& attrs, const Ct2SubReshapeMaskInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2SubReshapeMaskParams& attrs, const Ct2SubReshapeMaskInputs& inputs, Tensor& output);
};

struct Ct2SubReshapeMaskDeviceOperation {
    using operation_attributes_t = Ct2SubReshapeMaskParams;
    using tensor_args_t = Ct2SubReshapeMaskInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2SubReshapeMaskProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2SubReshapeMaskProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 15: Ct2DecCrossSdpa (dual-NOC single-shot cross-attention + fused head concat)
// =========================================================================
struct Ct2DecCrossSdpaParams {
    float scale = 0.08838834764831845f;
    uint32_t B_dec = 110;
    uint32_t H = 8;
    uint32_t KV = 8;
    bool lofi = false;
    bool fuse_qnorm = false;
    float eps = 1e-6f;
};

struct Ct2DecCrossSdpaInputs {
    Tensor cq_sh;
    Tensor cross_k;
    Tensor cross_v;
    Tensor cross_pt;
    Tensor cpos_dev;
    std::optional<Tensor> cqn_scaled;
};

struct Ct2DecCrossSdpaProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        tt::tt_metal::CBHandle cb_q_in;
        uint32_t num_cores;
        bool fuse_qnorm;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DecCrossSdpaParams& attrs, const Ct2DecCrossSdpaInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2DecCrossSdpaParams& attrs, const Ct2DecCrossSdpaInputs& inputs, Tensor& output);
};

struct Ct2DecCrossSdpaDeviceOperation {
    using operation_attributes_t = Ct2DecCrossSdpaParams;
    using tensor_args_t = Ct2DecCrossSdpaInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2DecCrossSdpaProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2DecCrossSdpaProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 16: Ct2EncSdpaConcat (110-core single-shot encoder SDPA + fused head concat)
// =========================================================================
struct Ct2EncSdpaConcatParams {
    uint32_t B = 10;
    uint32_t Tp = 448;
    uint32_t H = 8;
    bool v_from_qkv = true;
    bool out_bfp8 = false;
    bool fp32_acc = false;
};

struct Ct2EncSdpaConcatInputs {
    Tensor q;
    Tensor k;
    Tensor qkv_or_v;
    Tensor tv_lens;
};

struct Ct2EncSdpaConcatProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2EncSdpaConcatParams& attrs, const Ct2EncSdpaConcatInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2EncSdpaConcatParams& attrs, const Ct2EncSdpaConcatInputs& inputs, Tensor& output);
};

struct Ct2EncSdpaConcatDeviceOperation {
    using operation_attributes_t = Ct2EncSdpaConcatParams;
    using tensor_args_t = Ct2EncSdpaConcatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2EncSdpaConcatProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2EncSdpaConcatProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 17: Ct2P6CrossSdpa (B*H-core fused prompt cross-attention from paged BFP4/BFP8 KV)
// =========================================================================
struct Ct2P6CrossSdpaParams {
    float eps = 1e-6f;
    uint32_t B = 10;
    uint32_t H = 8;
    uint32_t S_p = 6;
    bool lofi = true;
};

struct Ct2P6CrossSdpaInputs {
    Tensor pcq;
    Tensor cqn_scaled;
    Tensor cross_k;
    Tensor cross_v;
    Tensor cross_pt;
    Tensor tv_lens;
};

struct Ct2P6CrossSdpaProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2P6CrossSdpaParams& attrs, const Ct2P6CrossSdpaInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2P6CrossSdpaParams& attrs, const Ct2P6CrossSdpaInputs& inputs, Tensor& output);
};

struct Ct2P6CrossSdpaDeviceOperation {
    using operation_attributes_t = Ct2P6CrossSdpaParams;
    using tensor_args_t = Ct2P6CrossSdpaInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2P6CrossSdpaProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2P6CrossSdpaProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 18: Ct2P6SelfSdpaFill (B*KV-core fused prompt self-attention + BFP8 self-KV fill)
// =========================================================================
struct Ct2P6SelfSdpaFillParams {
    float eps = 1e-6f;
    float scale = 0.08838834764831845f;
    uint32_t B = 10;
    uint32_t H = 8;
    uint32_t KV = 4;
    uint32_t S_p = 6;
};

struct Ct2P6SelfSdpaFillInputs {
    Tensor pqkv;
    Tensor sqn;
    Tensor skn;
    Tensor p_cos;
    Tensor p_sin;
    Tensor p_tm;
    Tensor self_k_cache;
    Tensor self_v_cache;
    Tensor self_pt;
};

struct Ct2P6SelfSdpaFillProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_id;
        tt::tt_metal::KernelHandle writer_id;
        tt::tt_metal::KernelHandle compute_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2P6SelfSdpaFillParams& attrs, const Ct2P6SelfSdpaFillInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2P6SelfSdpaFillParams& attrs, const Ct2P6SelfSdpaFillInputs& inputs, Tensor& output);
};

struct Ct2P6SelfSdpaFillDeviceOperation {
    using operation_attributes_t = Ct2P6SelfSdpaFillParams;
    using tensor_args_t = Ct2P6SelfSdpaFillInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2P6SelfSdpaFillProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2P6SelfSdpaFillProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// =========================================================================
// Op 19: Ct2GatherTileRow (32-core L1 TILE row gather for p6 prompt tail)
// =========================================================================
struct Ct2GatherTileRowParams {
    uint32_t B = 10;
    uint32_t row_idx = 5;
};

struct Ct2GatherTileRowInputs {
    Tensor x;
};

struct Ct2GatherTileRowProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle writer_id;
        uint32_t num_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2GatherTileRowParams& attrs, const Ct2GatherTileRowInputs& inputs, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const Ct2GatherTileRowParams& attrs, const Ct2GatherTileRowInputs& inputs, Tensor& output);
};

struct Ct2GatherTileRowDeviceOperation {
    using operation_attributes_t = Ct2GatherTileRowParams;
    using tensor_args_t = Ct2GatherTileRowInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Ct2GatherTileRowProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Ct2GatherTileRowProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim
