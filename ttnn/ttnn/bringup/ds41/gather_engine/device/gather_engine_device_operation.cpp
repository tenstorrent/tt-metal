// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gather_engine_device_operation.hpp"

#include "ttnn/operation.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

using namespace tt::tt_metal;

namespace {

void check_counts(const EnginePlan& p, size_t n_io, size_t n_values) {
    switch (p.kind) {
        case EngineKind::ENGINE:
            TT_FATAL(
                n_io == 1 && n_values == 10,
                "gather_engine: io [table], values [mode, gen, ready, upto, slot, tag, pieces, oob, lookahead, "
                "progress page base] (GZ.1)");
            break;
        case EngineKind::SIGNAL:
            TT_FATAL(n_io == 1 && n_values == 1, "gather_engine signal: io [any tensor on the mesh], values [value]");
            break;
        case EngineKind::DERIVE:
            TT_FATAL(
                (n_io == 2 || n_io == 3) && n_values == 2,
                "gather_engine derive: io [table, template, (chunk header)], values [header byte offset, start]");
            break;
    }
}

}  // namespace

GatherEngineDeviceOperation::program_factory_t GatherEngineDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return GatherEngineMeshWorkloadFactory{};
}

void GatherEngineDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    TT_FATAL(attrs.plan != nullptr, "gather_engine: no plan");
    const EnginePlan& p = *attrs.plan;
    const auto& io = tensor_args.io;
    check_counts(p, io.size(), attrs.values.size());
    auto* mesh = io.at(0).device();
    TT_FATAL(mesh != nullptr, "gather_engine: io must be on a device");
    TT_FATAL(
        mesh->shape().dims() == 2 && mesh->shape()[0] == p.rows && mesh->shape()[1] == p.cols,
        "gather_engine: the plan was made for a {}x{} mesh",
        p.rows,
        p.cols);
    TT_FATAL(io.at(0).buffer() != nullptr, "gather_engine: the table allocated");
    if (p.kind == EngineKind::ENGINE) {
        const auto& mc = io.at(0).memory_config();
        TT_FATAL(
            mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "gather_engine: the table DRAM interleaved (every buffer it names is too: one accessor config)");
        TT_FATAL(
            io.at(0).buffer()->page_size() == p.consts.at(7) * 4,
            "gather_engine: a table page is one piece ({} words)",
            p.consts.at(7));
        TT_FATAL(
            p.consts.at(8) % 64 == 0 && p.consts.at(8) <= 6208, "gather_engine: PAYLOAD a multiple of 64, <= 6208");
        TT_FATAL(p.consts.at(0) <= 64, "gather_engine: at most 64 chips");
    }
    if (p.kind == EngineKind::DERIVE) {
        const uint32_t tw = p.consts.at(2), nrows = p.consts.at(3), maxp = p.consts.at(4);
        for (size_t i = 0; i < io.size(); ++i) {
            const auto& mc = io.at(i).memory_config();
            TT_FATAL(
                io.at(i).buffer() != nullptr && mc.buffer_type() == BufferType::DRAM &&
                    mc.memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "gather_engine derive: io {} allocated, DRAM interleaved",
                i);
        }
        TT_FATAL(
            io.at(0).buffer()->page_size() == tw * 4 && io.at(1).buffer()->page_size() == tw * 4,
            "gather_engine derive: table and template pages of {} words",
            tw);
        TT_FATAL(
            io.at(0).buffer()->num_pages() >= nrows && io.at(1).buffer()->num_pages() >= nrows + maxp,
            "gather_engine derive: table >= {} pages, template >= {} (the rows, then a descriptor page a piece)",
            nrows,
            nrows + maxp);
        if (io.size() == 3) {
            TT_FATAL(
                p.consts.at(9) <= io.at(2).buffer()->page_size() && p.consts.at(9) % 4 == 0,
                "gather_engine derive: {} header bytes in a page of {}",
                p.consts.at(9),
                io.at(2).buffer()->page_size());
        }
    }
}

void GatherEngineDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    check_counts(*attrs.plan, tensor_args.io.size(), attrs.values.size());
}

ttsl::hash::hash_t GatherEngineDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    auto h = static_cast<ttsl::hash::hash_t>(attrs.plan->hash);
    h = ttsl::hash::hash_objects(h, attrs.mesh_program);
    for (const auto& t : tensor_args.io) {
        const auto& mc = t.memory_config();
        h = ttsl::hash::hash_objects(h, mc.buffer_type(), mc.memory_layout(), t.buffer()->page_size());
    }
    return h;
}

GatherEngineDeviceOperation::spec_return_value_t GatherEngineDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return tensor_args.io.at(0).tensor_spec();
}

GatherEngineDeviceOperation::tensor_return_value_t GatherEngineDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return tensor_args.io.at(0);
}

}  // namespace ttnn::operations::bringup::ds41::gather_engine

namespace ttnn::prim::bringup::ds41 {

Tensor gather_engine(
    const std::vector<Tensor>& io,
    const std::shared_ptr<const ttnn::operations::bringup::ds41::gather_engine::EnginePlan>& plan,
    const std::vector<uint32_t>& values,
    bool mesh_program) {
    using OperationType = ttnn::operations::bringup::ds41::gather_engine::GatherEngineDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.plan = plan, .values = values, .mesh_program = mesh_program},
        OperationType::tensor_args_t{.io = io});
}

}  // namespace ttnn::prim::bringup::ds41
