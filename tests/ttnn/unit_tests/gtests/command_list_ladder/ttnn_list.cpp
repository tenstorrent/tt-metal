// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn_list.hpp"

#include <string>
#include <utility>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace command_list_ladder {

namespace {

class TtnnList final : public ReplayList {
public:
    explicit TtnnList(ttnn::command_list::CommandList list) : list_(std::move(list)) {}

    tt::tt_metal::distributed::MeshCommandQueue& command_queue() override { return list_.command_queue(); }

    void enqueue() override { list_.enqueue(/*blocking=*/true, /*check_dram_overlap=*/true); }

    // TTNN update_args takes a ttnn::Tensor, which owns its MeshTensor, and MeshTensor does not copy. So this wraps a
    // second non-owning view of the same memory, built as the seam builds the one it was given. update_args reads
    // the tensor's address and keeps nothing, so the wrapper ends with this call.
    void update_tensor(const std::string& name, const tt::tt_metal::MeshTensor& tensor) override {
        using namespace tt::tt_metal;
        const TensorSpec& spec = tensor.tensor_spec();
        auto buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = spec.compute_packed_buffer_size_bytes()},
            distributed::DeviceLocalBufferConfig{
                .page_size = spec.compute_page_size_bytes(),
                .buffer_type = spec.memory_config().buffer_type(),
                .sharding_args = spec.compute_buffer_sharding_args(),
            },
            &list_.device(),
            tensor.address());
        const ttnn::Tensor target(MeshTensor::from_buffer(std::move(*buffer), spec));
        list_.update_args({{name, target}}, /*blocking=*/true);
    }

private:
    ttnn::command_list::CommandList list_;
};

}  // namespace

std::unique_ptr<ReplayList> make_ttnn_list(ttnn::command_list::CommandList list) {
    return std::make_unique<TtnnList>(std::move(list));
}

}  // namespace command_list_ladder
