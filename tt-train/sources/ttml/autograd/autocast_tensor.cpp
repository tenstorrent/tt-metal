// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "autocast_tensor.hpp"

#include <enchantum/enchantum.hpp>

#include "core/sub_devices.hpp"
#include "core/tt_tensor_utils.hpp"

namespace ttml::autograd {

namespace detail {

// Shared by every copy of one AutocastTensor (see the header).
struct AutocastState {
    ttnn::Tensor native{};
    // The other float precision, cast from native on first use and refreshed in place when behind.
    ttnn::Tensor derived{};
    PreferredPrecision native_precision{PreferredPrecision::FULL};
    // Bumped when a MutableTensorView of native is destroyed. derived_version is the native_version the derived
    // copy was cast from; they are compared with != so wrap-around is harmless.
    uint64_t native_version{0};
    uint64_t derived_version{0};
    // Set while a MutableTensorView is alive.
    bool write_in_progress{false};
};

}  // namespace detail

namespace {

// The cores a cast of `tensor` runs on: this thread's ttml placement for a device tensor; a host cast runs no program.
std::optional<tt::tt_metal::CoreRangeSet> device_cores(const ttnn::Tensor &tensor) {
    return tensor.storage_type() == ttnn::StorageType::DEVICE ? core::sub_core_grids() : std::nullopt;
}

// bf16 or fp32, the dtypes an AutocastTensor casts between. False for an empty tensor.
bool is_float_tensor(const ttnn::Tensor &tensor) {
    return core::is_tensor_initialized(tensor) &&
           (tensor.dtype() == ttnn::DataType::FLOAT32 || tensor.dtype() == ttnn::DataType::BFLOAT16);
}

// A fresh state holding tensor. Non-float tensors (e.g. UINT32 embedding indices) count as FULL and are returned as
// stored for every precision: typecast does not apply to them. An empty tensor counts as FULL, as in a
// default-constructed AutocastTensor.
detail::AutocastState make_state(const ttnn::Tensor &tensor) {
    const bool half = core::is_tensor_initialized(tensor) && tensor.dtype() == ttnn::DataType::BFLOAT16;
    return detail::AutocastState{
        .native = tensor, .native_precision = half ? PreferredPrecision::HALF : PreferredPrecision::FULL};
}

}  // namespace

MutableTensorView::MutableTensorView(std::shared_ptr<detail::AutocastState> state) : m_state(std::move(state)) {
}

MutableTensorView::~MutableTensorView() {
    // A moved-from view holds nothing and must not count as a write.
    if (m_state) {
        ++m_state->native_version;
        m_state->write_in_progress = false;
    }
}

const ttnn::Tensor &MutableTensorView::tensor() const {
    return m_state->native;
}

AutocastTensor::AutocastTensor() : m_state(std::make_shared<detail::AutocastState>()) {
}

AutocastTensor::AutocastTensor(const ttnn::Tensor &tensor) :
    m_state(std::make_shared<detail::AutocastState>(make_state(tensor))) {
}

void AutocastTensor::set_tensor(const ttnn::Tensor &tensor) {
    TT_FATAL(!m_state->write_in_progress, "set_tensor called while the tensor is being written in place");
    // Built before the current state changes: tensor may be a reference into it, e.g. set_tensor(get_tensor(FULL)).
    auto state = make_state(tensor);
    // Sole owner: reset in place, so a reference returned by get_tensor(NATIVE) follows the new tensor. Shared with
    // copies: detach this copy and leave the others on the old state.
    if (m_state.use_count() == 1) {
        *m_state = std::move(state);
    } else {
        m_state = std::make_shared<detail::AutocastState>(std::move(state));
    }
}

void AutocastTensor::assign(const ttnn::Tensor &tensor) {
    const auto &native = m_state->native;
    if (!core::is_tensor_initialized(native) || !core::is_tensor_initialized(tensor) ||
        tensor.dtype() == native.dtype()) {
        set_tensor(tensor);
        return;
    }
    TT_FATAL(
        is_float_tensor(native) && is_float_tensor(tensor),
        "assign() casts only between bf16 and fp32, got a {} value for a tensor stored as {}",
        enchantum::to_string(tensor.dtype()),
        enchantum::to_string(native.dtype()));
    set_tensor(ttnn::typecast(tensor, native.dtype(), std::nullopt, std::nullopt, device_cores(tensor)));
}

uint64_t AutocastTensor::native_version() const {
    return m_state->native_version;
}

const ttnn::Tensor &AutocastTensor::get_tensor(PreferredPrecision preferred_precision) const {
    auto &state = *m_state;
    if (preferred_precision == PreferredPrecision::NATIVE || preferred_precision == state.native_precision ||
        !is_float_tensor(state.native)) {
        return state.native;
    }

    TT_FATAL(
        !state.write_in_progress,
        "Reading the {} view while the {} tensor is being written in place would return stale values",
        enchantum::to_string(preferred_precision),
        enchantum::to_string(state.native_precision));

    const auto dtype =
        preferred_precision == PreferredPrecision::HALF ? ttnn::DataType::BFLOAT16 : ttnn::DataType::FLOAT32;
    const bool has_derived = core::is_tensor_initialized(state.derived);
    if (has_derived && state.derived_version == native_version()) {
        return state.derived;
    }
    if (has_derived && state.native.storage_type() == ttnn::StorageType::DEVICE) {
        // Refresh into the existing buffer: no allocation, and the buffer address stays the same.
        ttnn::typecast(state.native, dtype, std::nullopt, state.derived, core::sub_core_grids());
    } else {
        // First use, or a host tensor: ttnn has no in-place typecast for host tensors.
        state.derived = ttnn::typecast(state.native, dtype, std::nullopt, std::nullopt, device_cores(state.native));
    }
    state.derived_version = native_version();
    return state.derived;
}

MutableTensorView AutocastTensor::get_value_for_update(PreferredPrecision precision) {
    auto &state = *m_state;
    TT_FATAL(
        precision == PreferredPrecision::NATIVE || precision == state.native_precision,
        "In-place updates must target the native precision ({}), got {}",
        enchantum::to_string(state.native_precision),
        enchantum::to_string(precision));
    TT_FATAL(!state.write_in_progress, "The tensor is already being written in place");
    state.write_in_progress = true;
    return MutableTensorView(m_state);
}

std::optional<ttnn::Tensor> optional_tensor(const std::optional<MutableTensorView> &view) {
    return view ? std::optional<ttnn::Tensor>(view->tensor()) : std::nullopt;
}

}  // namespace ttml::autograd
