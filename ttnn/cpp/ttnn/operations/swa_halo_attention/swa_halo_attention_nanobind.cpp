// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_nanobind.hpp"

#include <cmath>
#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "device/swa_halo_attention_device_operation_types.hpp"
#include "swa_halo_attention.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::swa_halo_attention {

namespace {

// Keep the support contract and the planner's arithmetic exceptions distinct at the Python boundary.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (const ZeroScale& error) {
        PyErr_SetString(PyExc_ZeroDivisionError, error.what());
    }
}

}  // namespace

void bind_swa_halo_attention_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"swa_halo_attention">(
        mod,
        R"doc(
        MiMo-V2-Flash sliding-window attention (window 128) fused with the SP halo exchange and the update of the
        slot's 128-row KV ring, as one dispatch of a mesh workload (one program per chip).

        Per chip (row i at position p_i, q head h, kv head h // 8, keys k in (p_i - 128, p_i], k >= 0, k < end):

            out[i, 128h:128h+128] = sum_k e^{s_k - m} v_k / (sum_k e^{s_k - m} + e^{sink_h - m}),
            s_k = scale q[h,i].k_k

        k | v of a key comes from this chip's kv, the SP peer's kv (over the fabric) or the slot's ring
        (k < start). Afterwards the ring rows of positions [max(start, end - 128), end) hold their k | v
        (bfloat8_b) on both SP chips. slot / start / end are device scalars: everything that depends on the chunk
        is derived on the device.

        Args:
            q (ttnn.Tensor): [1, num_q_heads, R, head_dim] bfloat16, TILE, DRAM interleaved.
            kv (ttnn.Tensor): [1, num_kv_heads, R, head_dim + v_head_dim] bfloat16, TILE, DRAM interleaved.
            key_ring (ttnn.Tensor): [slots, num_kv_heads, window, head_dim] bfloat8_b, TILE, DRAM (rewritten).
            value_ring (ttnn.Tensor): [slots, num_kv_heads, window, v_head_dim] bfloat8_b, TILE, DRAM (rewritten).
            sink (ttnn.Tensor): [1, num_q_heads, 1, 1] float32, TILE, DRAM interleaved.
            slot (ttnn.Tensor): [1, 1, 1, 1] uint32 device scalar.
            start (ttnn.Tensor): [1, 1, 1, 1] uint32 device scalar.
            end (ttnn.Tensor): [1, 1, 1, 1] uint32 device scalar.

        Keyword Args:
            num_q_heads (int): defaults to 16.
            num_kv_heads (int): defaults to 2.
            head_dim (int): defaults to 192.
            v_head_dim (int): defaults to 128.
            scale (float): defaults to 192 ** -0.5; a compile-time kernel value (part of the program key).
            window (int): defaults to 128.
            chunk (int): defaults to 5120; must equal R * SP.
            cluster_axis (int): the SP mesh axis (2 chips long), defaults to 0.
            num_links (int): fabric links to the SP peer, defaults to 2.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): defaults to
                default_compute_kernel_config() (HiFi4, fp32 DEST accumulation, exact math).
            output_tensor (ttnn.Tensor, optional): preallocated output; must match the output spec exactly and
                must not share memory with an input.

        Returns:
            ttnn.Tensor: [1, 1, R, num_q_heads * v_head_dim] bfloat16, TILE, DRAM interleaved.

        Raises:
            UnsupportedAxisValue: dtype, ring dtype, fp32_dest_acc_en or kernel geometry outside the support
                contract (ttnn.operations._op_contract).
            ValueError: shapes, placement or mesh that break the contract.
            ZeroDivisionError: scale is zero.
            OverflowError: scale or its reciprocal overflows when packed as float32.
            RuntimeError: an invalid output_tensor.
        )doc",
        &ttnn::swa_halo_attention,
        nb::arg("q"),
        nb::arg("kv"),
        nb::arg("key_ring"),
        nb::arg("value_ring"),
        nb::arg("sink"),
        nb::arg("slot"),
        nb::arg("start"),
        nb::arg("end"),
        nb::kw_only(),
        nb::arg("num_q_heads") = 16,
        nb::arg("num_kv_heads") = 2,
        nb::arg("head_dim") = 192,
        nb::arg("v_head_dim") = 128,
        nb::arg("scale") = std::pow(192.0, -0.5),  // Python's 192 ** -0.5 (a C pow)
        nb::arg("window") = 128,
        nb::arg("chunk") = 5120,
        nb::arg("cluster_axis") = 0,
        nb::arg("num_links") = 2,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::swa_halo_attention
