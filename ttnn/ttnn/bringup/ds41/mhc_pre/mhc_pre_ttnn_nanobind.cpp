// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "mhc_pre_ttnn_nanobind.hpp"

#include <exception>
#include <optional>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "mhc_pre_xing.hpp"
#include "device/mhc_pre_ttnn_device_operation_types.hpp"

namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail {

void bind_mhc_pre_ttnn(nb::module_& mod) {
    // The refusals keep the Python op's exception types (see mhc_pre_ttnn.cpp).
    nb::register_exception_translator(
        [](const std::exception_ptr& p, void*) {
            try {
                std::rethrow_exception(p);
            } catch (const UnsupportedAxisError& e) {
                PyObject* cls = PyExc_NotImplementedError;
                nb::object contract;
                try {
                    contract = nb::module_::import_("ttnn.bringup.ds41._contract").attr("UnsupportedAxisValue");
                    cls = contract.ptr();
                } catch (...) {
                    PyErr_Clear();
                }
                PyErr_SetString(cls, e.what());
            }
        },
        nullptr);

    ttnn::bind_function<"mhc_pre", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        mHC coefficients (DeepSeek-V4's math) + collapse after the caller's own projection all-reduce.

        coefficients_given=False: input is the all-reduced row (..., T, 32) fp32 = [mix 0..n(n+2)-1 | sum x^2 | 0..]
        (unnormalised x @ fn^T and sum x^2 over the full n*H width). Per token:
            r    = rsqrt(sum x^2 / norm_width + norm_eps);  z = scale_g * mix * r + base
            (DeepSeek-V4's inference/kernel.py hc_split_sinkhorn_kernel:)
            pre  = sigmoid(z[0:n]) + hc_eps;  post = 2 * sigmoid(z[n:2n]);  L = z[2n:] (L[i][j] at i*n + j)
            comb = exp(L - rowmax) / rowsum + hc_eps; m / (colsum + hc_eps); (sinkhorn_iters - 1) x {rows, columns}
        -> hc (..., T, n(n+2)) fp32 = [pre | post | comb row-major].
        coefficients_given=True: input is a finished hc (..., T, n(n+2)); only pre is read.
        streams (..., T, n*C) fp32, optional: y = sum_i pre_i * streams[..., i*C:(i+1)*C] -> (..., T, C) fp32.
        collapse_pre (..., T, n..32) fp32, optional (default None; needs streams, coefficients_given=False): y
        collapses with collapse_pre's columns 0..n-1 instead of the pre just computed; hc is still returned
        (single-pass mHC: a sublayer collapses with the previous sublayer's pre; deepseek_v41_flash_d_p P.14).
        partials (default 1 = off; coefficients_given=False only): input is (1, partials, T, 32), the chips' partial
        rows of a TP group stacked on dim 1 (an all_gather of each chip's (1, 1, T, 32) row on dim 1); the op adds
        them in dim-1 order, ((p0 + p1) + p2) + ..., in fp32 on the SFPU (each add one IEEE rounding: the sum
        all_gather + ttnn.add gives) before the coefficient math; hc / y are (1, 1, T, ...) (deepseek_v41_flash_d_p
        P.19: the mHC exchange as one all_gather).
        hc_output / y_output (ttnn.Tensor, optional; default None = the op allocates them; deepseek_v41_flash_d_p
        P.16): the caller's buffers for hc and y, each exactly the spec the op would allocate (checked on every
        call), none of them an input; the results are tensors of those buffers (new Python objects).
        max_grid (ttnn.CoreCoord, optional; default None = the device's whole compute grid; deepseek_v41_flash_d_p
        FIX.15): the op runs on the rectangle (0, 0) .. (max_grid.x - 1, max_grid.y - 1) of the grid.

        Returns:
            tuple[ttnn.Tensor | None, ttnn.Tensor | None]: (hc, y); hc when computed, y when streams are given.
        )doc",
        &mhc_pre_xing,
        nb::arg("input_tensor"),
        nb::arg("streams") = nb::none(),
        nb::kw_only(),
        nb::arg("scale") = std::vector<double>{},
        nb::arg("base") = std::vector<double>{},
        nb::arg("norm_width") = 1.0,
        nb::arg("n") = 4,
        nb::arg("norm_eps") = 1e-6,
        nb::arg("hc_eps") = 1e-6,
        nb::arg("sinkhorn_iters") = 20,
        nb::arg("coefficients_given") = false,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("collapse_pre") = nb::none(),
        nb::arg("partials") = 1,
        nb::arg("hc_output") = nb::none(),
        nb::arg("y_output") = nb::none(),
        nb::arg("max_grid") = nb::none());

    ttnn::bind_function<"mhc_pre_pack", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        The row ttnn.bringup.ds41.mhc_pre reduces, from the caller's partial projection, in one pass over the streams.

        Args:
            mix (ttnn.Tensor | None): (..., T, 32) float32 TILE: the partial x @ fn^T in columns 0 .. n(n+2)-1, zero
                elsewhere. None only in engram mode.
            streams (ttnn.Tensor): (..., T, n*C) float32 TILE, the local stream columns.

        Keyword Args:
            n (int): streams, 1..4.
            engram_keys (ttnn.Tensor, optional): engram mode (default None; with engram_weight, mix None;
                deepseek_v41_flash_d_p P.14): (..., T, >= n*C) float32 TILE, the keys k in columns 0 .. n*C - 1.
            engram_weight (ttnn.Tensor, optional): (..., 32, n*C) float32 TILE, leading dims 1: the weight row w on
                all 32 rows.
            output_tensor (ttnn.Tensor, optional): default None = the op allocates its output
                (deepseek_v41_flash_d_p P.16; not in engram mode): the caller's buffer, exactly the output's spec.
            max_grid (ttnn.CoreCoord, optional): default None = the device's whole compute grid
                (deepseek_v41_flash_d_p FIX.15): the op runs on the rectangle (0, 0) .. (max_grid - 1) of the grid.
            engram_gate_eps (float, optional): engram mode only, default None = off (deepseek_v41_flash_d_p P.24):
                the streams' C columns are the whole hidden (no TP split), and columns 3n .. 4n-1 of the row also
                hold the engram gates sigmoid(copysign(sqrt(max(|d_i|, 1e-6)), d_i)), d_i = dot_i
                rsqrt(sum h_i^2 / C + eps) rsqrt(sum k_i^2 / C + eps) / sqrt(C), fp32 SFPU in the op chain's steps.

        Returns:
            ttnn.Tensor: mix with column n (n + 2) = sum over the row of streams^2 (exact fp32 on the SFPU). Engram
            mode: a new row (..., T, 32) float32 = [sum_c h_i w_i k_i (i < n) | sum_c h_i^2 | sum_c k_i^2 | 0 ...] of
            the chip's columns (h_i = streams[..., i C:(i+1) C]), exact fp32 SFPU, one pass over h and k.
        )doc",
        &mhc_pre_xing_pack,
        nb::arg("mix").none(),
        nb::arg("streams"),
        nb::kw_only(),
        nb::arg("n") = 4,
        nb::arg("engram_keys") = nb::none(),
        nb::arg("engram_weight") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("max_grid") = nb::none(),
        nb::arg("engram_gate_eps") = nb::none());
}

}  // namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail
