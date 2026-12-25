// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mhc_split_sinkhorn_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "mhc_split_sinkhorn.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn::detail {

void bind_experimental_mhc_split_sinkhorn_operation(nb::module_& mod) {
    ttnn::bind_function<"mhc_split_sinkhorn", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Fused mHC parametrization (Manifold-Constrained Hyper-Connections, DeepSeek-V4).

            Splits the fused-projection output ``mixes`` into H_pre, H_post and H_res and
            Sinkhorn-normalizes H_res on the doubly-stochastic manifold. Token-parallel across
            the Tensix grid (also single-core, L1-sharded, and multi-device paths).
            Matches models/demos/deepseek_v3_d_p/reference/mhc/mhc_reference.py::parametrize.

            The scalars a and biases b, plus the row/col-sum selection matrices, are baked
            into ``consts`` host-side (see the Python wrapper), so the kernel is pure tile ops.

            Args:
                * :attr:`mixes`: [T, (2+n)*n] FLOAT32 TILE.
                * :attr:`consts`: [8, 32, 32] FLOAT32 TILE (SEL_pre, SEL_post, SEL_comb,
                  base_pre, base_post, base_comb, RB, CB).
                * :attr:`n`: expansion rate (streams).
                * :attr:`sinkhorn_iters`: Sinkhorn-Knopp iterations.
                * :attr:`eps`: stochasticity epsilon.

            Returns:
                (pre [T,n], post [T,n], comb [T,n*n]) FLOAT32 TILE. For a sharded ``mixes`` the
                outputs come back 32-wide sharded (real values in the first n / n*n columns, the
                rest padding); the caller slices [:, :w].
        )doc",
        &mhc_split_sinkhorn,
        nb::arg("mixes").noconvert(),
        nb::arg("consts").noconvert(),
        nb::arg("n"),
        nb::arg("sinkhorn_iters"),
        nb::arg("eps"));
    ttnn::bind_function<"mhc_pre_mix", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Collapse [1,1,T,4*C] streams using carried [1,1,T,4] weights. BF16 or FP32 streams and matching output, FP32 "
        "coefficients; Blackhole interleaved DRAM tiles.",
        &mhc_pre_mix,
        nb::arg("streams").noconvert(),
        nb::arg("pre").noconvert());
    ttnn::bind_function<"mhc_post_mix", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Update four streams with comb[input,output] and post * sublayer. BF16 or FP32 streams and matching output, "
        "FP32 coefficients; Blackhole interleaved DRAM tiles.",
        &mhc_post_mix,
        nb::arg("streams").noconvert(),
        nb::arg("sublayer").noconvert(),
        nb::arg("post").noconvert(),
        nb::arg("comb").noconvert());
    ttnn::bind_function<"mhc_post_norm", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Update four BF16 or FP32 streams with post * h and comb[input,output], then compute
            the next sublayer input and Sinkhorn logits. Blackhole interleaved DRAM tiles.
            All shapes have leading [1,1]. T and C are positive multiples of 32.
            C must be at most 8192. The grid must fit one worker per 32 by 256 block,
            so (T / 32) * ceil(C / 256) cannot exceed the worker count.

            Args:
                streams: [T,4*C] FP32 or BF16. Updated streams retain this dtype.
                h: [T,C] BF16 sublayer output, or [T,5*C] packed Engram keys and value when comb is None.
                post: [T,4] FP32 sublayer coefficients or Engram gates.
                comb: [T,16] FP32. None uses identity mixing and reads only the last C columns of h.
                next_pre: [T,4] FP32 collapse coefficients.
                fn_t: [4*C,24] FP32 projection.
                norm_weight: [1,C] BF16 for FP32 streams, FP32 for BF16 streams.
                BF16 streams use HiFi2 projection on the BF16-rounded update.
                norm_eps: positive epsilon for both RMS factors.

            Returns:
                Updated streams, BF16 RMSNorm of the BF16-rounded collapse, and
                FP32 [1,1,T,24] projected streams scaled by the inverse stream RMS.
        )doc",
        &mhc_post_norm,
        nb::arg("streams").noconvert(),
        nb::arg("h").noconvert(),
        nb::arg("post").noconvert(),
        nb::arg("comb").noconvert().none(),
        nb::arg("next_pre").noconvert(),
        nb::arg("fn_t").noconvert(),
        nb::arg("norm_weight").noconvert(),
        nb::arg("norm_eps"));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::mhc_split_sinkhorn::detail
