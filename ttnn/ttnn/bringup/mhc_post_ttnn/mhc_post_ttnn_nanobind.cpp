// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "mhc_post_ttnn_nanobind.hpp"

#include <exception>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "mhc_post_ttnn.hpp"
#include "device/mhc_post_ttnn_device_operation_types.hpp"
#include "device/mhc_post_ttnn_program_factory.hpp"

namespace ttnn::operations::bringup::mhc_post_ttnn::detail {

namespace {

tt::tt_metal::ProgramDescriptor program_descriptor_py(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& output_tensor,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    bool comb_transposed) {
    return create_program_descriptor(
        input_tensor,
        residual,
        post,
        comb,
        output_tensor,
        compute_kernel_config.value_or(default_compute_kernel_config()),
        comb_transposed);
}

}  // namespace

void bind_mhc_post_ttnn(nb::module_& mod) {
    // The refusals keep the Python op's exception types (see mhc_post_ttnn.cpp).
    nb::register_exception_translator(
        [](const std::exception_ptr& p, void*) {
            try {
                std::rethrow_exception(p);
            } catch (const UnsupportedAxisError& e) {
                PyObject* cls = PyExc_NotImplementedError;
                nb::object contract;
                try {
                    contract = nb::module_::import_("ttnn.bringup._contract").attr("UnsupportedAxisValue");
                    cls = contract.ptr();
                } catch (...) {
                    PyErr_Clear();
                }
                PyErr_SetString(cls, e.what());
            }
        },
        nullptr);

    ttnn::bind_function<"mhc_post", "ttnn.bringup.">(
        mod,
        R"doc(
        mHC post-sublayer mix in one device program -- the AI-generated, perf-optimized op of
        ttnn/ttnn/bringup/mhc_post_ttnn. C++ host side; the device kernels are the op's.

            X'[t, j*C:(j+1)*C] = post[t, j] * F[t, :] + sum_i comb[t, i*n + j] * X[t, i*C:(i+1)*C]

        (comb applied transposed).

        Args:
            input_tensor (ttnn.Tensor): F, the sublayer output (..., T, C), TILE, DRAM interleaved, C % 32 == 0.
            residual (ttnn.Tensor): X, the n residual streams (..., T, n*C), float32 or bfloat16.
            post (ttnn.Tensor): (..., T, n), float32 TILE, 1 <= n <= 5.
            comb (ttnn.Tensor): (..., T, n*n), float32 TILE, comb[..., i*n + j] = comb[i][j].

        Keyword Args:
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): fp32_dest_acc_en must be True.
                Defaults to HiFi4, fp32 DEST, approx off.
            comb_transposed (bool, optional): True (default) applies comb transposed as above. False applies it
                as stored: X'[t, j*C:(j+1)*C] = post[t, j] * F[t, :] + sum_i comb[t, j*n + i] * X[t, i*C:(i+1)*C].
            stats_weight (ttnn.Tensor, optional): W (..., n*C, 32) float32 TILE, leading dims 1 (default None: the
                op as it was, one output). Given: a separate program also returns the next mHC hc step's partial row
                from the same pass, stats (..., T, 32) float32 = X' @ W (FPU, fp32 DEST, compute_kernel_config's
                fidelity) with column n (n + 2) replaced by sum over the row of X'^2 (exact fp32 SFPU) =
                mhc_pre_xing_pack(X' @ W, X'). Needs float32 F and X, n <= 4. X' is bit-identical to the op without
                it (deepseek_v41_flash_d_p P.14). input_tensor may then also be bfloat16 (read into the fp32 DEST
                exactly; deepseek_v41_flash_d_p P.19).
            post_col / comb_col (int, optional): column offsets of post_k (post_col + k) and comb[i*n + j]
                (comb_col + i*n + j) in their tensors (default 0 / 0: as above). Nonzero: n is the residual's stream
                count, post and comb may be one packed tensor, e.g. the mHC mixes [pre | post | comb] with
                post=comb=mixes, post_col=n, comb_col=2n (no slices; deepseek_v41_flash_d_p P.19).
            output_tensor / stats_output / stats_scratch (ttnn.Tensor, optional; default None = the op allocates
                them; deepseek_v41_flash_d_p P.16): the caller's buffers for X', the stats row and (stats_weight
                only) the partials scratch ([1, 1, R, 32 blocks] float32 TILE DRAM, blocks = the op's column-block
                count, mhc_post_stats_plan). Each must have exactly the spec the op would allocate (checked on every
                call) and must not be an input; the results are tensors of those buffers (new Python objects).
            max_grid (ttnn.CoreCoord, optional): default None = the device's whole compute grid
                (deepseek_v41_flash_d_p FIX.15): the op runs on the rectangle (0, 0) .. (max_grid - 1) of the grid.
            collapse_pre (ttnn.Tensor, optional; default None = off; deepseek_v41_flash_d_p P.34): (..., T, n..32)
                float32 TILE DRAM, the next mHC step's pre in columns 0..n-1. Needs stats_weight, a bfloat16 residual
                and input_tensor, n <= 4, and hc_scale / hc_base (+ hc_norm_width, hc_norm_eps, hc_eps,
                hc_sinkhorn_iters: that step's mhc_pre_xing scalars). The same pass then also writes
                y = sum_i collapse_pre[:, i] X'_i (..., T, C) bfloat16 and, from the stats row, that step's
                hc (..., T, n (n + 2)) float32 = ttnn.bringup.mhc_pre_xing(stats, X', deepseek=True,
                collapse_pre=collapse_pre, ...) bit for bit. hc_output / y_output: the caller's buffers for them.
            norm_weight (ttnn.Tensor, optional; default None = off; deepseek_v41_flash_d_p P.35): (..., 1, C)
                float32 TILE DRAM, leading dims 1; needs collapse_pre. y (and y_output) is then the RMS norm of the
                bf16 collapse instead: bf16(y * rsqrt(sum_c y^2 / C + norm_eps) * norm_weight), y the bf16 collapse,
                the row statistic an exact fp32 SFPU sum on the bf16 values (the partial rows' column n (n + 2) + 1,
                so that column of stats holds sum y^2), its rsqrt on each row's root core, (y * rsqrt) * w fp32 on
                the SFPU, one bf16 rounding.
            norm_eps (float, optional): the norm's epsilon (default 1e-6).
            feed_output (ttnn.Tensor, optional; default None = off; deepseek_v41_flash_d_p P.36): (..., G T, C / G)
                in the residual's dtype, TILE DRAM interleaved, at the same address on every chip (a persistent
                buffer); needs norm_weight and feed_semaphores. The normalized y also goes where an all-to-all over
                mesh axis feed_cluster_axis (G chips, in_dim -2, out_dim -1) of y would put it: chip p's feed_output
                holds column block p of every group chip's y, chip q's rows at [q T, (q + 1) T). The chip's own block
                is written by the units; the others leave y_output (their staging) over the fabric from port cores
                (one per direction and link: the grid's last 2 feed_num_links cores, inside max_grid), behind a
                ready fence; the op returns when this chip's feed_output is complete. One program per chip.
            feed_semaphores (list[int], optional): [ready, arrival], the L1 addresses of two global semaphores
                (ttnn.create_global_semaphore(mesh, cores, 0) over cores that include the grid's last
                2 feed_num_links cores; ttnn.get_global_semaphore_address), at 0, used only by this op.
            feed_num_links (int, optional): fabric links per direction (default 1).
            feed_cluster_axis (int, optional): the mesh axis of the group (default 1).
            fast (bool, optional; default False = off; deepseek_v41_flash_d_p P.83): needs collapse_pre. The same
                outputs from a pipelined program (columns streamed in, the compute starting on the first; X' out a
                column at a time; each W block read from DRAM once and shared through L1 when every core has one
                unit; cheaper coefficient / transpose copies). Not bit-identical: the sum of squares (stats column
                n (n + 2), so the hc) is summed in another fp32 order.
            v2 (bool, optional; default False = off; deepseek_v41_flash_d_p PB.8, MHC_POST_V2): needs fast. The feed's
                other-chip y tiles land straight in the port cores' L1 (no DRAM staging) when the landing fits; with
                one unit a core a W block's cores sit in one grid column and share W by NoC multicast; a root's hc
                transposes run on its SFPU. Bit-identical to fast.
            feed_ports_beyond (bool, optional; default False = off; deepseek_v41_flash_d_p PM.1, FFN_FEED_PORTS):
                with feed_output, the 2 feed_num_links port cores sit in the device grid's first column beyond
                max_grid (bottom up) instead of inside it, so the units split over the whole max_grid; the
                feed_semaphores must then cover those cores. No column beyond (no max_grid, or as wide as the grid):
                the ports stay inside the grid. Bit-identical.

        Returns:
            ttnn.Tensor: X' (..., T, n*C), the residual's dtype, TILE, DRAM interleaved; with stats_weight the tuple
            (X', stats); with collapse_pre (X', stats, hc, y).
        )doc",
        &mhc_post_py,
        nb::arg("input_tensor"),
        nb::arg("residual"),
        nb::arg("post"),
        nb::arg("comb"),
        nb::kw_only(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("comb_transposed") = true,
        nb::arg("stats_weight") = nb::none(),
        nb::arg("post_col") = 0,
        nb::arg("comb_col") = 0,
        nb::arg("output_tensor") = nb::none(),
        nb::arg("stats_output") = nb::none(),
        nb::arg("stats_scratch") = nb::none(),
        nb::arg("max_grid") = nb::none(),
        nb::arg("collapse_pre") = nb::none(),
        nb::arg("hc_scale") = nb::none(),
        nb::arg("hc_base") = nb::none(),
        nb::arg("hc_norm_width") = 0.0,
        nb::arg("hc_norm_eps") = 1e-6,
        nb::arg("hc_eps") = 1e-6,
        nb::arg("hc_sinkhorn_iters") = 20,
        nb::arg("hc_output") = nb::none(),
        nb::arg("y_output") = nb::none(),
        nb::arg("norm_weight") = nb::none(),
        nb::arg("norm_eps") = 1e-6,
        nb::arg("feed_output") = nb::none(),
        nb::arg("feed_semaphores") = nb::none(),
        nb::arg("feed_num_links") = 1,
        nb::arg("feed_cluster_axis") = 1,
        nb::arg("fast") = false,
        nb::arg("v2") = false,
        nb::arg("feed_ports_beyond") = false);

    mod.def(
        "_mhc_post_ttnn_program_descriptor",
        &program_descriptor_py,
        nb::arg("input_tensor"),
        nb::arg("residual"),
        nb::arg("post"),
        nb::arg("comb"),
        nb::arg("output_tensor"),
        nb::kw_only(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("comb_transposed") = true,
        R"doc(Build ttnn.bringup.mhc_post's ProgramDescriptor with the C++ builder (no dispatch). Test-only.)doc");
}

}  // namespace ttnn::operations::bringup::mhc_post_ttnn::detail
