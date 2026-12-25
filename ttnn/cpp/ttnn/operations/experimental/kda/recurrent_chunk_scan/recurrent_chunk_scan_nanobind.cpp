// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "recurrent_chunk_scan_nanobind.hpp"

#include <variant>
#include <vector>

#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "recurrent_chunk_scan.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::kda::recurrent_chunk_scan::detail {

void bind_recurrent_chunk_scan(nb::module_& mod) {
    ttnn::bind_function<"recurrent_chunk_scan", "ttnn.experimental.kda.">(
        mod,
        R"doc(
        Apply the KDA recurrence over an ordered sequence of prepared 32-token chunks.

        For each chunk ``n``:

            U_n     = t_inv_n @ (v_beta_n - kd_n @ S_n)
            Y_n     = q_decay_n @ S_n + intra_n @ U_n
            S_{n+1} = S_n + (final_decay_n * S_n + k_dec_t_n @ U_n)

        If the chronological head/tail split falls inside a group, the running
        state is replaced with ``tail_entry_states`` before the first tail chunk.
        If the split falls between groups, no internal reset is needed: the caller
        supplies the correct tail seed through ``group_entry_states``, as produced
        by ``affine_exclusive_scan`` in the grouped recurrence pipeline.

        Optional ``actual_end`` is a replicated UINT32 row-major scalar, with
        the same lifetime as ``actual_start``. It defines a nonempty interval within
        physical capacity and need not be 32-aligned: a partial last chunk is
        valid, and its rows past the end must be identity steps, as produced by
        ``prepare_chunk_recurrence``. Omission uses the full capacity.
        Bounds may change during trace replay. Padded group outputs are unspecified.
        Bounds are caller preconditions and are not read back on the host.

        Args:
            v_beta (ttnn.Tensor): Prepared values ``[B*H*G, N, 32, V]``.
            kd (ttnn.Tensor): Prepared decayed keys ``[B*H*G, N, 32, K]``.
            q_decay (ttnn.Tensor): Prepared decayed queries ``[B*H*G, N, 32, K]``.
            intra (ttnn.Tensor): Causal within-chunk interactions
                ``[B*H*G, N, 32, 32]`` in FLOAT32.
            k_dec_t (ttnn.Tensor): Prepared transposed key term
                ``[B*H*G, N, K, 32]``.
            final_decay (ttnn.Tensor): End-of-chunk state decay in complement form,
                ``expm1(G_last) = exp(G_last) - 1`` (0 means no decay), ``[B*H*G, N, K, 1]``.
            t_inv (ttnn.Tensor): Triangular correction inverse
                ``[B*H*G, N, 32, 32]`` in FLOAT32.
            group_entry_states (ttnn.Tensor): Initial recurrent state ``[B*H*G, K, V]``
                in FLOAT32, with group folded into the leading dimension.
                Tail state is unfolded: one ``[K,V]`` matrix per ``B*H``.

        Keyword Args:
            actual_start (ttnn.Tensor): Replicated UINT32 row-major scalar
                containing the absolute position of the chunk's first token; pass [0]
                for zero-offset execution. Its
                value must be nonnegative and 32-aligned. Keep its address stable
                and update its contents before replay of a captured trace.
            sequence_parallel_axis (int, optional): Mesh axis partitioning the
                sequence. Native mesh coordinates supply each device's rank.
            tail_entry_states (ttnn.Tensor): FLOAT32 carry ``[B*H,K,V]``
                to reload at the locally derived split. Ignored when unsplit.
                No input tensor is modified.
            groups_per_head (int, optional): Groups folded into the leading
                dimension. Defaults to 1.
            memory_config (ttnn.MemoryConfig, optional): Interleaved output memory
                configuration. Defaults to DRAM.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional):
                Compute-kernel configuration. ``fp32_dest_acc_en=False`` is rejected:
                the FP32 state is carried through DST.

        Returns:
            tuple[ttnn.Tensor, ttnn.Tensor]: New tensors containing BFLOAT16 token
                outputs ``Y[B*H*G,N*32,V]`` and FLOAT32 final state ``S[B*H*G,K,V]``.
                Each valid group's state remains at its group index. For a nonempty
                padded rank, the last valid group's state is also copied to group
                ``G-1`` for fixed-slot carry selection. Other padded slots are unspecified.

        Note:
            ``v_beta``, ``kd``, ``q_decay``, ``k_dec_t``, and ``final_decay`` may be
            FLOAT32 or BFLOAT16. ``intra``, ``t_inv``, and ``group_entry_states`` must be
            FLOAT32. ``K`` and ``V`` must be positive and tile-aligned. All inputs
            must be interleaved TILE-layout tensors on the same device and are not
            modified.
        )doc",
        &ttnn::experimental::kda::recurrent_chunk_scan,
        nb::arg("v_beta").noconvert(),
        nb::arg("kd").noconvert(),
        nb::arg("q_decay").noconvert(),
        nb::arg("intra").noconvert(),
        nb::arg("k_dec_t").noconvert(),
        nb::arg("final_decay").noconvert(),
        nb::arg("t_inv").noconvert(),
        nb::arg("group_entry_states").noconvert(),
        nb::kw_only(),
        nb::arg("actual_start").noconvert(),
        nb::arg("tail_entry_states").noconvert(),

        nb::arg("groups_per_head") = 1,

        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("sequence_parallel_axis") = 0,
        nb::arg("actual_end") = nb::none());

    ttnn::bind_function<"summarize_chunk_recurrence", "ttnn.experimental.kda.">(
        mod,
        R"doc(
        Summarize each group's chronological head and tail segments into affine
        state transitions, packed into one tensor.

        In grouped execution, groups are flattened into the leading dimension:

            N = B * H * G

        The operation applies the same state update as ``recurrent_chunk_scan`` without
        producing token outputs. Each transform describes its segment's state transition:

            S_after = A @ S_before + B

        and is stored in complement form, ``E = A - I``, as ``K`` rows of ``[E | B]`` in a
        ``[S, N, K, K+V]`` tensor, so a transition close to the identity keeps the precision
        of its small change through the BF16 transport. ``affine_exclusive_scan``
        composes summaries in A form at TF32 source-register precision, which then
        bounds a composed transition's precision. Slot 0 holds head transforms; with
        ``tail``, slot 1 holds tail transforms (``S = 2``).
        A group crossing the chronological wrap has both a head and a tail transform,
        allowing other ranks' transitions to be applied between them. Groups wholly
        before or after the split have only a head or only a tail segment, respectively,
        and unsplit ranks have only head segments. A slot whose segment holds no valid
        chunk -- including every slot of a group past ``actual_end`` or of a rank with
        no valid chunk -- holds the identity, ``(0, 0)`` in complement form, with ``init``, and is unspecified
        without it.

        It derives the transform through two parallel recurrence evaluations:

            B = F(0)
            A = F(I) - B

        Optional ``actual_end`` is a replicated UINT32 row-major scalar, with
        the same lifetime as ``actual_start``. It defines a nonempty interval within
        physical capacity and need not be 32-aligned: a partial last chunk is
        valid, and its rows past the end must be identity steps, as produced by
        ``prepare_chunk_recurrence``. Omission uses the full capacity.
        Bounds may change during trace replay. Padded group outputs are unspecified.
        Bounds are caller preconditions and are not read back on the host.

        Args:
            v_beta (ttnn.Tensor): Prepared values ``[B*H*G, N, 32, V]``.
            kd (ttnn.Tensor): Prepared decayed keys ``[B*H*G, N, 32, K]``.
            q_decay (ttnn.Tensor): Prepared decayed queries ``[B*H*G, N, 32, K]``.
            intra (ttnn.Tensor): Causal within-chunk interactions
                ``[B*H*G, N, 32, 32]`` in FLOAT32.
            k_dec_t (ttnn.Tensor): Prepared transposed key term
                ``[B*H*G, N, K, 32]``.
            final_decay (ttnn.Tensor): End-of-chunk state decay in complement form,
                ``expm1(G_last) = exp(G_last) - 1`` (0 means no decay), ``[B*H*G, N, K, 1]``.
            t_inv (ttnn.Tensor): Triangular correction inverse
                ``[B*H*G, N, 32, 32]`` in FLOAT32.

        Keyword Args:
            actual_start (ttnn.Tensor): Replicated UINT32 row-major scalar
                containing the absolute position of the chunk's first token; pass [0]
                for zero-offset execution. Its
                value must be nonnegative and 32-aligned. Keep its address stable
                and update its contents before replay of a captured trace.
            sequence_parallel_axis (int, optional): Mesh axis partitioning the
                sequence. Native mesh coordinates supply each device's rank.
            groups_per_head (int, optional): Groups folded into the leading
                dimension. Defaults to 1.
            memory_config (ttnn.MemoryConfig, optional): Output memory configuration:
                interleaved, height-sharded or ND-sharded. Defaults to DRAM.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional):
                Compute-kernel configuration.

            tail (bool, optional): Also write tail transforms as slot 1. Defaults to False.
            init (bool, optional): Write the identity ``(0, 0)`` into every slot without a
                valid segment. When False those slots are unspecified. Defaults to True.
            emit_outputs (bool, optional): With one group per head, also return each chunk's
                zero-seeded output ``F(0)`` and identity-seeded output ``F(I)`` as one terms tensor
                ``[B*H*N/C, 2, C*32, V]`` (each block of ``C`` chunks holds its ``F(0)`` rows, then
                its ``F(I)`` rows), and the last segment's ``E = A - I`` and ``B`` ``[B*H,K,V]``, all
                FLOAT32: a chunk's output is ``F(0) + (F(I) - F(0)) @ entry`` and the final state
                ``entry + (E @ entry + B)``, where entry is the group's entry state before the chronological
                reset chunk and the tail's entry state from it on. Defaults to False.
            parallel_paths (bool, optional): For an emitting summary with K = V = 128, use eight workers
                per head. Each pair advances F(0) and F(I) for the same 32 channels. Defaults to False.
            share_state_storage (bool, optional): For an emitting summary with K = V = 128, share each
                worker's FP32 state between its matmul and exact export views. Defaults to False.
            emit_memory_config (ttnn.MemoryConfig, optional): Memory configuration of the
                emitted terms. Height-sharded, a shard holds one block (``C`` is its height over
                64); otherwise ``C = N``. Defaults to ``memory_config``.

        Returns:
            ttnn.Tensor: BFLOAT16 TILE tensor ``[S, B*H*G, K, K+V]`` with ``S = 2`` when
                ``tail`` is set and ``S = 1`` otherwise, in ``memory_config``. With
                ``emit_outputs``, a list of it followed by the terms, ``E`` and ``B``.

        Note:
            Summaries accumulate in FLOAT32; E is formed in FLOAT32 and packs directly to
            BFLOAT16 for transport. Requires ``fp32_dest_acc_en``.
            Consumers must use the same chronology and geometry.

            The current summary path requires ``K=V``. ``q_decay`` and ``intra`` are
            accepted as part of the shared prepared-chunk protocol and are read only with
            ``emit_outputs``. All inputs must be interleaved TILE-layout tensors
            on the same device and are not modified.
        )doc",
        // A single tensor unless emit_outputs adds the chunk output terms.
        +[](const ttnn::Tensor& v_beta,
            const ttnn::Tensor& kd,
            const ttnn::Tensor& q_decay,
            const ttnn::Tensor& intra,
            const ttnn::Tensor& k_dec_t,
            const ttnn::Tensor& final_decay,
            const ttnn::Tensor& t_inv,
            const ttnn::Tensor& actual_start,
            uint32_t groups_per_head,
            const std::optional<ttnn::MemoryConfig>& memory_config,
            const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
            uint32_t sequence_parallel_axis,
            const std::optional<ttnn::Tensor>& actual_end,
            bool tail,
            bool init,
            bool emit_outputs,
            const std::optional<ttnn::MemoryConfig>& emit_memory_config,
            bool parallel_paths,
            bool share_state_storage) -> std::variant<ttnn::Tensor, std::vector<ttnn::Tensor>> {
            auto outputs = ttnn::experimental::kda::summarize_chunk_recurrence(
                v_beta,
                kd,
                q_decay,
                intra,
                k_dec_t,
                final_decay,
                t_inv,
                actual_start,
                groups_per_head,
                memory_config,
                compute_kernel_config,
                sequence_parallel_axis,
                actual_end,
                tail,
                init,
                emit_outputs,
                emit_memory_config,
                parallel_paths,
                share_state_storage);
            if (emit_outputs) {
                return outputs;
            }
            return outputs[0];
        },
        nb::arg("v_beta").noconvert(),
        nb::arg("kd").noconvert(),
        nb::arg("q_decay").noconvert(),
        nb::arg("intra").noconvert(),
        nb::arg("k_dec_t").noconvert(),
        nb::arg("final_decay").noconvert(),
        nb::arg("t_inv").noconvert(),
        nb::kw_only(),
        nb::arg("actual_start").noconvert(),

        nb::arg("groups_per_head") = 1,

        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("sequence_parallel_axis") = 0,
        nb::arg("actual_end") = nb::none(),
        nb::arg("tail") = false,
        nb::arg("init") = true,
        nb::arg("emit_outputs") = false,
        nb::arg("emit_memory_config") = nb::none(),
        nb::arg("parallel_paths") = false,
        nb::arg("share_state_storage") = false);
}

}  // namespace ttnn::operations::experimental::kda::recurrent_chunk_scan::detail
