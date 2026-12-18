// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_matmul_nanobind.hpp"

#include <exception>
#include <stdexcept>
#include <tuple>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn/operations/experimental/all_to_all_matmul/all_to_all_matmul.hpp"
#include "ttnn/operations/experimental/all_to_all_matmul/device/all_to_all_matmul_device_operation_types.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

namespace {

// An input outside what the op supports reaches Python as NotImplementedError; any other exception falls through to
// the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedConfiguration& refusal) {
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

// One Python entry for both modes: qk_rope_head_dim None -> ttnn.Tensor (the plain op), set -> (prefix, rope_seq).
std::variant<Tensor, std::tuple<Tensor, Tensor>> all_to_all_matmul_any(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    const ttnn::experimental::AllToAllMatmulResources& resources,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<int32_t>& qk_rope_head_dim,
    const std::optional<MemoryConfig>& rope_memory_config,
    int32_t in_dim,
    int32_t out_dim,
    int32_t row_blocks,
    bool concat_heads) {
    if (qk_rope_head_dim.has_value() && (in_dim != 1 || out_dim != 2)) {
        throw std::invalid_argument("all_to_all_matmul: qk_rope_head_dim (q-stem mode) needs in_dim=1, out_dim=2");
    }
    if (qk_rope_head_dim.has_value() && concat_heads) {
        throw std::invalid_argument("all_to_all_matmul: concat_heads needs the converse (in_dim=2, out_dim=1)");
    }
    if (qk_rope_head_dim.has_value()) {
        return ttnn::experimental::all_to_all_matmul_qstem(
            input_tensor,
            weight,
            cluster_axis,
            *qk_rope_head_dim,
            resources,
            topology,
            num_links,
            memory_config,
            compute_kernel_config,
            rope_memory_config,
            row_blocks);
    }
    if (rope_memory_config.has_value()) {
        throw std::invalid_argument("all_to_all_matmul: rope_memory_config needs qk_rope_head_dim");
    }
    return ttnn::experimental::all_to_all_matmul(
        input_tensor,
        weight,
        cluster_axis,
        resources,
        topology,
        num_links,
        memory_config,
        compute_kernel_config,
        in_dim,
        out_dim,
        row_blocks,
        concat_heads);
}

}  // namespace

}  // namespace ttnn::operations::experimental::all_to_all_matmul

namespace ttnn::operations::experimental {

void bind_all_to_all_matmul(nb::module_& mod) {
    using all_to_all_matmul::all_to_all_matmul_any;
    using all_to_all_matmul::translate_support_refusal;
    nb::register_exception_translator(&translate_support_refusal);

    using Resources = ttnn::experimental::AllToAllMatmulResources;
    nb::class_<Resources>(mod, "AllToAllMatmulResources", R"doc(
        What calls of ``ttnn.experimental.all_to_all_matmul`` with one set of arguments keep between calls: the global
        semaphores whose counts carry from one call to the next. Everything else a
        call uses in L1 is a circular buffer of its program, held only while it runs. Made by
        ``ttnn.experimental.all_to_all_matmul_resources``; dropping the last reference frees it.
        )doc")
        .def_ro("semaphores", &Resources::semaphores, "The global semaphores, in the order the op reads them.")
        .def_ro("in_dim", &Resources::in_dim)
        .def_ro("out_dim", &Resources::out_dim);

    ttnn::bind_function<"all_to_all_matmul", "ttnn.experimental.">(
        mod,
        R"doc(
        Fused all-to-all and per-head matmul over a ring or a line, in either direction (``in_dim``, ``out_dim``):
        (1, 2) head-sharded -> sequence-sharded, then the matmul (the default; below), or (2, 1) the matmul first,
        then sequence-sharded -> head-sharded (the converse; see ``in_dim``).

        Within each group of G devices along ``cluster_axis``, device q ends with rows [q*S/G, (q+1)*S/G) of every
        source's chunk for all H = G*Hl heads, each head multiplied by its own (K, N) matrix of a replicated weight:

            chunks[p] = chunk(x[p], G, dim=2);  a2a[q] = cat_p(chunks[p][q], dim=1);  out[q] = a2a[q] @ w (per head)

        Port cores send every remote quarter over the fabric straight into the L1 of the compute core that
        multiplies it; compute cores read their weights from DRAM while the rows are in flight.

        Args:
            input_tensor (ttnn.Tensor): (B, Hl, S, K) per device, bfloat16, TILE, DRAM interleaved.
            weight (ttnn.Tensor): (1, H, K, N) replicated, bfloat16 or bfloat8_b, TILE, interleaved.

        Keyword Args:
            cluster_axis (int): mesh axis of the exchange groups (0 or 1).
            resources (ttnn.experimental.AllToAllMatmulResources): from ``ttnn.experimental.all_to_all_matmul_resources``
                with this call's arguments, or with a larger chunk's (more tokens per device) (required).
            topology (ttnn.Topology): of the devices along ``cluster_axis``: ``Ring`` when the fabric wraps that
                axis, ``Linear`` when it does not. Defaults to ``ttnn.Topology.Ring``.
            num_links (int): links per ring direction. Defaults to 2.
            memory_config (ttnn.MemoryConfig, optional): output placement, DRAM or L1 interleaved. Defaults to DRAM
                (in_dim=1, out_dim=2) or L1 (in_dim=2, out_dim=1).
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): defaults to HiFi4, fp32 DEST
                accumulation, no approximation.
            qk_rope_head_dim (int, optional): q-stem mode (the MLA early-Q stem in one call). The input is then the
                unsplit q_b_proj output (1, 1, S, Hl*(K+R)) per device, R = qk_rope_head_dim, K = weight.shape[2]:
                head j's columns [j*(K+R), j*(K+R)+K) go through the exchange + matmul, its R rope columns through
                the same exchange only. DRAM or L1 interleaved input; Ring or Linear, S/G a multiple of 32.
            rope_memory_config (ttnn.MemoryConfig, optional): q-stem mode: rope_seq placement (interleaved).
                Defaults to DRAM.
            in_dim (int): 1 (default) or 2. With ``out_dim``: (1, 2) is the op above; (2, 1) the converse, for the
                chip at ring position r with attn_j the input of ring chip j:
                ``out_r[0, h, T*j + t, :] = attn_j[0, H/G*r + h, t, :] @ weight[0, H/G*r + h, :, :]``.
                Input (1, H, T, L) per device (all heads, its own tokens), bfloat16 ROW_MAJOR, DRAM or L1 interleaved;
                weight (1, H, L, V) with ALL heads, replicated, bfloat8_b TILE DRAM interleaved. Ring or Linear
                topology, num_links 2, output L1 interleaved by default or DRAM interleaved (``memory_config``),
                compute_kernel_config defaults to HiFi2 without fp32 DEST accumulation (fp32_dest_acc_en=True is
                refused), no q-stem. Returns (1, H/G, T*G, V) per device, bfloat8_b, TILE, in ``memory_config``
                (L1 by default). H a multiple of G; T, L and V multiples of 32, V <= 256 (e.g. Kimi K3.1
                (1, 96, 160, 512) x (1, 96, 512, 128), GLM-5.3 (1, 64, 160, 512) x (1, 64, 512, 256)); 4 chips
                along ``cluster_axis``.
            out_dim (int): 2 (default) or 1; see ``in_dim``.
            row_blocks (int): q-stem mode: each device's S/G rows go through the exchange + matmul as this many
                blocks inside the one call, so a block's matmul overlaps the next block's exchange. S/G a multiple
                of 32 * row_blocks. Defaults to 1. Pays on a ring for longer chunks (measured on a 1x4 Blackhole ring,
                q-stem: Kimi K3.1 and GLM-5.3 at 5120 tokens 2; GLM-5.3 at 10240 tokens 4, Kimi K3.1 1 with a DRAM
                input, 2 with an L1 one); not on a line. The converse (in_dim=2, out_dim=1) also takes it: each core
                then holds two row blocks of its output in L1 instead of all T tokens, so larger chunks fit (no faster:
                the converse already streams one token tile row at a time); T/32 a multiple of row_blocks.
            concat_heads (bool): converse only: return this chip's heads concatenated along the width,
                (1, 1, T*G, H/G*V), as ``nlp_concat_heads`` of the per-head output would. Defaults to False.

        Returns:
            ttnn.Tensor: (B, H, S/G, N) per device, the input's dtype, TILE. In q-stem mode a tuple
            (prefix (1, H, S/G, N), rope_seq (1, H, S/G, R)). The converse: (1, H/G, T*G, V), or (1, 1, T*G, H/G*V)
            with ``concat_heads``, bfloat8_b.

        Raises:
            ValueError: inputs that do not fit together (ranks, heads, K, S % G, links, placement, a direction other
                than (1, 2) or (2, 1)), or resources made for other arguments.
            NotImplementedError: an input outside what the op supports (dtype, layout, placement, ring size,
                cluster_axis, num_links, a converse call too large for L1).
            RuntimeError: the fabric payload is smaller than one tile, or the plan does not fit.
        )doc",
        &all_to_all_matmul_any,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("resources"),
        nb::arg("topology") = tt::tt_fabric::Topology::Ring,
        nb::arg("num_links") = 2,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("qk_rope_head_dim") = nb::none(),
        nb::arg("rope_memory_config") = nb::none(),
        nb::arg("in_dim") = 1,
        nb::arg("out_dim") = 2,
        nb::arg("row_blocks") = 1,
        nb::arg("concat_heads") = false);

    ttnn::bind_function<"all_to_all_matmul_resources", "ttnn.experimental.">(
        mod,
        R"doc(
        Allocates the global semaphores that ``ttnn.experimental.all_to_all_matmul`` with these arguments keeps between
        calls and returns them as an
        ``AllToAllMatmulResources``, to pass as ``resources`` to every such call, traced or not. Make it once per set of
        arguments, before ``begin_trace_capture`` (making it writes to the device and synchronizes the mesh, which a
        trace capture refuses). Calls sharing one object must not run concurrently. Resources made for a call site's
        largest chunk (tokens per device) also serve its smaller chunks; a call refuses resources too small for it.

        Takes the call's arguments: ``qk_rope_head_dim`` for a q-stem call, ``in_dim=2, out_dim=1`` for the converse.
        Make them with the ``row_blocks`` of the calls they serve: a plan with more row blocks can need more counters,
        and a call refuses resources that hold too few.
        ``semaphore_buffer_type``: ``ttnn.BufferType.L1`` (default) or ``ttnn.BufferType.L1_SMALL``, for a caller that
        sized its L1_SMALL region (``l1_small_size`` at device open) to hold them; the op only takes their addresses.
        ``core_grid`` (forward only): the cores the calls run on, e.g. one sub-device's (default: every worker core);
        the calls take it from the resources.
        )doc",
        &ttnn::experimental::all_to_all_matmul_resources,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("topology") = tt::tt_fabric::Topology::Ring,
        nb::arg("num_links") = 2,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("qk_rope_head_dim") = nb::none(),
        nb::arg("in_dim") = 1,
        nb::arg("out_dim") = 2,
        nb::arg("row_blocks") = 1,
        nb::arg("semaphore_buffer_type") = tt::tt_metal::BufferType::L1,
        nb::arg("core_grid") = nb::none());
}

}  // namespace ttnn::operations::experimental
