// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Python bindings of the derived bring-up ops (INDEX.md): ttnn._ttnn.operations.bringup, re-exported as
// ttnn.bringup. fork_op.py adds one declaration and one call per fork between the markers.

#include <nanobind/nanobind.h>

namespace nb = nanobind;

// BEGIN FORKED OPS (fork_op.py)
namespace ttnn::operations::bringup::moe_grouped_topk::detail {
void bind_moe_grouped_topk(nb::module_& mod);
}
namespace ttnn::operations::bringup {
void bind_sdpa(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_unified_routed_expert_ffn(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_moe_fused_swiglu(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_post_combine_reduce(nb::module_& mod);
}
namespace ttnn::operations::bringup {
void bind_routing_metadata(nb::module_& mod);
}
namespace ttnn::operations::bringup {
void bind_grouped_matmul(nb::module_& mod);
}
namespace ttnn::operations::bringup {
void bind_routed_combine(nb::module_& mod);
}
// END FORKED OPS (fork_op.py)

namespace ttnn::bringup {

void py_module([[maybe_unused]] nb::module_& mod) {  // unused until the first fork registers
    // BEGIN FORKED OPS (fork_op.py)
    ::ttnn::operations::bringup::moe_grouped_topk::detail::bind_moe_grouped_topk(mod);
    ::ttnn::operations::bringup::bind_sdpa(mod);
    ::ttnn::operations::bringup::detail::bind_unified_routed_expert_ffn(mod);
    ::ttnn::operations::bringup::detail::bind_moe_fused_swiglu(mod);
    ::ttnn::operations::bringup::detail::bind_post_combine_reduce(mod);
    ::ttnn::operations::bringup::bind_routing_metadata(mod);
    ::ttnn::operations::bringup::bind_grouped_matmul(mod);
    ::ttnn::operations::bringup::bind_routed_combine(mod);
    // END FORKED OPS (fork_op.py)
}

}  // namespace ttnn::bringup
