// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Python bindings of deepseek_v41_flash_d_p's forks: the nanobind submodule ttnn._ttnn.operations.bringup.ds41
// (bringup_nanobind.cpp makes it), attached as ttnn.bringup.ds41. fork_op.py adds one declaration and one call per fork
// between the markers.

#include <nanobind/nanobind.h>

namespace nb = nanobind;

// BEGIN FORKED OPS (fork_op.py)
namespace ttnn::operations::bringup::ds41::detail {
void bind_rotary_embedding_indexed(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::embedding {
void bind_embedding(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::detail {
void bind_update_padded_kv_cache(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::topk_large_indices::detail {
void bind_topk_large_indices(nb::module_& mod);
}
// END FORKED OPS (fork_op.py)

namespace ttnn::bringup::ds41 {

void py_module(nb::module_& mod) {
    // BEGIN FORKED OPS (fork_op.py)
    ::ttnn::operations::bringup::ds41::detail::bind_rotary_embedding_indexed(mod);
    ::ttnn::operations::bringup::ds41::embedding::bind_embedding(mod);
    ::ttnn::operations::bringup::ds41::detail::bind_update_padded_kv_cache(mod);
    ::ttnn::operations::bringup::ds41::topk_large_indices::detail::bind_topk_large_indices(mod);
    // END FORKED OPS (fork_op.py)
}

}  // namespace ttnn::bringup::ds41
