# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The frozen generic_op route test_ds41_kv_compressor_host_perf.py compares against (native_migrate provided it
at port time): the pre-port Python route kept in the tree, ttnn.operations.ds41_kv_compressor.generic."""

from ttnn.operations.ds41_kv_compressor.generic import ds41_kv_compressor_generic as ds41_kv_compressor

__all__ = ["ds41_kv_compressor"]
