# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The pre-port Python generic_op route of ds41_kv_compressor (f5bc86643e3), kept for the op-level comparison tests
only (models/demos/deepseek_v41_flash_d_p/tests/kvc/test_kvc_native_layer.py, the pre_migration host-perf test).
The model calls ttnn.operations.ds41_kv_compressor.ds41_kv_compressor, the native C++ op."""

from .ds41_kv_compressor_generic import ds41_kv_compressor_generic

__all__ = ["ds41_kv_compressor_generic"]
