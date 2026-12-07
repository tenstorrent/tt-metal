# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

set(TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_API_HEADERS
    ozaki_matmul.hpp
    device/ozaki_common.hpp
    device/ozaki_slice_b_device_operation_types.hpp
    device/ozaki_slice_b_device_operation.hpp
    device/ozaki_slice_b_program_factory.hpp
    device/ozaki_matmul_device_operation_types.hpp
    device/ozaki_matmul_device_operation.hpp
    device/ozaki_matmul_l1_resident_program_factory.hpp
    device/ozaki_matmul_streaming_program_factory.hpp
)

set(TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_SRCS
    ozaki_matmul.cpp
    device/ozaki_slice_b_device_operation.cpp
    device/ozaki_slice_b_program_factory.cpp
    device/ozaki_matmul_device_operation.cpp
    device/ozaki_matmul_l1_resident_program_factory.cpp
    device/ozaki_matmul_streaming_program_factory.cpp
)

set(TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_NANOBIND_SRCS
    ozaki_matmul_nanobind.cpp
)
