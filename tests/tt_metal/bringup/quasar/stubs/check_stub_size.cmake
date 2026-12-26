# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Fails the build when a stub .bin is larger than its limit, the #define LIMIT in LAYOUT (bringup_layout.h). The .bin is
# removed first, so the next build fails again instead of keeping it.
# Usage: cmake -DBIN=<stub .bin> -DLAYOUT=<bringup_layout.h> -DLIMIT=<#define name> -P check_stub_size.cmake

file(STRINGS "${LAYOUT}" _define REGEX "^#define ${LIMIT} ")
string(REGEX REPLACE "^#define ${LIMIT} +" "" _limit "${_define}")
if(NOT _limit MATCHES "^(0x[0-9A-Fa-f]+|[0-9]+)$")
    message(FATAL_ERROR "${LAYOUT} has no numeric #define ${LIMIT}")
endif()
math(EXPR _limit "${_limit}")
file(SIZE "${BIN}" _size)
if(_size GREATER _limit)
    file(REMOVE "${BIN}")
    message(FATAL_ERROR "${BIN} is ${_size} B, over its ${_limit} B limit (${LIMIT} in ${LAYOUT})")
endif()
