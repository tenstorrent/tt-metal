# EXCLUDE_FROM_ALL targets to populate compile_commands.json for device kernels and tt-llk.

# Clear host global compile options so device targets use riscv32 flags only.
set_directory_properties(
    PROPERTIES
        COMPILE_OPTIONS
            ""
)

if(TT_USE_SYSTEM_SFPI)
    set(_SFPI_DIR "/opt/tenstorrent/sfpi")
else()
    set(_SFPI_DIR "${PROJECT_SOURCE_DIR}/runtime/sfpi")
endif()
if(EXISTS "${_SFPI_DIR}/compiler/bin/riscv-tt-elf-g++")
    execute_process(
        COMMAND
            "${_SFPI_DIR}/compiler/bin/riscv-tt-elf-g++" -dumpfullversion
        OUTPUT_VARIABLE _SFPI_GCC_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
else()
    message(WARNING "SFPI not found at ${_SFPI_DIR}; clangd kernel/tt-llk indexing will be incomplete")
endif()

# Generate a clangd-compatible sfpi.h overlay in the build directory:
# 1. Include ckernel.h (when on the include path) before sfpi_classes.h so
#    ::ckernel::instrn_buffer is declared for standalone SFPI headers.
# 2. Move the vInt integral operator templates past class vUInt (SFPI 8.5.0
#    declares vInt(impl_::vMag) and operator+(vInt, T) before vUInt is complete,
#    causing Clang to instantiate vNarrow<vUInt, uint32_t> on an incomplete base).
set(_SFPI_CLANGD_COMPAT_DIR "")
if(EXISTS "${_SFPI_DIR}/include/sfpi.h")
    file(READ "${_SFPI_DIR}/include/sfpi.h" _sfpi_h_content)
    string(
        REPLACE
        "#include \"sfpi_classes.h\"\n"
        "#if __has_include(\"ckernel.h\")\n#include \"ckernel.h\"\n#endif\n#include \"sfpi_classes.h\"\n"
        _sfpi_h_content
        "${_sfpi_h_content}"
    )
    set(_sfpi_vint_op_start
        "template <typename T, typename std::enable_if_t<std::is_integral<T>::value>* = nullptr>\nsfpi_inline vInt operator+ (vInt a, T b)"
    )
    set(_sfpi_vint_op_end "sfpi_inline vInt operator^ (T a, vInt b) { return b ^ a; }\n")
    set(_sfpi_vmag_anchor "using vMag = impl_::vMag;\n")
    string(FIND "${_sfpi_h_content}" "${_sfpi_vint_op_start}" _vint_start_pos)
    string(FIND "${_sfpi_h_content}" "${_sfpi_vint_op_end}" _vint_end_pos)
    string(FIND "${_sfpi_h_content}" "${_sfpi_vmag_anchor}" _vmag_pos)
    if(_vint_start_pos GREATER -1 AND _vint_end_pos GREATER _vint_start_pos AND _vmag_pos GREATER _vint_end_pos)
        string(LENGTH "${_sfpi_vint_op_end}" _vint_end_len)
        math(EXPR _vint_block_end "${_vint_end_pos} + ${_vint_end_len}")
        math(EXPR _vint_block_len "${_vint_block_end} - ${_vint_start_pos}")
        string(SUBSTRING "${_sfpi_h_content}" 0 ${_vint_start_pos} _before)
        string(SUBSTRING "${_sfpi_h_content}" ${_vint_start_pos} ${_vint_block_len} _vint_block)
        string(SUBSTRING "${_sfpi_h_content}" ${_vint_block_end} -1 _after)
        set(_sfpi_h_content "${_before}${_after}")
        string(FIND "${_sfpi_h_content}" "${_sfpi_vmag_anchor}" _vmag_pos2)
        string(LENGTH "${_sfpi_vmag_anchor}" _vmag_len)
        math(EXPR _insert_pos "${_vmag_pos2} + ${_vmag_len}")
        string(SUBSTRING "${_sfpi_h_content}" 0 ${_insert_pos} _head)
        string(SUBSTRING "${_sfpi_h_content}" ${_insert_pos} -1 _tail)
        set(_sfpi_h_content "${_head}\n${_vint_block}${_tail}")
    else()
        message(
            WARNING
            "sfpi.h at ${_SFPI_DIR}/include/sfpi.h does not match the clangd compat anchors; the vInt operator overlay was not applied"
        )
    endif()

    set(_SFPI_CLANGD_COMPAT_DIR "${CMAKE_CURRENT_BINARY_DIR}/sfpi_clangd_compat")
    set(_sfpi_compat_file "${_SFPI_CLANGD_COMPAT_DIR}/sfpi.h")
    file(MAKE_DIRECTORY "${_SFPI_CLANGD_COMPAT_DIR}")
    set(_sfpi_write TRUE)
    if(EXISTS "${_sfpi_compat_file}")
        file(READ "${_sfpi_compat_file}" _existing_sfpi_compat)
        if("${_existing_sfpi_compat}" STREQUAL "${_sfpi_h_content}")
            set(_sfpi_write FALSE)
        endif()
    endif()
    if(_sfpi_write)
        file(WRITE "${_sfpi_compat_file}" "${_sfpi_h_content}")
    endif()
endif()

# RISC-V/SFPI flags for clangd. scripts/build_kernel_clang_tidy_commands.py
# (MCPU_MAP, INT32_OVERRIDES, sfpi_isystem_flags, NOISE_SUPPRESSIONS) is the
# other copy of this translation; update both when SFPI or clang changes.
# Intentional differences: index targets always pass -march=rv32im, while the
# script maps captured *-vector CPUs to rv32imf_zve32f / rv32imf_zve32f_zvl128b,
# and this -Wno list is wider than NOISE_SUPPRESSIONS (clang-tidy keeps those
# diagnostics).
function(_tt_apply_riscv_clangd_flags target multilib)
    set_target_properties(
        ${target}
        PROPERTIES
            COMPILE_WARNING_AS_ERROR
                OFF
    )
    target_compile_options(
        ${target}
        PRIVATE
            --target=riscv32-unknown-elf
            -march=rv32im
            -mabi=ilp32
            -std=c++20
            -fno-exceptions
            -fno-rtti
            -fno-use-cxa-atexit
            -ferror-limit=0
            -Wno-error
            -Wno-cpp
            -Wno-pragma-once-outside-header
            -Wno-unknown-attributes
            -Wno-missing-template-arg-list-after-template-kw
            -Wno-unknown-pragmas
            -Wno-deprecated-declarations
            -Wno-unused-variable
            -Wno-unused-function
            # Match riscv32 GCC/newlib (int32_t == long), required by sfpi.h.
            -U__INT32_TYPE__
            "-D__INT32_TYPE__=long int"
            -U__UINT32_TYPE__
            "-D__UINT32_TYPE__=long unsigned int"
            -U__INT_LEAST32_TYPE__
            "-D__INT_LEAST32_TYPE__=long int"
            -U__UINT_LEAST32_TYPE__
            "-D__UINT_LEAST32_TYPE__=long unsigned int"
    )

    if(DEFINED _SFPI_GCC_VERSION AND EXISTS "${_SFPI_DIR}")
        set(_sfpi_compiler "${_SFPI_DIR}/compiler")
        set(_sfpi_cxx_root "${_sfpi_compiler}/riscv-tt-elf/include/c++/${_SFPI_GCC_VERSION}")
        set(_sfpi_gcc_inc "${_sfpi_compiler}/lib/gcc/riscv-tt-elf/${_SFPI_GCC_VERSION}/include")
        target_compile_options(
            ${target}
            PRIVATE
                -nostdinc++
                -nostdlibinc
                "SHELL:-isystem ${_sfpi_cxx_root}"
                "SHELL:-isystem ${_sfpi_cxx_root}/riscv-tt-elf/${multilib}"
                "SHELL:-isystem ${_sfpi_cxx_root}/backward"
                "SHELL:-isystem ${_sfpi_gcc_inc}"
                "SHELL:-isystem ${_sfpi_compiler}/riscv-tt-elf/include"
        )
        if(_SFPI_CLANGD_COMPAT_DIR)
            target_compile_options(${target} PRIVATE "SHELL:-isystem ${_SFPI_CLANGD_COMPAT_DIR}")
        endif()
        target_compile_options(${target} PRIVATE "SHELL:-isystem ${_SFPI_DIR}/include")
    endif()
endfunction()

# Device kernels (compute and dataflow)

set(ALL_KERNEL_FILES "")
# Legacy test kernels moved from tt_metal/kernels/ to tests/tt_metal/tt_metal/test_kernels/
set(TT_METAL_LEGACY_TEST_KERNELS
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_diff_lengths.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp"
    "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_1.cpp"
)
file(
    GLOB_RECURSE TT_METAL_DISPATCH_KERNELS
    "${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/kernels/*.cpp"
    "${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/kernels/*.cc"
)
file(
    GLOB_RECURSE TT_METAL_FABRIC_KERNELS
    "${PROJECT_SOURCE_DIR}/tt_metal/fabric/impl/kernels/*.cpp"
    "${PROJECT_SOURCE_DIR}/tt_metal/fabric/impl/kernels/*.cc"
)
file(GLOB_RECURSE TT_METAL_SFPI_TEST_KERNELS "${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/test_kernels/sfpi/*.cpp")
file(
    GLOB_RECURSE ALL_EXAMPLE_FILES
    "${PROJECT_SOURCE_DIR}/tt_metal/programming_examples/*.cpp"
    "${PROJECT_SOURCE_DIR}/tt_metal/programming_examples/*.cc"
)
set(TT_METAL_EXAMPLE_KERNELS "")
foreach(file ${ALL_EXAMPLE_FILES})
    if(file MATCHES ".*/kernels/")
        list(APPEND TT_METAL_EXAMPLE_KERNELS ${file})
    endif()
endforeach()

file(
    GLOB_RECURSE ALL_TTNN_FILES
    "${PROJECT_SOURCE_DIR}/ttnn/cpp/ttnn/operations/*.cpp"
    "${PROJECT_SOURCE_DIR}/ttnn/cpp/ttnn/operations/*.cc"
)
set(TTNN_OPERATION_KERNELS "")
foreach(file ${ALL_TTNN_FILES})
    if(file MATCHES ".*/kernels/|.*/kernels_ng/|.*/kernels_dfb/")
        list(APPEND TTNN_OPERATION_KERNELS ${file})
    endif()
endforeach()

list(
    APPEND
    ALL_KERNEL_FILES
    ${TT_METAL_LEGACY_TEST_KERNELS}
    ${TT_METAL_DISPATCH_KERNELS}
    ${TT_METAL_FABRIC_KERNELS}
    ${TT_METAL_SFPI_TEST_KERNELS}
    ${TT_METAL_EXAMPLE_KERNELS}
    ${TTNN_OPERATION_KERNELS}
)
list(REMOVE_DUPLICATES ALL_KERNEL_FILES)

# IDE-only heuristic, not the JIT processor role. Dataflow when the path
# contains dataflow/, dm/, dispatch/kernels/, or fabric/impl/kernels/, or when
# the file is outside compute/ and its name contains reader, writer, or
# datamovement. Everything else is compute.
#
# Limits (also in tech_reports/code-indexing/kernel-code-indexing.md):
# - A dataflow kernel that does not match (for example copy_tiles.cpp) is
#   indexed as COMPILE_FOR_TRISC.
# - Every dataflow kernel is indexed as COMPILE_FOR_BRISC, so NCRISC-only
#   paths stay inactive.
# - Every compute kernel is indexed as TRISC_MATH, so unpack and pack paths
#   stay inactive.
set(COMPUTE_KERNEL_FILES "")
set(DATAFLOW_KERNEL_FILES "")
foreach(file ${ALL_KERNEL_FILES})
    if(
        file
            MATCHES
            "/(dataflow|dm|dispatch/kernels|fabric/impl/kernels)/"
        OR (
            NOT file
                MATCHES
                "/compute/"
            AND file
                MATCHES
                "(reader|writer|datamovement)[^/]*\\.(cpp|cc)$"
        )
    )
        list(APPEND DATAFLOW_KERNEL_FILES ${file})
    else()
        list(APPEND COMPUTE_KERNEL_FILES ${file})
    endif()
endforeach()

list(LENGTH ALL_KERNEL_FILES ALL_KERNEL_FILES_LEN)
message(STATUS "Found ${ALL_KERNEL_FILES_LEN} kernel files for clangd indexing")

if(NOT DEFINED ARCH_NAME)
    set(ARCH_NAME "wormhole_b0")
endif()
string(TOLOWER "${ARCH_NAME}" ARCH_NAME_LOWER)

if(ARCH_NAME_LOWER MATCHES "blackhole")
    set(ARCH_NAME_PREFIX "blackhole")
    set(_KERNEL_MULTILIB "bh-ilp32")
    set(_KERNEL_ARCH_DEFINES
        ARCH_BLACKHOLE
        NUM_DRAM_BANKS=8
        LOG_BASE_2_OF_NUM_DRAM_BANKS=3
        NUM_L1_BANKS=140
        LOG_BASE_2_OF_NUM_L1_BANKS=7
    )
    set(_KERNEL_ARCH_INCLUDES
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal"
    )
else()
    set(ARCH_NAME_LOWER "wormhole_b0")
    set(ARCH_NAME_PREFIX "wormhole")
    set(_KERNEL_MULTILIB "wh-ilp32")
    set(_KERNEL_ARCH_DEFINES
        ARCH_WORMHOLE
        NUM_DRAM_BANKS=12
        LOG_BASE_2_OF_NUM_DRAM_BANKS=4
        NUM_L1_BANKS=64
        LOG_BASE_2_OF_NUM_L1_BANKS=6
    )
    set(_KERNEL_ARCH_INCLUDES
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines"
    )
endif()

set(_KERNEL_COMMON_INCLUDES
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/ttnn"
    "${PROJECT_SOURCE_DIR}/ttnn/cpp"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx"
    "${PROJECT_SOURCE_DIR}/tt_metal/hostdevcommon/api"
    "${PROJECT_SOURCE_DIR}/tt_metal/api"
    "${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/firmware/src"
    ${_KERNEL_ARCH_INCLUDES}
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/${ARCH_NAME_LOWER}/metal/common"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/${ARCH_NAME_LOWER}/metal/llk_api"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/${ARCH_NAME_LOWER}/metal/llk_api/llk_sfpu"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/${ARCH_NAME_LOWER}/metal/llk_io"
    "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/common"
    "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tools/include"
    "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tt_llk_${ARCH_NAME_LOWER}/common/inc"
    "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tt_llk_${ARCH_NAME_LOWER}/common/inc/sfpu"
    "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tt_llk_${ARCH_NAME_LOWER}/llk_lib"
)

set(_KERNEL_COMMON_DEFINES
    PCIE_NOC_X=0
    PCIE_NOC_Y=3
    TENSIX_FIRMWARE
    LOCAL_MEM_EN=0
    ROUTING_FW_ENABLED
    KERNEL_BUILD
    NOC_INDEX=0
    NOC_MODE=0
    PROCESSOR_INDEX=0
    PROGRAMMABLE_CORE_TYPE=0
    DISPATCH_MESSAGE_ADDR=0
    DATA_FORMATS_DEFINED=1
    "KERNEL_COMPILE_TIME_ARGS=1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1"
    ${_KERNEL_ARCH_DEFINES}
)

# Compute (TRISC) kernels
add_library(jit_kernels_index OBJECT EXCLUDE_FROM_ALL ${COMPUTE_KERNEL_FILES})
_tt_apply_riscv_clangd_flags(jit_kernels_index "${_KERNEL_MULTILIB}")
target_include_directories(jit_kernels_index PRIVATE ${_KERNEL_COMMON_INCLUDES})
target_compile_options(jit_kernels_index PRIVATE "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/fake_jit_prelude.h")
target_compile_definitions(
    jit_kernels_index
    PRIVATE
        ${_KERNEL_COMMON_DEFINES}
        COMPILE_FOR_TRISC=1
        TRISC_MATH=1
        UCK_CHLKC_MATH=1
        NAMESPACE=chlkc_math
)

# Dataflow (BRISC/NCRISC) kernels
if(DATAFLOW_KERNEL_FILES)
    add_library(jit_dataflow_kernels_index OBJECT EXCLUDE_FROM_ALL ${DATAFLOW_KERNEL_FILES})
    _tt_apply_riscv_clangd_flags(jit_dataflow_kernels_index "${_KERNEL_MULTILIB}")
    target_include_directories(jit_dataflow_kernels_index PRIVATE ${_KERNEL_COMMON_INCLUDES})
    target_compile_options(
        jit_dataflow_kernels_index
        PRIVATE
            "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/fake_jit_prelude.h"
    )
    target_compile_definitions(
        jit_dataflow_kernels_index
        PRIVATE
            ${_KERNEL_COMMON_DEFINES}
            COMPILE_FOR_BRISC=1
            ENABLE_FP32_DEST_ACC=0
    )
endif()

# tt-llk headers (per architecture)

set(_LLK_ROOT "${PROJECT_SOURCE_DIR}/tt_metal/tt-llk")
set(_LLK_COMMON_INCLUDES
    "${_LLK_ROOT}/common"
    "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc"
)
set(_LLK_COMMON_DEFINES
    ENV_LLK_INFRA
    TENSIX_FIRMWARE
    COMPILE_FOR_TRISC=1
    LLK_TRISC_UNPACK
    LLK_TRISC_MATH
    LLK_TRISC_PACK
    ENABLE_LLK_ASSERT
    RUNTIME_FORMATS
)

function(_tt_add_llk_index_target target multilib)
    cmake_parse_arguments(ARG "" "" "FILES;DEFINES;INCLUDES" ${ARGN})
    if(NOT ARG_FILES)
        return()
    endif()
    # Treat headers as CXX so CMake exports per-header entries in compile_commands.json.
    set_source_files_properties(
        ${ARG_FILES}
        PROPERTIES
            LANGUAGE
                CXX
    )
    add_library(${target} OBJECT EXCLUDE_FROM_ALL ${ARG_FILES})
    _tt_apply_riscv_clangd_flags(${target} "${multilib}")
    target_include_directories(
        ${target}
        PRIVATE
            ${_LLK_COMMON_INCLUDES}
            ${ARG_INCLUDES}
    )
    target_compile_definitions(
        ${target}
        PRIVATE
            ${_LLK_COMMON_DEFINES}
            ${ARG_DEFINES}
    )
endfunction()

file(GLOB_RECURSE _LLK_WH_FILES "${_LLK_ROOT}/tt_llk_wormhole_b0/*.h")
# common/*.h is indexed only on the Wormhole target. clangd binds a header to
# one compile command, so Blackhole/Quasar ARCH_* branches in tt-llk/common
# stay inactive. Per-arch trees have their own targets below.
file(GLOB_RECURSE _LLK_COMMON_FILES "${_LLK_ROOT}/common/*.h")
file(GLOB_RECURSE _LLK_BH_FILES "${_LLK_ROOT}/tt_llk_blackhole/*.h")
file(GLOB_RECURSE _LLK_QSR_FILES "${_LLK_ROOT}/tt_llk_quasar/*.h")

_tt_add_llk_index_target(
    tt_llk_wormhole_index
    "wh-ilp32"
    FILES ${_LLK_WH_FILES} ${_LLK_COMMON_FILES}
    DEFINES ARCH_WORMHOLE LLK_BOOT_MODE_BRISC
    INCLUDES
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/llk_lib"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu"
)

_tt_add_llk_index_target(
    tt_llk_blackhole_index
    "bh-ilp32"
    FILES ${_LLK_BH_FILES}
    DEFINES ARCH_BLACKHOLE LLK_BOOT_MODE_BRISC
    INCLUDES
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc"
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib/hal"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu"
)

_tt_add_llk_index_target(
    tt_llk_quasar_index
    "qsr32-ilp32"
    FILES ${_LLK_QSR_FILES}
    DEFINES ARCH_QUASAR LLK_BOOT_MODE_TRISC LLK_TRISC_ISOLATE_SFPU
    INCLUDES
        "${_LLK_ROOT}/tt_llk_quasar/common/inc"
        "${_LLK_ROOT}/tt_llk_quasar/llk_lib"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/tt-2.0.3/meta"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu"
)

# tt_metal/hw/ckernels headers (LLK API and SFPI/SFPU kernels per architecture)

function(_tt_add_hw_ckernels_index_target target multilib)
    cmake_parse_arguments(ARG "" "SFPU_TYPES_HEADER" "FILES;DEFINES;INCLUDES" ${ARGN})
    if(NOT ARG_FILES)
        return()
    endif()
    set_source_files_properties(
        ${ARG_FILES}
        PROPERTIES
            LANGUAGE
                CXX
    )
    if(ARG_SFPU_TYPES_HEADER)
        foreach(file ${ARG_FILES})
            if(file MATCHES "/llk_sfpu/")
                set_source_files_properties(
                    "${file}"
                    PROPERTIES
                        COMPILE_OPTIONS
                            "-include;${ARG_SFPU_TYPES_HEADER}"
                )
            endif()
        endforeach()
    endif()
    add_library(${target} OBJECT EXCLUDE_FROM_ALL ${ARG_FILES})
    _tt_apply_riscv_clangd_flags(${target} "${multilib}")
    target_compile_options(${target} PRIVATE "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/fake_ckernels_prelude.h")
    target_include_directories(
        ${target}
        PRIVATE
            "${PROJECT_SOURCE_DIR}/tt_metal/api"
            "${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium"
            "${PROJECT_SOURCE_DIR}/tt_metal/hostdevcommon/api"
            "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc"
            "${_LLK_ROOT}/common"
            "${_LLK_ROOT}/tools/include"
            ${ARG_INCLUDES}
    )
    target_compile_definitions(
        ${target}
        PRIVATE
            TENSIX_FIRMWARE
            KERNEL_BUILD
            COMPILE_FOR_TRISC=1
            TRISC_MATH=1
            UCK_CHLKC_MATH=1
            NAMESPACE=chlkc_math
            LOCAL_MEM_EN=0
            DATA_FORMATS_DEFINED=1
            NOC_INDEX=0
            NOC_MODE=0
            PROCESSOR_INDEX=0
            PROGRAMMABLE_CORE_TYPE=0
            ${ARG_DEFINES}
    )
endfunction()

file(GLOB_RECURSE _CKERNELS_WH_FILES "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/*.h")
file(GLOB_RECURSE _CKERNELS_BH_FILES "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/*.h")
file(GLOB_RECURSE _CKERNELS_QSR_FILES "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/*.h")

_tt_add_hw_ckernels_index_target(
    hw_ckernels_wormhole_index
    "wh-ilp32"
    FILES ${_CKERNELS_WH_FILES}
    SFPU_TYPES_HEADER "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu_types.h"
    DEFINES
        ARCH_WORMHOLE
        NUM_DRAM_BANKS=12
        LOG_BASE_2_OF_NUM_DRAM_BANKS=4
        NUM_L1_BANKS=64
        LOG_BASE_2_OF_NUM_L1_BANKS=6
    INCLUDES
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/common"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_io"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/llk_lib"
)

_tt_add_hw_ckernels_index_target(
    hw_ckernels_blackhole_index
    "bh-ilp32"
    FILES ${_CKERNELS_BH_FILES}
    SFPU_TYPES_HEADER "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu_types.h"
    DEFINES
        ARCH_BLACKHOLE
        NUM_DRAM_BANKS=8
        LOG_BASE_2_OF_NUM_DRAM_BANKS=3
        NUM_L1_BANKS=140
        LOG_BASE_2_OF_NUM_L1_BANKS=7
    INCLUDES
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/common"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_io"
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc"
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib/hal"
)

_tt_add_hw_ckernels_index_target(
    hw_ckernels_quasar_index
    "qsr32-ilp32"
    FILES ${_CKERNELS_QSR_FILES}
    DEFINES ARCH_QUASAR
    INCLUDES
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar/noc"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/tt-2.0.3/meta"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/common"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_api"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_io"
        "${_LLK_ROOT}/tt_llk_quasar/common/inc"
        "${_LLK_ROOT}/tt_llk_quasar/llk_lib"
)
