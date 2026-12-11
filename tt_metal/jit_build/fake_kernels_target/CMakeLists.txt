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
endif()

function(_tt_apply_riscv_clangd_flags target multilib)
    target_compile_options(
        ${target}
        PRIVATE
            --target=riscv32-unknown-elf
            -march=rv32im
            -mabi=ilp32
            -std=c++20
            -fno-exceptions
            -fno-use-cxa-atexit
            -ferror-limit=0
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
                "SHELL:-isystem ${_SFPI_DIR}/include"
        )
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
    ${TTNN_OPERATION_KERNELS}
)

set(COMPUTE_KERNEL_FILES "")
set(DATAFLOW_KERNEL_FILES "")
foreach(file ${ALL_KERNEL_FILES})
    if(file MATCHES "/(dataflow|dm)/" OR file MATCHES "/(reader|writer|datamovement)[^/]*\\.(cpp|cc)$")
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
    "${_LLK_ROOT}/tests/helpers/include"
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
file(GLOB_RECURSE _LLK_COMMON_FILES "${_LLK_ROOT}/common/*.h")
file(
    GLOB_RECURSE _LLK_TEST_FILES
    "${_LLK_ROOT}/tests/*.h"
    "${_LLK_ROOT}/tests/sources/*.cpp"
)
set(_LLK_WH_TEST_FILES "")
set(_LLK_BH_TEST_FILES "")
set(_LLK_QSR_TEST_FILES "")
foreach(file ${_LLK_TEST_FILES})
    if(file MATCHES "/(sfpi|build|fused_tests)/")
        continue()
    elseif(file MATCHES "quasar")
        list(APPEND _LLK_QSR_TEST_FILES ${file})
    elseif(file MATCHES "blackhole")
        list(APPEND _LLK_BH_TEST_FILES ${file})
    else()
        list(APPEND _LLK_WH_TEST_FILES ${file})
    endif()
endforeach()

file(GLOB_RECURSE _LLK_BH_FILES "${_LLK_ROOT}/tt_llk_blackhole/*.h")
file(GLOB_RECURSE _LLK_QSR_FILES "${_LLK_ROOT}/tt_llk_quasar/*.h")

_tt_add_llk_index_target(
    tt_llk_wormhole_index
    "wh-ilp32"
    FILES ${_LLK_WH_FILES} ${_LLK_COMMON_FILES} ${_LLK_WH_TEST_FILES}
    DEFINES ARCH_WORMHOLE LLK_BOOT_MODE_BRISC
    INCLUDES
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_wormhole_b0/llk_lib"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api"
)

_tt_add_llk_index_target(
    tt_llk_blackhole_index
    "bh-ilp32"
    FILES ${_LLK_BH_FILES} ${_LLK_BH_TEST_FILES}
    DEFINES ARCH_BLACKHOLE LLK_BOOT_MODE_BRISC
    INCLUDES
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc"
        "${_LLK_ROOT}/tt_llk_blackhole/common/inc/sfpu"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib"
        "${_LLK_ROOT}/tt_llk_blackhole/llk_lib/hal"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-1xx/blackhole"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/blackhole/metal/llk_api"
)

_tt_add_llk_index_target(
    tt_llk_quasar_index
    "qsr32-ilp32"
    FILES ${_LLK_QSR_FILES} ${_LLK_QSR_TEST_FILES}
    DEFINES ARCH_QUASAR LLK_BOOT_MODE_TRISC LLK_TRISC_ISOLATE_SFPU
    INCLUDES
        "${_LLK_ROOT}/tt_llk_quasar/common/inc"
        "${_LLK_ROOT}/tt_llk_quasar/llk_lib"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar"
        "${PROJECT_SOURCE_DIR}/tt_metal/hw/ckernels/quasar/metal/llk_api"
)
