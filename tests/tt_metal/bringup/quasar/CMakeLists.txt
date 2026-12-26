# Quasar bring-up harness: a tt-umd-only gtest binary plus device stubs built with the SFPI compiler.
# It links no Metalium and skips unless TT_METAL_SIMULATOR names a Quasar simulator.

include(sources.cmake)

# Stubs are built at build time, as in tt_metal/fabric/experimental/x280/x280_image.cmake.
# tt_metal/hw publishes the SFPI paths as global properties.
get_property(_qb_sfpi_dir GLOBAL PROPERTY TT_SFPI_DIR)
get_property(_qb_gpp GLOBAL PROPERTY TT_SFPI_GPP)
set(_qb_objcopy "${_qb_sfpi_dir}/compiler/bin/riscv-tt-elf-objcopy")
set(QUASAR_BRINGUP_STUB_DIR "${PROJECT_BINARY_DIR}/test/tt_metal/quasar_bringup_stubs")
set(_qb_stub_src_dir "${CMAKE_CURRENT_SOURCE_DIR}/stubs")
set(_qb_ld "${_qb_stub_src_dir}/stub.ld")
set(_qb_bins "")

# _qb_stub(<name> <cpu> <limit> <sources...> [DEFINES <macros...>]): <name>.elf and <name>.bin in
# QUASAR_BRINGUP_STUB_DIR, each source compiled with -D<macro> for every DEFINES macro. The build fails if <name>.bin is
# larger than <limit>, the name of a byte-count #define in stubs/bringup_layout.h.
macro(_qb_stub name cpu limit)
    cmake_parse_arguments(_qb "" "" "DEFINES" ${ARGN})
    list(TRANSFORM _qb_DEFINES PREPEND "-D" OUTPUT_VARIABLE _qb_defs)
    set(_qb_objs "")
    foreach(_qb_src IN ITEMS ${_qb_UNPARSED_ARGUMENTS})
        cmake_path(GET _qb_src STEM _qb_stem)
        set(_qb_obj "${QUASAR_BRINGUP_STUB_DIR}/obj/${name}_${_qb_stem}.o")
        add_custom_command(
            OUTPUT
                "${_qb_obj}"
            COMMAND
                "${_qb_gpp}" -mcpu=${cpu} -O2 -ffreestanding -nostdlib -nostartfiles ${_qb_defs} -I${_qb_stub_src_dir}
                -MD -MT "${_qb_obj}" -MF "${_qb_obj}.d" -c -o "${_qb_obj}" "${CMAKE_CURRENT_SOURCE_DIR}/${_qb_src}"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/${_qb_src}"
                "${_qb_gpp}"
            DEPFILE "${_qb_obj}.d"
            COMMENT "quasar_bringup: compiling ${_qb_src}"
            VERBATIM
        )
        list(APPEND _qb_objs "${_qb_obj}")
    endforeach()
    add_custom_command(
        OUTPUT
            "${QUASAR_BRINGUP_STUB_DIR}/${name}.elf"
        COMMAND
            "${_qb_gpp}" -mcpu=${cpu} -nostdlib -nostartfiles -Wl,--no-relax -Wl,-T,${_qb_ld} -o
            "${QUASAR_BRINGUP_STUB_DIR}/${name}.elf" ${_qb_objs}
        DEPENDS
            ${_qb_objs}
            "${_qb_ld}"
        COMMENT "quasar_bringup: linking ${name}.elf"
        VERBATIM
    )
    add_custom_command(
        OUTPUT
            "${QUASAR_BRINGUP_STUB_DIR}/${name}.bin"
        COMMAND
            "${_qb_objcopy}" -O binary "${QUASAR_BRINGUP_STUB_DIR}/${name}.elf" "${QUASAR_BRINGUP_STUB_DIR}/${name}.bin"
        COMMAND
            "${CMAKE_COMMAND}" "-DBIN=${QUASAR_BRINGUP_STUB_DIR}/${name}.bin"
            "-DLAYOUT=${_qb_stub_src_dir}/bringup_layout.h" "-DLIMIT=${limit}" -P
            "${_qb_stub_src_dir}/check_stub_size.cmake"
        DEPENDS
            "${QUASAR_BRINGUP_STUB_DIR}/${name}.elf"
            "${_qb_stub_src_dir}/bringup_layout.h"
            "${_qb_stub_src_dir}/check_stub_size.cmake"
        VERBATIM
    )
    list(APPEND _qb_bins "${QUASAR_BRINGUP_STUB_DIR}/${name}.bin")
endmacro()

# CMake-built Quasar objects use tt-qsr64 for DMs and tt-qsr32 for TRISCs (tt_metal/hw/CMakeLists.txt). The DM stub's
# C++ part uses the RoCC builtins, which need tt-qsr64-rocc (llrt/hal/tt-2xx/quasar/qa_hal.cpp).
# Size limits: 4 KiB for the DM stub at L1[0], 1 KiB for each TRISC copy.
_qb_stub(dm_stub tt-qsr64-rocc BRINGUP_STUB_MAX_BYTES stubs/dm_stub.S stubs/dm_stub_modes.cpp)
# qsr.s1 runs the NOC ATT, so its DM stub takes the pinger's operands as ATT addresses (L6_8).
_qb_stub(dm_stub_qsr tt-qsr64-rocc BRINGUP_STUB_MAX_BYTES stubs/dm_stub.S stubs/dm_stub_modes.cpp DEFINES BRINGUP_QSR_S1_STUB)
_qb_stub(trisc_stub tt-qsr32 BRINGUP_TRISC_STUB_MAX_BYTES stubs/trisc_stub.S)
add_custom_target(quasar_bringup_stubs DEPENDS ${_qb_bins})

# Host binary: tt-umd only, no Metalium (precedent: tests/tt_metal/test_utils/CMakeLists.txt).
add_executable(unit_tests_quasar_bringup ${UNIT_TESTS_QUASAR_BRINGUP_SRC})
target_link_libraries(
    unit_tests_quasar_bringup
    PRIVATE
        umd::tt-umd
        hw
        fmt::fmt-header-only
        gtest
        gtest_main
)
target_include_directories(
    unit_tests_quasar_bringup
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/stubs
        ${PROJECT_SOURCE_DIR}/tt_metal
)
target_compile_definitions(unit_tests_quasar_bringup PRIVATE QUASAR_BRINGUP_STUB_DIR="${QUASAR_BRINGUP_STUB_DIR}")
add_dependencies(unit_tests_quasar_bringup quasar_bringup_stubs)
# metal_common_pch, not metal_test_pch: this binary does not link Metalium (see test_utils/CMakeLists.txt).
tt_reuse_precompile_headers(unit_tests_quasar_bringup metal_common_pch)
set_target_properties(
    unit_tests_quasar_bringup
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal
)
add_dependencies(metal_tests unit_tests_quasar_bringup)
