cmake_minimum_required(VERSION 3.25...4.2)

# Forgetting to clone submodules is a common omission and results in a poor error message
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tt_metal/third_party/umd/CMakeLists.txt")
    message(FATAL_ERROR "Missing submodules.  Run: git submodule update --init --recursive")
endif()

# Clear any compile options that may have been set by consuming projects that have leaked.
set_directory_properties(
    PROPERTIES
        COMPILE_OPTIONS
            ""
)

############################################
# Project setup
############################################

# For single-config generators, default to RelWithDebInfo if unspecified
get_property(isMultiConfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT isMultiConfig)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type")
endif()

list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(version)
ParseGitDescribe()
project(
    Metalium
    VERSION ${VERSION_NUMERIC}
    DESCRIPTION "Tenstorrent Metalium"
    HOMEPAGE_URL "https://github.com/tenstorrent/tt-metal"
    LANGUAGES
        C # Some of the jit-build files are plain C
        CXX
)
message(STATUS "Metalium version: ${PROJECT_VERSION}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
GenerateVersionHeader()
AddVersionHeaderTarget()

include(project_options)

# Augment CMake's built-in per-config flags rather than replacing them wholesale.
# Using set(CMAKE_CXX_FLAGS_<CONFIG> ...) overwrites the variable entirely, silently
# discarding toolchain-file settings and CMake defaults.  add_compile_options() with
# config generators appends cleanly and composes correctly with toolchain files
#
# Flags already provided by CMake defaults and therefore omitted here:
#   Debug:          -O0 -g
#   RelWithDebInfo: -O2 -g -DNDEBUG  (we keep -O3 below to preserve existing behaviour)
add_compile_options(
    # Richer debug info: include macro definitions and use GNU pubnames for faster GDB lookup
    "$<$<CONFIG:Debug,RelWithDebInfo>:-g3>"
    "$<$<CONFIG:Debug,RelWithDebInfo>:-ggnu-pubnames>"
    # Keep frame pointers for profiling and stack unwinding in non-Release builds
    "$<$<CONFIG:Debug,RelWithDebInfo>:-fno-omit-frame-pointer>"
    "$<$<BOOL:${ENABLE_TRACY}>:-fno-omit-frame-pointer>"
    # Non-standard DEBUG macro (CMake convention is absence of NDEBUG, but this preserves
    # existing behaviour for code that gates on #ifdef DEBUG).
    # Restricted to CXX: the original set(CMAKE_CXX_FLAGS_DEBUG …) never applied to C, and
    # some C sources in third_party redefine DEBUG as a function-like macro which would
    # conflict with -DDEBUG=1 and produce a -Wmacro-redefined error.
    "$<$<AND:$<CONFIG:Debug,RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-DDEBUG>"
    # RelWithDebInfo: restore -O3 to match previous behaviour (CMake default is -O2)
    "$<$<CONFIG:RelWithDebInfo>:-O3>"
)

# Defining build types is the purview of the top-level project
if(PROJECT_IS_TOP_LEVEL)
    include(sanitizers)
endif()

if(${PROJECT_SOURCE_DIR} STREQUAL ${PROJECT_BINARY_DIR})
    message(
        FATAL_ERROR
        "CMake generation is not allowed within source directory!! Please set a build folder with '-B'!!"
    )
endif()

if(DEFINED CMAKE_TOOLCHAIN_FILE AND CMAKE_TOOLCHAIN_FILE)
    message(STATUS "CMAKE_TOOLCHAIN_FILE: ${CMAKE_TOOLCHAIN_FILE}")
else()
    message(STATUS "CMAKE_TOOLCHAIN_FILE is not set.")
endif()

include(unity)
include(clang-tidy)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# CMake 3.19: "smartly dropping dependencies of static and object libraries"
set(CMAKE_OPTIMIZE_DEPENDENCIES TRUE)

if(NOT ENABLE_LIBCXX)
    # required when linking with libstdc++ with clang and gcc
    add_compile_options($<$<COMPILE_LANG_AND_ID:CXX,Clang>:-fsized-deallocation>)
endif()

include(CTest)

get_property(isMultiConfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

# Global settings if we're the top-level project
if(PROJECT_IS_TOP_LEVEL)
    set_property(
        GLOBAL
        PROPERTY
            GLOBAL_DEPENDS_NO_CYCLES
                TRUE
    )

    if(ENABLE_CCACHE)
        include(ccache)
    endif()
endif()

include(compilers)
CHECK_COMPILERS()

include(linking)

# We're not currently using C++20 modules, so don't bother scanning for them
set(CMAKE_CXX_SCAN_FOR_MODULES FALSE)

# Promote all IMPORTED targets discovered by find_package() to a GLOBAL scope
set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL TRUE)

# Suppress all "-- Installing:" messages during install steps (e.g. cmake --install / target install)
set(CMAKE_INSTALL_MESSAGE NEVER)

############################################################################################################################
# Project Options
#   The following options and their defaults impact what artifacts get built
############################################################################################################################
message(STATUS "ENABLE_LIBCXX: ${ENABLE_LIBCXX}")
message(STATUS "Build shared libs: ${BUILD_SHARED_LIBS}")
message(STATUS "Build Python bindings: ${WITH_PYTHON_BINDINGS}")
message(STATUS "Build Programming Examples: ${BUILD_PROGRAMMING_EXAMPLES}")
message(STATUS "Build TT METAL Tests: ${TT_METAL_BUILD_TESTS}")
message(STATUS "Build TTNN Tests: ${TTNN_BUILD_TESTS}")
message(STATUS "Build with Unity builds: ${TT_UNITY_BUILDS}")
message(STATUS "Build with LTO: ${TT_LTO_ENABLED}")
message(STATUS "Build with Shared TTNN Sublibraries: ${ENABLE_TTNN_SHARED_SUBLIBS}")
message(STATUS "Build with LightMetal Trace Enabled: ${TT_ENABLE_LIGHT_METAL_TRACE}")
message(STATUS "Build with Multihost Distributed Compute: ${ENABLE_DISTRIBUTED}")

############################################################################################################################

if(ENABLE_BUILD_TIME_TRACE)
    if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
        message(STATUS "Adding compile option: -ftime-trace")
        add_compile_options("-ftime-trace")
    else()
        message(FATAL_ERROR "ENABLE_BUILD_TIME_TRACE is only supported with Clang")
    endif()
endif()

# Top-level target to build all generated files
# Useful for eg: ensuring all files exist before linting
add_custom_target(all_generated_files)

include(CPM)
add_subdirectory(third_party SYSTEM)
add_subdirectory(tt_metal/third_party SYSTEM)
if(TARGET umd_all_generated_files)
    add_dependencies(all_generated_files umd_all_generated_files)
endif()

option(TT_METAL_SKIP_LINKING "Replace the linker with a no-op touch for clang-tidy builds" OFF)
if(TT_METAL_SKIP_LINKING)
    set(CMAKE_CXX_LINK_EXECUTABLE "cmake -E touch <TARGET>")
    set(CMAKE_C_LINK_EXECUTABLE "cmake -E touch <TARGET>")
    set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)
endif()

############################################################################################################################
# Constructing interface libs for common compiler flags, header directories, and libraries
#   These interface libs are linked with PUBLIC scope at lowest common target (tt_metal/common) and at tt_metal_libs level
#   in order to propagate to the rest of tt_metal, tt_eager, etc.
############################################################################################################################
add_library(metal_common_libs INTERFACE)
target_link_libraries(
    metal_common_libs
    INTERFACE
        dl
        pthread
        hwloc
        numa
)

# Enable all warnings and treat them as errors by default
if(NOT DEFINED CMAKE_COMPILE_WARNING_AS_ERROR)
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
endif()

set(TT_X86_MARCH "x86-64-v3" CACHE STRING "x86_64 architecture passed to -march")

# TT_METAL_DEPRECATION_WARNINGS=ON reports deprecated calls as warnings that never become errors,
# so the full project still builds with CMAKE_COMPILE_WARNING_AS_ERROR on.
if(TT_METAL_DEPRECATION_WARNINGS)
    # The same pair tt-train uses for its own target.
    set(_deprecated_declarations_flags
        -Wdeprecated-declarations
        -Wno-error=deprecated-declarations
    )
else()
    set(_deprecated_declarations_flags -Wno-deprecated-declarations)
endif()

add_compile_options(
    "$<$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>:-march=${TT_X86_MARCH}>"
    -fPIC
    -pipe # use pipes instead of tmp files
    -fvisibility-inlines-hidden
    -Wall
    "$<$<CXX_COMPILER_ID:Clang>:-Wconditional-uninitialized>"
    # The following list is not indicative of what we _desire_ only the status quo to build.
    # Deprecated-declaration diagnostics are suppressed unless TT_METAL_DEPRECATION_WARNINGS is ON.
    ${_deprecated_declarations_flags}
    "$<$<CXX_COMPILER_ID:Clang>:SHELL:-Xclang -fno-pch-timestamp>" # ccache-friendly PCH flag
    "$<$<CXX_COMPILER_ID:GNU>:-fpch-preprocess>" # ccache-friendly PCH flag
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-array-bounds>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-deprecated>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-int-in-bool-context>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-non-template-friend>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-restrict>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-sign-compare>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-strict-aliasing>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-stringop-overflow>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-stringop-overread>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-unused-local-typedefs>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-pessimizing-move>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-dangling-reference>"
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-overloaded-virtual>"
)

# Planned to be temporary, remove later.
if(TT_ENABLE_LIGHT_METAL_TRACE)
    add_compile_definitions(TT_ENABLE_LIGHT_METAL_TRACE=1)
else()
    add_compile_definitions(TT_ENABLE_LIGHT_METAL_TRACE=0)
endif()

# Control compile time logging for TT_METAL - needs to be set before PCH compilation
if(NOT DEFINED TT_METAL_ENABLE_LOGGING)
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        set(_default_enable_logging OFF)
    else()
        set(_default_enable_logging ON)
    endif()
endif()
option(
    TT_METAL_ENABLE_LOGGING
    "Enables inclusion of log_trace and log_debug into the binary."
    ${_default_enable_logging}
)
if(TT_METAL_ENABLE_LOGGING)
    add_compile_definitions(SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_TRACE)
endif()

include(GNUInstallDirs)
# GNUInstallDirs takes PROJECT_DIR verbatim, but directories should always be lowercase
string(TOLOWER ${PROJECT_NAME} PROJECT_NAME_LOWER)
string(REPLACE ${PROJECT_NAME} ${PROJECT_NAME_LOWER} CMAKE_INSTALL_DOCDIR ${CMAKE_INSTALL_DOCDIR})

if(ENABLE_CODE_TIMERS)
    add_compile_definitions(TT_ENABLE_CODE_TIMERS)
endif()

# Descriptor cache-hit fast-path parity check: on every fast-path hit, rebuild the descriptor and
# assert the patched runtime args + CB addresses match a full rebuild. A debug/CI regression net for
# incomplete in-place re-application (SDXL silu / MorehAdamW). OFF by default (per-hit rebuild cost).
# The check is compiled only in ttnn (mesh_device_operation_adapter.hpp), so the
# TT_DESCRIPTOR_PATCHING_PARITY_CHECK definition is scoped to the ttnn target in ttnn/CMakeLists.txt
# rather than applied globally.
option(
    ENABLE_DESCRIPTOR_PATCHING_PARITY_CHECK
    "Assert descriptor cache-hit fast-path parity against a full rebuild (debug/CI)."
    OFF
)

add_library(metal_common_pch STATIC)
add_library(TT::CommonPCH ALIAS metal_common_pch)
file(GENERATE OUTPUT metal_common_pch.cpp CONTENT "/*dummy pch file*/\n")
target_sources(metal_common_pch PRIVATE metal_common_pch.cpp)

target_precompile_headers(
    metal_common_pch
    PUBLIC
        <fmt/core.h>
        <fmt/format.h>
        <nlohmann/json.hpp>
        <algorithm>
        <array>
        <chrono>
        <cstddef>
        <cstdint>
        <fstream>
        <functional>
        <map>
        <memory>
        <mutex>
        <optional>
        <set>
        <sstream>
        <thread>
        <tuple>
        <unordered_map>
        <unordered_set>
        <variant>
        <vector>
)

target_link_libraries(
    metal_common_pch
    PRIVATE
        nlohmann_json::nlohmann_json
        fmt::fmt-header-only
)
if(COMMAND tt_configure_ccache_for_pch)
    tt_configure_ccache_for_pch(metal_common_pch)
endif()

############################################################################################################################
# Build subdirectories
############################################################################################################################

include(helper_functions)
add_subdirectory(tt_stl)

add_subdirectory(tools)
add_subdirectory(tt_metal)
add_subdirectory(ttnn)
if(TT_METAL_BUILD_TESTS OR TTNN_BUILD_TESTS)
    add_subdirectory(${PROJECT_SOURCE_DIR}/tests)
endif()

# Generate unified host + device compile_commands.json and symlink to repo root for clangd
if(CMAKE_EXPORT_COMPILE_COMMANDS)
    get_property(_clangd_sfpi_dir GLOBAL PROPERTY TT_SFPI_DIR)
    get_property(_clangd_sfpi_gcc_version GLOBAL PROPERTY TT_SFPI_GCC_VERSION)
    if(NOT _clangd_sfpi_dir OR NOT _clangd_sfpi_gcc_version)
        message(FATAL_ERROR "TT_SFPI_DIR/TT_SFPI_GCC_VERSION not exported by tt_metal/hw")
    endif()
    set(_clangd_arch "${ARCH_NAME}")
    if(NOT _clangd_arch)
        set(_clangd_arch "wormhole_b0")
    endif()
    set(_clangd_cdb "${CMAKE_BINARY_DIR}/compile_commands_clangd.json")
    file(RELATIVE_PATH _clangd_cdb_rel "${PROJECT_SOURCE_DIR}" "${_clangd_cdb}")
    if(_clangd_cdb_rel MATCHES "^\\.\\.")
        set(_clangd_cdb_target "${_clangd_cdb}")
    else()
        set(_clangd_cdb_target "${_clangd_cdb_rel}")
    endif()
    add_custom_target(
        clangd_setup
        COMMAND
            python3 "${PROJECT_SOURCE_DIR}/scripts/generate_clangd_compile_commands.py" --repo-root
            "${PROJECT_SOURCE_DIR}" --host-cdb "${CMAKE_BINARY_DIR}/compile_commands.json" --output "${_clangd_cdb}"
            --compiler "${CMAKE_CXX_COMPILER}" --sfpi-dir "${_clangd_sfpi_dir}" --sfpi-gcc-version
            "${_clangd_sfpi_gcc_version}" --arch "${_clangd_arch}"
        COMMAND
            ${CMAKE_COMMAND} -E rm -f "${PROJECT_SOURCE_DIR}/compile_commands.json"
        COMMAND
            ${CMAKE_COMMAND} -E create_symlink "${_clangd_cdb_target}" "${PROJECT_SOURCE_DIR}/compile_commands.json"
        DEPENDS
            all_generated_files
        COMMENT "Generating clangd compile_commands.json -> ${_clangd_cdb_target}"
    )
    add_custom_target(
        clangd_verify
        COMMAND
            python3 "${PROJECT_SOURCE_DIR}/scripts/verify_clangd_setup.py" --repo-root "${PROJECT_SOURCE_DIR}"
            --compile-commands "${PROJECT_SOURCE_DIR}/compile_commands.json"
        DEPENDS
            clangd_setup
        COMMENT "Verifying clangd compile_commands.json"
    )
endif()

############################################################################################################################
# Install targets for build artifacts and nanobinds
# For top level install: cmake --build build --target install  or  make/ninja install -C build
############################################################################################################################
# Install for build artifacts that will upload build/lib
install(
    TARGETS
        tt_metal
    ARCHIVE
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT tar
)

if(NOT TT_USE_SYSTEM_SFPI)
    # FIXME(17578): figure out what bits we actually need to ship and omit the rest
    install(
        DIRECTORY
            runtime/sfpi
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/runtime
        USE_SOURCE_PERMISSIONS
        COMPONENT jit-build
    )
endif()

# Custom clean target for `built` folder for when new kernel changes are pulled
add_custom_target(
    clean-built
    COMMAND
        ${CMAKE_COMMAND} -E remove_directory ${PROJECT_SOURCE_DIR}/built
    COMMENT "Cleaning `built` directory"
)

if(BUILD_TT_TRAIN)
    add_subdirectory(tt-train)
endif()

# If we've been asked to build static libs, packaging is left up to them to sort out.
if(TT_INSTALL)
    include(packaging)
endif()
