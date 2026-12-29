set(CMAKE_C_CLANG_TIDY "")
set(CMAKE_CXX_CLANG_TIDY "")
set(CMAKE_VERIFY_INTERFACE_HEADER_SETS FALSE)
set(TT_UMD_ENABLE_CLANG_TIDY OFF CACHE BOOL "Disable clang-tidy checks for UMD" FORCE)

if(TT_METAL_USE_EMULE)
    set(TT_UMD_BUILD_EMULE ON CACHE BOOL "Enable SWEmuleChip (forwarded from TT_METAL_USE_EMULE)" FORCE)
endif()

add_subdirectory(umd)

# Propagate ENABLE_TRACY into Tracy's option before add_subdirectory(tracy).
# Tracy's add_subdirectory must always run: it creates Tracy::TracyClient, which many
# targets link against unconditionally. With TRACY_ENABLE=OFF it becomes a no-op stub.
if(ENABLE_TRACY)
    set(TRACY_ENABLE ON)
else()
    set(TRACY_ENABLE OFF)
endif()

# Avoid hard failures on hosts without invariant TSC.
set(TRACY_TIMER_FALLBACK ON)

# Patches carried on top of the tracy submodule, applied at configure time (rather than committed
# inside the submodule) because this repo has no push access to the submodule's own remote.
# Idempotent: a reverse-apply --check tells us whether each is already in place so re-configuring
# doesn't re-apply or fail.
#  - tracy_srcloc_fix.patch removes opID from a device-marker source-location field (upstream issue
#    tenstorrent-metal/tracy#14847): embedding opID there registers every op instance as a distinct
#    Tracy source location, exhausting Tracy's 32K-entry cap on long/MoE runs.
#  - tracy_stringidx_32bit.patch widens the server's interned-string index from 3 to 4 bytes. Every
#    op dispatched to every chip interns two unique strings (its "id:" zone text and its op message),
#    so a 32-chip capture past ~8M op dispatches wrapped the index and silently tagged zones with other
#    ops' text, which the ops report then fails to parse. Changes the in-memory/.tracy layout of the
#    server-side structs: captures from these tools open only in a viewer built from the same patched
#    source (tracy_profiler_wasm below is).
foreach(_tt_tracy_patch_name IN ITEMS tracy_srcloc_fix.patch tracy_stringidx_32bit.patch)
    set(_tt_tracy_patch "${CMAKE_CURRENT_SOURCE_DIR}/${_tt_tracy_patch_name}")
    execute_process(
        COMMAND
            git apply --check --reverse ${_tt_tracy_patch}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tracy
        RESULT_VARIABLE _tt_tracy_patch_already_applied
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(NOT _tt_tracy_patch_already_applied EQUAL 0)
        execute_process(
            COMMAND
                git apply ${_tt_tracy_patch}
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tracy
            RESULT_VARIABLE _tt_tracy_patch_apply_result
        )
        if(NOT _tt_tracy_patch_apply_result EQUAL 0)
            message(
                FATAL_ERROR
                "Failed to apply ${_tt_tracy_patch} to tt_metal/third_party/tracy -- "
                "the submodule may have diverged from what this patch expects."
            )
        endif()
    endif()
endforeach()
unset(_tt_tracy_patch_name)
unset(_tt_tracy_patch)
unset(_tt_tracy_patch_already_applied)
unset(_tt_tracy_patch_apply_result)

add_subdirectory(tracy)

# TracyClient is linked unconditionally by libtt_metal and several installed tools. With
# TRACY_ENABLE=OFF it is still built (as a no-op stub) and still baked into those binaries as a
# DT_NEEDED (libtracy.so.<ver>). It must therefore be renamed and installed in BOTH
# configurations -- otherwise CPack/dpkg-shlibdeps cannot resolve that runtime dependency when
# packaging a profiler-disabled (ENABLE_TRACY=OFF) build, and `cmake --build --target package`
# fails with "cannot find library libtracy.so.<ver>". Keep OUTPUT_NAME + install ABOVE the
# ENABLE_TRACY early-return so the dependency is satisfied regardless of ENABLE_TRACY.
set_target_properties(
    TracyClient
    PROPERTIES
        EXCLUDE_FROM_ALL
            TRUE
        LIBRARY_OUTPUT_DIRECTORY
            "${PROJECT_BINARY_DIR}/lib"
        ARCHIVE_OUTPUT_DIRECTORY
            "${PROJECT_BINARY_DIR}/lib"
        OUTPUT_NAME
            "tracy"
)
install(
    TARGETS
        TracyClient
    LIBRARY
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT metalium-runtime
    ARCHIVE
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT metalium-runtime
)

# TracyClient is a PUBLIC dependency of TT::Metalium, so its interface exports
# $<INSTALL_INTERFACE:include/tracy>. Tracy's own header install rules are
# COMPONENT-less (they land in "Unspecified", which cmake/packaging.cmake drops),
# so the packaged SDK advertised that include dir without shipping it -> every
# downstream find_package(tt-metalium) consumer failed at configure with
# "Imported target TT::Metalium includes non-existent path .../include/tracy".
# Ship the public headers under the dev component so the SDK package is consistent.
# Layout mirrors Tracy's own install: tracy/Tracy.hpp plus its ../client and
# ../common siblings, all under <includedir>/tracy.
# Keep this ABOVE the ENABLE_TRACY early-return below -- same reasoning as the
# TracyClient install above: these are Tracy's own stub headers when
# TRACY_ENABLE=OFF, and the packaged SDK must ship them regardless of
# ENABLE_TRACY so a disabled-tracy build stays find_package-consistent.
install(
    DIRECTORY
        ${CMAKE_CURRENT_SOURCE_DIR}/tracy/public/tracy
        ${CMAKE_CURRENT_SOURCE_DIR}/tracy/public/client
        ${CMAKE_CURRENT_SOURCE_DIR}/tracy/public/common
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tracy
    COMPONENT metalium-dev
    FILES_MATCHING
    PATTERN
    "*.h"
    PATTERN
    "*.hpp"
)

if(NOT ENABLE_TRACY)
    return()
endif()

# Tracy-enabled-only tuning (only meaningful when profiling is actually compiled in):
# Their code preserves frame pointers (-fno-omit-frame-pointer) → backtraces work.
target_compile_options(TracyClient PUBLIC -fno-omit-frame-pointer)
# Tracy sources emit this warning under our global -Werror; keep suppression local to TracyClient.
target_compile_options(TracyClient PRIVATE -Wno-unused-variable)
# The top-level -Wno-deprecated-declarations (see CMakeLists.txt) is declared after these
# subdirectories are added, so it never reaches Tracy's own targets: GCC's libstdc++ marks
# std::get_temporary_buffer as deprecated, and Tracy's server code (e.g. TracyFileRead.hpp)
# still triggers it internally via std::stable_sort/inplace_merge. Suppress it locally on all
# real (non-vendored) Tracy targets rather than relying on the global flag's declaration order.
target_compile_options(TracyClient PRIVATE -Wno-deprecated-declarations)
# Their executable exports symbols (-rdynamic) → Tracy can map addresses to names.
target_link_options(TracyClient PUBLIC -rdynamic)

set(NO_FILESELECTOR ON)

# Build Tracy CLI deps statically so the binaries run from packaged artifacts without build/_deps.
set(BUILD_SHARED_LIBS OFF)

# Disable Tracy's -march=native for portable CLI binaries in CI.
set(NO_ISA_EXTENSIONS ON)

# Tracy's csvexport/capture each include cmake/config.cmake, which sets
# RULE_LAUNCH_COMPILE ccache as a GLOBAL property.  tt-metal already wires
# ccache via CMAKE_CXX_COMPILER_LAUNCHER (cmake/ccache.cmake), so having both
# active causes double-wrapping: the outer ccache sees the entire
# "cmake -E env ... ccache clang++ -c file.cpp" as its argument list and
# rejects every tt_metal translation unit as "Multiple source files".
# Suppress Tracy's own ccache logic; ours handles it correctly.
set(NO_CCACHE ON)
add_subdirectory(tracy/csvexport)
add_subdirectory(tracy/capture)

# Keep CLI output in the path used by Python tooling and CI packaging.
set(TRACY_CLI_BIN_DIR "${CMAKE_BINARY_DIR}/tools/profiler/bin")
set_target_properties(
    tracy-csvexport
    tracy-capture
    tracy-capture-daemon
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${TRACY_CLI_BIN_DIR}"
)

# Same -Wno-deprecated-declarations suppression as TracyClient above, extended to the rest of
# Tracy's own (non-vendored) targets -- their server code is what actually triggers the warning.
foreach(
    _tt_tracy_deprecated_target
    IN
    ITEMS
        TracyServer
        TracyGetOpt
        tracy-csvexport
        tracy-capture
        tracy-capture-daemon
)
    if(NOT TARGET ${_tt_tracy_deprecated_target})
        continue()
    endif()
    get_target_property(_tt_tracy_deprecated_target_type ${_tt_tracy_deprecated_target} TYPE)
    if(_tt_tracy_deprecated_target_type STREQUAL "INTERFACE_LIBRARY")
        continue()
    endif()
    target_compile_options(${_tt_tracy_deprecated_target} PRIVATE -Wno-deprecated-declarations)
endforeach()
unset(_tt_tracy_deprecated_target)
unset(_tt_tracy_deprecated_target_type)

# Force a portable ISA baseline for Tracy server/CLI and key deps on x86_64.
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(_tt_tracy_portable_march -march=x86-64-v2)
    foreach(
        _tt_tracy_portable_target
        IN
        ITEMS
            TracyServer
            tracy-capture
            tracy-csvexport
            tracy-capture-daemon
            capstone
            libzstd
            libzstd_static
            PPQSort
            TracyGetOpt
    )
        if(NOT TARGET ${_tt_tracy_portable_target})
            continue()
        endif()
        get_target_property(_tt_tracy_portable_target_type ${_tt_tracy_portable_target} TYPE)
        if(_tt_tracy_portable_target_type STREQUAL "INTERFACE_LIBRARY")
            continue()
        endif()
        target_compile_options(${_tt_tracy_portable_target} PRIVATE ${_tt_tracy_portable_march})
    endforeach()
    unset(_tt_tracy_portable_march)
    unset(_tt_tracy_portable_target)
    unset(_tt_tracy_portable_target_type)
endif()

# Aggregate target used by CI/artifact workflows.
add_custom_target(
    tracy_profiler_cli_tools
    DEPENDS
        tracy-csvexport
        tracy-capture
)

# Tracy profiler WASM viewer (Emscripten). TT_BUILD_TRACY_WASM_VIEWER is declared in
# cmake/project_options.cmake, where it defaults off on build hosts emsdk has no toolchain for.
if(NOT TT_BUILD_TRACY_WASM_VIEWER)
    message(
        STATUS
        "Skipping Tracy WASM viewer (TT_BUILD_TRACY_WASM_VIEWER=OFF, build host ${CMAKE_HOST_SYSTEM_PROCESSOR})"
    )
else()
    CPMAddPackage(
        NAME emsdk
        GITHUB_REPOSITORY emscripten-core/emsdk
        GIT_TAG
            0dfff153dc3c596948ac088b8853006c570f2609 # 5.0.7-4-g0dfff15
        DOWNLOAD_ONLY YES
    )

    set(EMSDK_DIR "${emsdk_SOURCE_DIR}")
    set(EMSCRIPTEN_TOOLCHAIN_FILE "${EMSDK_DIR}/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake")

    if(NOT EXISTS "${EMSCRIPTEN_TOOLCHAIN_FILE}")
        message(
            STATUS
            "Installing Emscripten via emsdk into ${EMSDK_DIR} (first configure only; downloads ~hundreds of MB)..."
        )
        execute_process(
            COMMAND
                ./emsdk install latest
            WORKING_DIRECTORY "${EMSDK_DIR}"
            RESULT_VARIABLE _emsdk_install_rc
        )
        if(NOT _emsdk_install_rc EQUAL 0)
            message(FATAL_ERROR "emsdk install failed (exit ${_emsdk_install_rc})")
        endif()
        execute_process(
            COMMAND
                ./emsdk activate latest
            WORKING_DIRECTORY "${EMSDK_DIR}"
            RESULT_VARIABLE _emsdk_activate_rc
        )
        if(NOT _emsdk_activate_rc EQUAL 0)
            message(FATAL_ERROR "emsdk activate failed (exit ${_emsdk_activate_rc})")
        endif()
    endif()

    if(NOT EXISTS "${EMSCRIPTEN_TOOLCHAIN_FILE}")
        message(
            FATAL_ERROR
            "Emscripten toolchain file not found at ${EMSCRIPTEN_TOOLCHAIN_FILE} after install/activate."
        )
    endif()

    # Share the parent CPM source cache with the wasm sub-build. Without it, Tracy's CPM.cmake
    # downloads its deps again into <build>/profiler/build_wasm/.cpm-cache for each build dir.
    # The sub-build has a different source dir, so make a relative path absolute first.
    # CMAKE_CACHE_ARGS keeps paths with spaces or special characters intact.
    set(_tt_tracy_wasm_cache_args "")
    if(CPM_SOURCE_CACHE)
        cmake_path(
            ABSOLUTE_PATH
            CPM_SOURCE_CACHE
            BASE_DIRECTORY "${CMAKE_SOURCE_DIR}"
            NORMALIZE
            OUTPUT_VARIABLE _tt_tracy_wasm_cpm_cache
        )
        list(APPEND _tt_tracy_wasm_cache_args "-DCPM_SOURCE_CACHE:PATH=${_tt_tracy_wasm_cpm_cache}")
        unset(_tt_tracy_wasm_cpm_cache)
    endif()

    # Keep output path aligned with Python tooling and CI packaging/tests.
    # No EXCLUDE_FROM_ALL: Ninja's install target depends on all, so cmake --build --target install
    # builds this automatically when Tracy is enabled.
    ExternalProject_Add(
        tracy_profiler_wasm
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tracy/profiler
        BINARY_DIR ${CMAKE_BINARY_DIR}/profiler/build_wasm
        CMAKE_ARGS
            -DCMAKE_TOOLCHAIN_FILE=${EMSCRIPTEN_TOOLCHAIN_FILE} -DCMAKE_BUILD_TYPE=MinSizeRel
        CMAKE_CACHE_ARGS
            ${_tt_tracy_wasm_cache_args}
        INSTALL_COMMAND
            "" # Suppress default cmake --install: artifacts stay in BINARY_DIR for CI packaging to pick up.
    )
    unset(_tt_tracy_wasm_cache_args)
endif() # TT_BUILD_TRACY_WASM_VIEWER

set(_tt_tracy_categories_file "${CMAKE_CURRENT_SOURCE_DIR}/../tools/profiler/tracy_debug_categories.txt")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${_tt_tracy_categories_file}"
)
file(STRINGS "${_tt_tracy_categories_file}" _tt_tracy_categories_raw)
set(_tt_tracy_categories "")
foreach(_line IN LISTS _tt_tracy_categories_raw)
    string(STRIP "${_line}" _line)
    if(NOT _line STREQUAL "" AND NOT _line MATCHES "^#")
        list(APPEND _tt_tracy_categories "${_line}")
    endif()
endforeach()

set(_tt_tracy_valid
    ${_tt_tracy_categories}
    all
)
string(REPLACE ";" ", " _tt_tracy_valid_pretty "${_tt_tracy_valid}")
set_property(
    CACHE
        TRACY_DEBUG_CATEGORY
    PROPERTY
        STRINGS
            off
            ${_tt_tracy_valid}
)

set(_tt_tracy_selected "")
if(NOT TRACY_DEBUG_CATEGORY STREQUAL "off")
    string(REPLACE "," ";" _tt_tracy_selected_raw "${TRACY_DEBUG_CATEGORY}")
    foreach(_sel IN LISTS _tt_tracy_selected_raw)
        string(STRIP "${_sel}" _sel)
        string(TOLOWER "${_sel}" _sel)
        if(NOT _sel IN_LIST _tt_tracy_valid)
            message(
                FATAL_ERROR
                "Invalid TRACY_DEBUG_CATEGORY entry '${_sel}'; expected off, or a comma-separated list of: ${_tt_tracy_valid_pretty}."
            )
        endif()
        list(APPEND _tt_tracy_selected "${_sel}")
    endforeach()
endif()

# We emit the defines into a generated header, not onto TracyClient's PUBLIC (tree-wide) compile line, so
# changing TRACY_DEBUG_CATEGORY recompiles only TUs including tracy_debug_zones.hpp, not all of TT::Metalium.
set(_tt_tracy_defs "#pragma once\n")
set(_idx 0)
foreach(_cat IN LISTS _tt_tracy_categories)
    set(_on 0)
    if("all" IN_LIST _tt_tracy_selected OR "${_cat}" IN_LIST _tt_tracy_selected)
        set(_on 1)
    endif()
    string(TOUPPER "${_cat}" _tok)
    string(REPLACE "-" "_" _tok "${_tok}")
    string(APPEND _tt_tracy_defs "#define TT_TRACY_CATEGORY_${_tok} ${_on}\n")
    string(APPEND _tt_tracy_defs "#define TT_TRACY_CATEGORY_INDEX_${_tok} ${_idx}\n")
    math(EXPR _idx "${_idx} + 1")
endforeach()

set(_tt_tracy_generated_dir "${PROJECT_BINARY_DIR}/generated/profiler")
file(CONFIGURE OUTPUT "${_tt_tracy_generated_dir}/tracy_debug_categories_generated.hpp" CONTENT "${_tt_tracy_defs}")
# Build-time header; deliberately not exported to the installed SDK.
target_include_directories(TracyClient PUBLIC "$<BUILD_INTERFACE:${_tt_tracy_generated_dir}>")

unset(_tt_tracy_categories_file)
unset(_tt_tracy_categories_raw)
unset(_tt_tracy_categories)
unset(_tt_tracy_valid)
unset(_tt_tracy_valid_pretty)
unset(_tt_tracy_selected)
unset(_tt_tracy_selected_raw)
unset(_line)
unset(_sel)
unset(_cat)
unset(_on)
unset(_tok)
unset(_idx)
unset(_tt_tracy_defs)
unset(_tt_tracy_generated_dir)
