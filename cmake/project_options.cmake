###########################################################################################
# Project Options
#   The following options and their defaults impact what artifacts get built
###########################################################################################
option(WITH_PYTHON_BINDINGS "Enables build of python bindings" ON)
option(ENABLE_CODE_TIMERS "Enable code timers" OFF)
option(ENABLE_TRACY "Enable Tracy Profiling" ON)
set(TRACY_DEBUG_CATEGORY
    "off"
    CACHE STRING
    "Tracy debug-verbosity categories to compile in: off, or a comma-separated list from tt_metal/tools/profiler/tracy_debug_categories.txt."
)
option(ENABLE_LIBCXX "Enable using libc++" OFF)
option(ENABLE_BUILD_TIME_TRACE "Enable build time trace (Clang only -ftime-trace)" OFF)
option(BUILD_SHARED_LIBS "Create shared libraries" ON)
option(BUILD_PROGRAMMING_EXAMPLES "Enables build of tt_metal programming examples" OFF)
option(TT_METAL_BUILD_TESTS "Enables build of tt_metal tests" OFF)
option(TTNN_BUILD_TESTS "Enables build of ttnn tests" OFF)
option(ENABLE_CCACHE "Build with compiler cache" FALSE)
option(TT_UNITY_BUILDS "Build with Unity builds" ON)
option(BUILD_TT_TRAIN "Enables build of tt-train" OFF)
option(ENABLE_TTNN_SHARED_SUBLIBS "Use shared libraries for ttnn to speed up incremental builds" OFF)
option(TT_ENABLE_LIGHT_METAL_TRACE "Enable Light Metal Trace" ON)
option(TT_ENABLE_LTO "Build Releases with Link-Time-Optimization (LTO)" OFF)
option(ENABLE_DISTRIBUTED "Enable multihost distributed compute support (OpenMPI)" ON)
option(TT_UMD_BUILD_SIMULATION "Force UMD to include its simulation harnessing" ON)
option(TT_UMD_BUILD_GRENDEL_JTAG "Enable UMD Grendel emulation/JTAG support through chippy" OFF)
set(CHIPPY_SOURCE_DIR
    ""
    CACHE PATH
    "chippy repo root (contains lib/); used with CHIPPY_BUILD_DIR to import a prebuilt chippy"
)
set(CHIPPY_BUILD_DIR
    ""
    CACHE PATH
    "chippy lib/ CMake build dir with grendel .a files; skip fetching/building chippy in-tree"
)
option(TT_INSTALL "Define installation rules" ON)
option(TT_USE_SYSTEM_SFPI "Use system path for SFPI. SFPI is used to compile firmware." OFF)
option(TT_METAL_USE_EMULE "Build with tt-emule software emulation (no hardware required)" OFF)

# emsdk only ships prebuilt Emscripten toolchains for x86_64 and aarch64 Linux hosts, so the
# Tracy profiler WASM viewer defaults off elsewhere (e.g. riscv64). This is a property of the
# machine running the build, hence CMAKE_HOST_SYSTEM_PROCESSOR rather than the target.
if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$")
    set(_tt_tracy_wasm_default ON)
else()
    set(_tt_tracy_wasm_default OFF)
endif()
option(
    TT_BUILD_TRACY_WASM_VIEWER
    "Build the Tracy profiler WASM viewer (requires emsdk support for the build host)"
    ${_tt_tracy_wasm_default}
)
unset(_tt_tracy_wasm_default)

set(TT_EMULE_PATH "" CACHE PATH "Path to a tt-emule checkout providing the tt-emule runtime")
option(
    TT_METAL_DEPRECATION_WARNINGS
    "Report uses of deprecated declarations as warnings (never errors) instead of suppressing them"
    OFF
)

if(TT_METAL_USE_EMULE)
    set(TT_UMD_BUILD_EMULE ON)
    if(NOT TT_EMULE_PATH)
        message(
            FATAL_ERROR
            "TT_METAL_USE_EMULE=ON requires -DTT_EMULE_PATH=<tt-emule checkout> "
            "(it provides the tt-emule headers and the tt_emule_runtime library)."
        )
    endif()
    set(CPM_tt_emule_SOURCE "${TT_EMULE_PATH}")
endif()

###########################################################################################

if(WITH_PYTHON_BINDINGS)
    message(STATUS "Building with Python Bindings: nanobind")
endif()

if(CMAKE_CXX_CLANG_TIDY AND TT_UNITY_BUILDS)
    # There should be a way to have clang-tidy handle Unity builds properly,
    # but it didn't work in my brief testing.  Worth investigating deeper later
    # as it may provide some speedups.
    message(WARNING "Disabling UNITY builds for clang-tidy scans")
    set(TT_UNITY_BUILDS OFF)
endif()

if(TT_UNITY_BUILDS)
    if(CMAKE_EXPORT_COMPILE_COMMANDS)
        message(STATUS "Disabling Unity builds because CMAKE_EXPORT_COMPILE_COMMANDS is ON")
        set(TT_UNITY_BUILDS OFF)
    endif()
    if(CMAKE_VERSION VERSION_LESS "3.20.0")
        message(STATUS "CMake 3.20 or newer is required for Unity builds, disabling")
        set(TT_UNITY_BUILDS OFF)
    endif()
endif()

if(TT_INSTALL AND NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "Shared libs are required for installation rules.  Set TT_INSTALL=OFF or BUILD_SHARED_LIBS=ON.")
endif()
