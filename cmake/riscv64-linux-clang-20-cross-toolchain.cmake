# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Cross-compile to riscv64 Linux with clang-20, from any host.
#
# This is a CROSS toolchain file, unlike its x86_64 and aarch64 siblings. Those
# set CMAKE_SYSTEM_PROCESSOR and a bare compiler name, which leaves CMake in
# native mode: they describe a machine building for itself. This one sets
# CMAKE_SYSTEM_NAME, which is what actually puts CMake into cross mode and sets
# CMAKE_CROSSCOMPILING.
#
# It exists because riscv64 has no runner pool. Everything else tt-metal builds
# is built on a machine of the target architecture.
#
# Requires a sysroot holding riscv64 headers and libraries - see
# scripts/build-riscv64-sysroot.sh - passed as TT_RISCV64_SYSROOT or the
# RISCV64_SYSROOT environment variable.
#
# Anything the build has to RUN rather than ship (protoc, flatc, capnp) must be
# a host binary. See cmake/host-tools.cmake.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(TT_RISCV64_TRIPLE "riscv64-linux-gnu")

if(NOT TT_RISCV64_SYSROOT)
    if(DEFINED ENV{RISCV64_SYSROOT})
        set(TT_RISCV64_SYSROOT "$ENV{RISCV64_SYSROOT}")
    else()
        set(TT_RISCV64_SYSROOT "/opt/riscv64-sysroot")
    endif()
endif()

if(NOT IS_DIRECTORY "${TT_RISCV64_SYSROOT}")
    message(
        FATAL_ERROR
        "riscv64 sysroot not found at '${TT_RISCV64_SYSROOT}'.\n"
        "Build one with scripts/build-riscv64-sysroot.sh, then pass\n"
        "  -DTT_RISCV64_SYSROOT=<path>  or set RISCV64_SYSROOT."
    )
endif()

set(CMAKE_SYSROOT "${TT_RISCV64_SYSROOT}")

set(CMAKE_C_COMPILER clang-20 CACHE INTERNAL "C compiler")
set(CMAKE_CXX_COMPILER clang++-20 CACHE INTERNAL "C++ compiler")
set(CMAKE_C_COMPILER_TARGET ${TT_RISCV64_TRIPLE})
set(CMAKE_CXX_COMPILER_TARGET ${TT_RISCV64_TRIPLE})

# Match the x86_64 and aarch64 toolchains: libstdc++, not libc++.
set(ENABLE_LIBCXX FALSE CACHE INTERNAL "Using clang's libc++")

# clang finds the GCC installation that supplies libstdc++ and the startup
# files by scanning the sysroot. Spell it out so a sysroot carrying more than
# one GCC version cannot pick a different one between configure and build.
if(NOT TT_RISCV64_GCC_VERSION)
    file(
        GLOB TT_RISCV64_GCC_CANDIDATES
        "${CMAKE_SYSROOT}/usr/lib/gcc-cross/${TT_RISCV64_TRIPLE}/*"
        "${CMAKE_SYSROOT}/usr/lib/gcc/${TT_RISCV64_TRIPLE}/*"
    )
    list(SORT TT_RISCV64_GCC_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
    if(TT_RISCV64_GCC_CANDIDATES)
        list(GET TT_RISCV64_GCC_CANDIDATES 0 TT_RISCV64_GCC_DIR)
        get_filename_component(TT_RISCV64_GCC_VERSION "${TT_RISCV64_GCC_DIR}" NAME)
    endif()
endif()

if(TT_RISCV64_GCC_VERSION)
    add_compile_options(--gcc-toolchain=${CMAKE_SYSROOT}/usr)
    add_link_options(--gcc-toolchain=${CMAKE_SYSROOT}/usr)
    message(STATUS "riscv64 cross: using GCC ${TT_RISCV64_GCC_VERSION} runtime from the sysroot")
else()
    message(WARNING "riscv64 cross: no libstdc++ found in ${CMAKE_SYSROOT}; the link step will likely fail")
endif()

# Look for headers and libraries in the sysroot, but programs on the host:
# a cross build still runs host binaries during the build.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# pkg-config must read the sysroot's .pc files, not the host's.
set(ENV{PKG_CONFIG_DIR} "")
set(ENV{PKG_CONFIG_LIBDIR}
    "${CMAKE_SYSROOT}/usr/lib/${TT_RISCV64_TRIPLE}/pkgconfig:${CMAKE_SYSROOT}/usr/share/pkgconfig"
)
set(ENV{PKG_CONFIG_SYSROOT_DIR} "${CMAKE_SYSROOT}")

# mold and lld both support riscv64. Prefer mold, as the other toolchains do.
find_program(MOLD ld.mold)
if(MOLD)
    set(CMAKE_LINKER_TYPE MOLD)
else()
    find_program(LLD ld.lld-20)
    if(LLD)
        set(CMAKE_LINKER_TYPE LLD)
    endif()
endif()

# FindPython cannot work unaided in a cross build: it refuses to run the
# target's interpreter, so it finds neither a version nor headers and fails
# outright. Point it at the two halves it needs - the HOST interpreter to run
# during the build, and the TARGET headers and library to compile the bindings
# against.
#
# The two must be the same Python version or the extension carries the wrong
# ABI tag. They are by construction: the build container and the sysroot are
# both built from the same Ubuntu release, so both ship that release's Python.
# The check below is here for when that stops being true.
file(GLOB TT_RISCV64_PYTHON_INCLUDE_DIRS "${CMAKE_SYSROOT}/usr/include/python3.*")
list(SORT TT_RISCV64_PYTHON_INCLUDE_DIRS COMPARE NATURAL ORDER DESCENDING)
if(TT_RISCV64_PYTHON_INCLUDE_DIRS)
    list(GET TT_RISCV64_PYTHON_INCLUDE_DIRS 0 TT_RISCV64_PYTHON_INCLUDE_DIR)
    get_filename_component(TT_RISCV64_PYTHON_ABI "${TT_RISCV64_PYTHON_INCLUDE_DIR}" NAME)
    # python3.12 -> 3.12, and keep any ABI flags (python3.10d) out of the version.
    string(REGEX REPLACE "^python([0-9]+\\.[0-9]+).*$" "\\1" TT_RISCV64_PYTHON_VERSION "${TT_RISCV64_PYTHON_ABI}")

    find_program(
        TT_HOST_PYTHON
        NAMES
            "python${TT_RISCV64_PYTHON_VERSION}"
            python3
        NO_CMAKE_FIND_ROOT_PATH
    )
    if(NOT TT_HOST_PYTHON)
        message(FATAL_ERROR "No host python${TT_RISCV64_PYTHON_VERSION} to drive the cross build.")
    endif()

    execute_process(
        COMMAND
            "${TT_HOST_PYTHON}" -c "import sys; print('%d.%d' % sys.version_info[:2])"
        OUTPUT_VARIABLE TT_HOST_PYTHON_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT TT_HOST_PYTHON_VERSION STREQUAL TT_RISCV64_PYTHON_VERSION)
        message(
            FATAL_ERROR
            "Host Python is ${TT_HOST_PYTHON_VERSION} but the sysroot's is "
            "${TT_RISCV64_PYTHON_VERSION}.\n"
            "The bindings would be tagged for the host's ABI and would not "
            "import on the target. Build the sysroot from the same Ubuntu "
            "release as the build container."
        )
    endif()

    set(Python_EXECUTABLE "${TT_HOST_PYTHON}" CACHE FILEPATH "Host interpreter driving the build")
    set(Python_INCLUDE_DIR "${TT_RISCV64_PYTHON_INCLUDE_DIR}" CACHE PATH "Target Python headers")
    find_library(
        Python_LIBRARY
        NAMES
            "python${TT_RISCV64_PYTHON_VERSION}"
        PATHS
            "${CMAKE_SYSROOT}/usr/lib/${TT_RISCV64_TRIPLE}"
        NO_DEFAULT_PATH
    )
    # FindPython3 reads its own variables, so mirror them.
    set(Python3_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Host interpreter driving the build")
    set(Python3_INCLUDE_DIR "${Python_INCLUDE_DIR}" CACHE PATH "Target Python headers")
    set(Python3_LIBRARY "${Python_LIBRARY}" CACHE FILEPATH "Target Python library")
else()
    message(WARNING "riscv64 cross: no Python headers in ${CMAKE_SYSROOT}; the bindings cannot be built")
endif()
