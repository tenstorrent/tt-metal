# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Host build tools for cross-compiling.
#
# Three of tt-metal's dependencies are not only linked but RUN during the
# build: protoc, flatc and capnp all generate C++ from schema files. In a
# native build CPM builds them alongside everything else and they just work.
# In a cross build CPM would build them for the target, and the build host
# could not execute them.
#
# So when CMAKE_CROSSCOMPILING is set, those three are not built here at all.
# They come from TT_HOST_TOOLS_DIR, a native build of the same versions -
# see scripts/build-host-tools.sh - and are imported as executables so the
# generate steps in cmake/protobuf.cmake, cmake/flatbuffers.cmake and
# capnproto's own capnp_generate_cpp() find a runnable binary.
#
# Versions must match the ones in third_party/CMakeLists.txt: generated code
# is compiled against the matching runtime library, which IS cross-built.

# Call before the CPMAddPackage() calls for protobuf, flatbuffers and capnproto:
# these are cache options the packages read as they are added.
macro(tt_host_tools_configure_options)
    if(CMAKE_CROSSCOMPILING)
        if(NOT TT_HOST_TOOLS_DIR)
            if(DEFINED ENV{TT_HOST_TOOLS_DIR})
                set(TT_HOST_TOOLS_DIR "$ENV{TT_HOST_TOOLS_DIR}")
            endif()
        endif()
        if(NOT TT_HOST_TOOLS_DIR)
            message(
                FATAL_ERROR
                "Cross-compiling, so protoc, flatc and capnp must be host binaries.\n"
                "Build them with scripts/build-host-tools.sh, then pass\n"
                "  -DTT_HOST_TOOLS_DIR=<path>  or set TT_HOST_TOOLS_DIR."
            )
        endif()

        set(protobuf_BUILD_PROTOC_BINARIES OFF CACHE BOOL "" FORCE)
        set(FLATBUFFERS_BUILD_FLATC OFF CACHE BOOL "" FORCE)
        set(FLATBUFFERS_BUILD_FLATLIB ON CACHE BOOL "" FORCE)
        set(EXTERNAL_CAPNP ON CACHE BOOL "" FORCE)

        # capnproto's CMake reads these as plain variables, not targets.
        set(CAPNP_EXECUTABLE "${TT_HOST_TOOLS_DIR}/bin/capnp" CACHE FILEPATH "" FORCE)
        set(CAPNPC_CXX_EXECUTABLE "${TT_HOST_TOOLS_DIR}/bin/capnpc-c++" CACHE FILEPATH "" FORCE)
    endif()
endmacro()

# Call after those CPMAddPackage() calls. With the options above the packages
# define no protoc or flatc target of their own, so there is nothing to clash
# with.
function(tt_host_tools_define_targets)
    if(NOT CMAKE_CROSSCOMPILING)
        return()
    endif()

    foreach(tool protoc flatc capnp capnpc-c++)
        if(NOT EXISTS "${TT_HOST_TOOLS_DIR}/bin/${tool}")
            message(
                FATAL_ERROR
                "Host tool '${tool}' not found in ${TT_HOST_TOOLS_DIR}/bin.\n"
                "Run scripts/build-host-tools.sh to build the host tools."
            )
        endif()
    endforeach()

    if(NOT TARGET protobuf::protoc)
        add_executable(protobuf::protoc IMPORTED GLOBAL)
        set_target_properties(
            protobuf::protoc
            PROPERTIES
                IMPORTED_LOCATION
                    "${TT_HOST_TOOLS_DIR}/bin/protoc"
        )
    endif()

    # cmake/flatbuffers.cmake names the bare target 'flatc', both in COMMAND
    # and in DEPENDS, so the imported target has to carry that exact name.
    if(NOT TARGET flatc)
        add_executable(flatc IMPORTED GLOBAL)
        set_target_properties(
            flatc
            PROPERTIES
                IMPORTED_LOCATION
                    "${TT_HOST_TOOLS_DIR}/bin/flatc"
        )
    endif()

    message(STATUS "Cross build: using host protoc/flatc/capnp from ${TT_HOST_TOOLS_DIR}")
endfunction()
