include(sources.cmake)

add_library(ttnn_op_experimental_tile_hash ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::TileHash ALIAS ttnn_op_experimental_tile_hash)

tt_reuse_precompile_headers(ttnn_op_experimental_tile_hash TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_tile_hash)

set_target_properties(
    ttnn_op_experimental_tile_hash
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    device/kernels/*.cpp
    device/kernels/*.hpp
)

target_sources(
    ttnn_op_experimental_tile_hash
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_TILE_HASH_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_TILE_HASH_SRCS}
)

target_link_libraries(ttnn_op_experimental_tile_hash PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_experimental_tile_hash
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/diagnostics/tile_hash
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_experimental_tile_hash FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

# Python bindings are registered on the shared `ttnn` Python module target (see the plusone op for why); the file
# list lives in sources.cmake.
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_TILE_HASH_NANOBIND_SRCS})
endif()
