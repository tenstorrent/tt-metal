include(sources.cmake)

add_library(ttnn_op_experimental_sparse_kv_dispatch ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::SparseKvDispatch ALIAS ttnn_op_experimental_sparse_kv_dispatch)

tt_reuse_precompile_headers(ttnn_op_experimental_sparse_kv_dispatch TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_sparse_kv_dispatch)

set_target_properties(
    ttnn_op_experimental_sparse_kv_dispatch
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    common/kernels/*.hpp
    plan/device/kernels/*.cpp
    plan/device/kernels/*.hpp
    dispatch/device/kernels/*.cpp
    dispatch/device/kernels/*.hpp
)
target_sources(
    ttnn_op_experimental_sparse_kv_dispatch
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_SRCS}
)

target_link_libraries(
    ttnn_op_experimental_sparse_kv_dispatch
    PRIVATE
        TT::Metalium
        TTNN::Ops::Experimental::MoEBlock
        TTNN::Ops::Transformer
    PUBLIC
        TTNN::Core
)

install(
    TARGETS
        ttnn_op_experimental_sparse_kv_dispatch
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch
        COMPONENT ttnn-runtime
    FILE_SET
    api
        COMPONENT ttnn-dev
    LIBRARY
        COMPONENT tar
)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_NANOBIND_SRCS})
endif()
