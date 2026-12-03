include(sources.cmake)

add_library(ttnn_op_bringup_ds41_sparse_sdpa ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::SparseSdpa ALIAS ttnn_op_bringup_ds41_sparse_sdpa)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_sparse_sdpa TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_bringup_ds41_sparse_sdpa)
# Since the upstream sync @ d8954a394ca (18 new files) the unity batches put factories together that repeat each
# other's anonymous-namespace names (RingWorkMasks, CoreWork, CoreHeadWork): those build as their own translation units.
set_source_files_properties(
    device/sparse_ring_sdpa_program_factory.cpp
    device/ring_joint_sdpa_program_factory.cpp
    PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION
            TRUE
)
target_include_directories(
    ttnn_op_bringup_ds41_sparse_sdpa
    PRIVATE
        ${FixmeOpAPIDir}
        ${FixmeOpIncDirs}
)

set_target_properties(
    ttnn_op_bringup_ds41_sparse_sdpa
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    device/kernels/*.cpp
    device/kernels/*.hpp
    device/kernels/*.h
)

target_sources(
    ttnn_op_bringup_ds41_sparse_sdpa
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_sparse_sdpa PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_sparse_sdpa
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/sparse_sdpa
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_bringup_ds41_sparse_sdpa FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_NANOBIND_SRCS})
endif()
