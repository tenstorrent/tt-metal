include(sources.cmake)

add_library(ttnn_op_bringup_ds41_bfp_pack ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::BfpPack ALIAS ttnn_op_bringup_ds41_bfp_pack)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_bfp_pack TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_bringup_ds41_bfp_pack)
target_include_directories(ttnn_op_bringup_ds41_bfp_pack PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_ds41_bfp_pack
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
    ttnn_op_bringup_ds41_bfp_pack
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_BFP_PACK_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_BFP_PACK_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_bfp_pack PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_bfp_pack
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/bfp_pack
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_bringup_ds41_bfp_pack FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_BFP_PACK_NANOBIND_SRCS})
    # outside the `ttnn` target's unity batches (as ckv_bfp4_rows: a new file shifts every later batch)
    set_source_files_properties(
        ${TTNN_OP_BRINGUP_DS41_BFP_PACK_NANOBIND_SRCS}
        TARGET_DIRECTORY
            ttnn
        PROPERTIES
            SKIP_UNITY_BUILD_INCLUSION
                ON
    )
endif()
