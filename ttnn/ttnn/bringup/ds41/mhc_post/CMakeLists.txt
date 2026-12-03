include(sources.cmake)

add_library(ttnn_op_bringup_ds41_mhc_post ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::MhcPost ALIAS ttnn_op_bringup_ds41_mhc_post)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_mhc_post TTNN::PCHFull)
target_include_directories(ttnn_op_bringup_ds41_mhc_post PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_ds41_mhc_post
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

# The device kernels are the Python op's, unchanged (kernels/); installed beside the host code.
file(
    GLOB kernels
    kernels/*.cpp
    kernels/*.hpp
)

target_sources(
    ttnn_op_bringup_ds41_mhc_post
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_MHC_POST_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_MHC_POST_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_mhc_post PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_mhc_post
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/mhc_post
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_bringup_ds41_mhc_post FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

# Python bindings: registered on the shared `ttnn` Python module target (see offset_cumsum/CMakeLists.txt).
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_MHC_POST_NANOBIND_SRCS})
endif()
