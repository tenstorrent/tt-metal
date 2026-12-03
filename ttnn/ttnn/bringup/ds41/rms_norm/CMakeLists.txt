include(sources.cmake)

add_library(ttnn_op_bringup_ds41_rms_norm ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::RmsNorm ALIAS ttnn_op_bringup_ds41_rms_norm)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_rms_norm TTNN::PCHFull)
target_include_directories(ttnn_op_bringup_ds41_rms_norm PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_ds41_rms_norm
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
    ttnn_op_bringup_ds41_rms_norm
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_RMS_NORM_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_RMS_NORM_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_rms_norm PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_rms_norm
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/rms_norm
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_bringup_ds41_rms_norm FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

# Python bindings: registered on the shared `ttnn` Python module target (see offset_cumsum/CMakeLists.txt).
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_RMS_NORM_NANOBIND_SRCS})
endif()
