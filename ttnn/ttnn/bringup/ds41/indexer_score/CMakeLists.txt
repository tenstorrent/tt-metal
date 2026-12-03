include(sources.cmake)

add_library(ttnn_op_bringup_ds41_indexer_score ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::IndexerScore ALIAS ttnn_op_bringup_ds41_indexer_score)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_indexer_score TT::CommonPCH)
TT_ENABLE_UNITY_BUILD(ttnn_op_bringup_ds41_indexer_score)
target_include_directories(ttnn_op_bringup_ds41_indexer_score PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_ds41_indexer_score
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
    ttnn_op_bringup_ds41_indexer_score
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_INDEXER_SCORE_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_INDEXER_SCORE_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_indexer_score PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_indexer_score
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/indexer_score
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_bringup_ds41_indexer_score FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

# Python bindings for this op are registered directly on the shared `ttnn`
# Python module target here, rather than in the centrally-owned
# ttnn/sources.cmake — the target itself is necessarily shared (nanobind
# builds one Python extension module), but which file lists a given op's
# own registration source doesn't need to be. `ttnn` only exists when
# WITH_PYTHON_BINDINGS is on, hence the guard.
#
# The actual file list (TTNN_OP_BRINGUP_DS41_INDEXER_SCORE_NANOBIND_SRCS) lives in sources.cmake, not here: this
# file carries metalium-developers-infra as a required co-owner (so infra
# can land sweeping build-system changes), and routine add/remove/rename of
# a nanobind source shouldn't need to go through infra. This wiring line
# itself is build logic and is expected to change rarely.
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_INDEXER_SCORE_NANOBIND_SRCS})
endif()
