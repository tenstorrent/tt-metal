include(sources.cmake)

add_library(ttnn_op_bringup_ds41_gather_engine ${LIB_TYPE})
add_library(TTNN::Ops::Bringup::Ds41::GatherEngine ALIAS ttnn_op_bringup_ds41_gather_engine)

tt_reuse_precompile_headers(ttnn_op_bringup_ds41_gather_engine TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_bringup_ds41_gather_engine)
target_include_directories(ttnn_op_bringup_ds41_gather_engine PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_ds41_gather_engine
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
    ttnn_op_bringup_ds41_gather_engine
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_SRCS}
)

target_link_libraries(ttnn_op_bringup_ds41_gather_engine PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_bringup_ds41_gather_engine
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/ds41/gather_engine
        COMPONENT ttnn-runtime
    FILE_SET
    api
        COMPONENT ttnn-dev
    LIBRARY
        COMPONENT tar
)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_NANOBIND_SRCS})
    # Built on its own, outside the `ttnn` target's unity batches (as chunk_program's binding): adding it to a batch
    # shifts every later batch and puts the bringup moe_block packages' copies of combine_plan_words.hpp into one unit.
    set_source_files_properties(
        ${TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_NANOBIND_SRCS}
        TARGET_DIRECTORY
            ttnn
        PROPERTIES
            SKIP_UNITY_BUILD_INCLUSION
                ON
    )
endif()
