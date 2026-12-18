include(sources.cmake)

add_library(ttnn_op_experimental_automatmul ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::Automatmul ALIAS ttnn_op_experimental_automatmul)

tt_reuse_precompile_headers(ttnn_op_experimental_automatmul TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_automatmul)

set_target_properties(
    ttnn_op_experimental_automatmul
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

# The kernels ship with the Python package (ttnn/ttnn/_experimental/automatmul/kernels); the package passes their
# directory to the op (kernel_dir). The planner, the cost models and the program factories are this target.
target_sources(
    ttnn_op_experimental_automatmul
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_AUTOMATMUL_API_HEADERS}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_AUTOMATMUL_SRCS}
)

# the first-principles model rounds without FMA contraction: its prices (and so its picks) stay as measured and recorded
# (DESIGN.md; the Python parity reference it was checked against bit for bit was removed, §2.34)
set_source_files_properties(
    device/model/noc.cpp
    device/model/clock.cpp
    device/model/cost_bands.cpp
    device/model/cost_bands_sim.cpp
    device/model/cost_rows.cpp
    device/model/plan_bands.cpp
    device/model/cost2d.cpp
    device/model/cost1d.cpp
    device/model/cost1d_kresp.cpp
    device/model/cost1d_dispatch.cpp
    device/model/dispatch.cpp
    device/model/planner.cpp
    device/model/call_path.cpp
    device/amm_hw.cpp
    device/ccl/ccl_model.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)

target_link_libraries(ttnn_op_experimental_automatmul PRIVATE TT::Metalium PUBLIC TTNN::Core)

# USE2 (DESIGN.md 2.51): exported plan files carry the tree's identity (tt_metal/impl/version.hpp, generated at configure
# and refreshed by tt_metal_version_header), as ttnn_core reads it
target_include_directories(ttnn_op_experimental_automatmul PRIVATE ${PROJECT_BINARY_DIR}/generated)
if(TARGET tt_metal_version_header)
    add_dependencies(ttnn_op_experimental_automatmul tt_metal_version_header)
endif()

install(TARGETS ttnn_op_experimental_automatmul FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_AUTOMATMUL_NANOBIND_SRCS})
endif()
