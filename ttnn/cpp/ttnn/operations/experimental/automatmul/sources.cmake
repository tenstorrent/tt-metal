# Source files for ttnn_op_experimental_automatmul.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_AUTOMATMUL_API_HEADERS
    automatmul.hpp
    native_matmul.hpp
    weight_prep.hpp
    ccl_ops.hpp
    die_contour.hpp
    automatmul_ops.hpp
    device/automatmul_device_operation.hpp
    device/automatmul_device_operation_types.hpp
    device/automatmul_program_factory.hpp
    device/automatmul_program_config.hpp
    device/automatmul_weight_layout.hpp
    device/amm_hw.hpp
    device/amm_debug.hpp
    device/arg_tables.hpp
    device/bands/bands_geometry.hpp
    device/bands/bands_program.hpp
    device/mm2d/mm2d_program.hpp
    device/rows/rows_program.hpp
    device/l1s/l1s_geometry.hpp
    device/mlp/mlp_program.hpp
    device/model/noc.hpp
    device/model/clock.hpp
    device/model/cost_bands.hpp
    device/model/cost_bands_internal.hpp
    device/model/plan_bands.hpp
    device/model/cost2d.hpp
    device/model/cost2d_internal.hpp
    device/model/cost1d.hpp
    device/model/planner.hpp
    device/model/dispatch.hpp
    device/model/call_path.hpp
    device/mode1d/mode1d_program.hpp
    device/ccl/ccl_model.hpp
    device/ccl/ccl_program.hpp
)

set(TTNN_OP_EXPERIMENTAL_AUTOMATMUL_SRCS
    device/automatmul_device_operation.cpp
    device/automatmul_program_factory.cpp
    device/amm_hw.cpp
    device/amm_debug.cpp
    device/arg_tables.cpp
    device/bands/bands_geometry.cpp
    device/bands/bands_program.cpp
    device/mm2d/mm2d_program.cpp
    device/rows/rows_program.cpp
    device/l1s/l1s_geometry.cpp
    device/mlp/mlp_program.cpp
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
    device/mode1d/mode1d_program.cpp
    device/ccl/ccl_model.cpp
    device/ccl/ccl_program.cpp
    automatmul.cpp
    native_matmul.cpp
    weight_prep.cpp
    ccl_ops.cpp
    die_contour.cpp
    automatmul_ops.cpp
)

# Registered on the shared `ttnn` Python module target from CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_EXPERIMENTAL_AUTOMATMUL_NANOBIND_SRCS automatmul_nanobind.cpp)
