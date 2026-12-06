include(sources.cmake)

add_library(ttnn_op_data_movement ${LIB_TYPE})
add_library(TTNN::Ops::DataMovement ALIAS ttnn_op_data_movement)

tt_reuse_precompile_headers(ttnn_op_data_movement TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_data_movement)
set_target_properties(
    ttnn_op_data_movement
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

# Globbing non-build files is acceptable for now because devs don't generate packages.
file(
    GLOB_RECURSE kernels
    bcast/device/kernels/*.cpp
    clone/device/kernels/*.cpp
    concat/device/kernels/*.cpp
    concat/device/kernels/*.hpp
    concat/codegen/kernels/*.cpp
    common/kernels/*.hpp
    common/kernels/codegen/*.cpp
    common/kernels/codegen/*.h
    fill_pad/device/kernels/*.cpp
    fill_pad/device/kernels/*.hpp
    fill_rm/device/kernels/*.cpp
    fold/device/kernels/*.cpp
    gather/device/kernels/*.cpp
    gather/device/kernels/*.hpp
    get_rows/device/kernels/*.cpp
    get_rows/device/kernels/*.hpp
    gather/codegen/kernels/*.cpp
    gather/codegen/kernels/*.hpp
    copy/device/kernels/*.cpp
    indexed_fill/device/kernels/*.cpp
    moe_expert_token_remap/device/kernels/*.cpp
    moe_routing_remap/device/kernels/*.cpp
    non_zero_indices/device/kernels/*.cpp
    move/device/kernels/*.cpp
    pad/device/kernels/*.cpp
    pad/device/kernels/*.hpp
    permute/device/kernels/*.cpp
    reshape_on_device/device/kernels/*.cpp
    repeat/device/kernels/*.cpp
    repeat_interleave/codegen/kernels/*.cpp
    repeat/codegen/kernels/*.cpp
    roll/device/kernels/*.cpp
    reshape_view/device/device/*.cpp
    reshape_view/codegen/kernels/*.cpp
    reshape_view/codegen/kernels/*.h
    scatter/device/kernels/*.cpp
    scatter/device/kernels/*.hpp
    sharded/device/kernels/*.cpp
    sharded/reshard/device/kernels/*.cpp
    sort/device/kernels/*.cpp
    sort/device/kernels/*.hpp
    split/device/kernels/*.cpp
    slice/device/kernels/*.cpp
    tilize/device/kernels/*.cpp
    tilize_with_val_padding/device/kernels/*.cpp
    transpose/device/kernels/*.cpp
    untilize/device/kernels/*.cpp
    untilize/codegen/kernels/*.cpp
    untilize/codegen/kernels/*.h
    untilize_with_unpadding/device/kernels/*.cpp
)
target_sources(
    ttnn_op_data_movement
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_DATA_MOVEMENT_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES
            ${kernels}
            # Existing explicit kernel entries
            reshape_view/device/device/dataflow/reader_reshape_tiled.cpp
            reshape_view/device/device/dataflow/writer_reshape_tiled.cpp
            reshape_view/device/device/rm_reshape_interleaved.cpp
            reshape_view/device/hostdevcommon/common.hpp
            tilize/device/kernels/dataflow/reader_unary_stick_layout_split_rows_singlecore.cpp
            tilize/device/kernels/dataflow/reader_unary_stick_layout_split_rows_multicore.cpp
            untilize/device/kernels/dataflow/reader_unary_start_id.cpp
            untilize/device/kernels/dataflow/writer_unary_stick_layout_split_rows_multi_core.cpp
            tilize_with_val_padding/device/kernels/dataflow/reader_unary_pad_dims_split_rows_multicore.cpp
            tilize_with_val_padding/device/kernels/dataflow/reader_unary_pad_multicore_both_dims.cpp
            untilize_with_unpadding/device/kernels/dataflow/writer_unary_stick_layout_split_rows_multicore.cpp
            tilize/device/kernels/compute/tilize_wh.cpp
            # bcast/
            bcast/bcast_nanobind.hpp
            bcast/device/bcast_device_operation.hpp
            bcast/device/bcast_device_operation_types.hpp
            bcast/device/bcast_multi_core_h_program_factory.hpp
            bcast/device/bcast_multi_core_hw_program_factory.hpp
            bcast/device/bcast_multi_core_w_program_factory.hpp
            bcast/device/bcast_sharded_h_optimised_program_factory.hpp
            bcast/device/bcast_sharded_h_program_factory.hpp
            # chunk/
            chunk/chunk.hpp
            chunk/chunk_nanobind.hpp
            # clone/
            clone/clone.hpp
            clone/clone_nanobind.hpp
            clone/device/clone_device_operation.hpp
            # common/
            common/common.hpp
            common/synthesize_output_shard_spec.hpp
            # concat/
            concat/concat_nanobind.hpp
            concat/device/concat_device_operation.hpp
            concat/device/concat_device_operation_types.hpp
            concat/device/concat_program_factory.hpp
            concat/device/concat_s2i_program_factory.hpp
            concat/device/concat_s2s_multi_program_factory.hpp
            concat/device/concat_block_sharded_program_factory.hpp
            concat/device/concat_s2s_rm_program_factory.hpp
            concat/device/concat_s2s_tiled_program_factory.hpp
            concat/device/concat_tiled_unaligned_program_factory.hpp
            # copy/
            copy/copy_nanobind.hpp
            # data_movement nanobind
            data_movement_nanobind.hpp
            # expand/
            expand/expand.hpp
            expand/expand_nanobind.hpp
            # fill_pad/
            fill_pad/fill_pad_nanobind.hpp
            fill_pad/device/fill_pad_device_operation_types.hpp
            fill_pad/device/fill_pad_program_factory.hpp
            # fill_rm/
            fill_rm/fill_rm_nanobind.hpp
            fill_rm/device/fill_rm_device_operation_types.hpp
            fill_rm/device/fill_rm_program_factory.hpp
            # fold/
            fold/fold.hpp
            fold/fold_nanobind.hpp
            fold/device/fold_device_op.hpp
            # gather/
            gather/gather.hpp
            gather/gather_nanobind.hpp
            gather/device/gather_device_operation.hpp
            gather/device/gather_device_operation_types.hpp
            # get_rows/
            get_rows/get_rows.hpp
            get_rows/get_rows_nanobind.hpp
            # set_rows/
            set_rows/set_rows.hpp
            set_rows/set_rows_nanobind.hpp
            get_rows/device/get_rows_device_operation.hpp
            get_rows/device/get_rows_device_operation_types.hpp
            gather/tosa/gather_tosa.hpp
            gather/tosa/gather_tosa_nanobind.hpp
            # indexed_fill/
            indexed_fill/indexed_fill.hpp
            indexed_fill/indexed_fill_nanobind.hpp
            indexed_fill/device/indexed_fill_device_operation.hpp
            indexed_fill/device/indexed_fill_device_operation_types.hpp
            indexed_fill/device/indexed_fill_program_factory.hpp
            indexed_fill/device/indexed_fill_utils.hpp
            # moe_expert_token_remap/
            moe_expert_token_remap/moe_expert_token_remap.hpp
            moe_expert_token_remap/moe_expert_token_remap_nanobind.hpp
            moe_expert_token_remap/device/moe_expert_token_remap_device_operation.hpp
            # moe_routing_remap/
            moe_routing_remap/moe_routing_remap.hpp
            moe_routing_remap/moe_routing_remap_nanobind.hpp
            moe_routing_remap/device/moe_routing_remap_device_operation.hpp
            # move/
            move/move.hpp
            move/move_nanobind.hpp
            move/device/move_bank_split_program_factory.hpp
            move/device/move_device_operation_types.hpp
            move/device/move_overlap_program_factory.hpp
            move/device/move_program_factory.hpp
            move/device/move_sharded_program_factory.hpp
            # non_zero_indices/
            non_zero_indices/non_zero_indices.hpp
            non_zero_indices/non_zero_indices_nanobind.hpp
            non_zero_indices/device/non_zero_indices_device_operation.hpp
            non_zero_indices/device/non_zero_indices_device_operation_types.hpp
            non_zero_indices/device/non_zero_indices_program_factory.hpp
            # pad/
            pad/pad_nanobind.hpp
            pad/device/pad_device_operation.hpp
            pad/device/pad_device_operation_types.hpp
            pad/device/pad_rm_reader_writer_multi_core_program_factory.hpp
            pad/device/pad_rm_reader_writer_multi_core_default_program_factory.hpp
            pad/device/pad_rm_reader_writer_program_factory.hpp
            pad/device/pad_rm_sharded_height_only_program_factory.hpp
            pad/device/pad_rm_sharded_width_only_program_factory.hpp
            pad/device/pad_tile_multicore_program_factory.hpp
            pad/device/pad_tile_program_factory.hpp
            # permute/
            permute/permute_nanobind.hpp
            permute/device/permute_device_operation.hpp
            # repeat/
            repeat/repeat_nanobind.hpp
            repeat/device/repeat_device_operation.hpp
            repeat/device/repeat_device_operation_types.hpp
            repeat/device/repeat_program_factory_common.hpp
            repeat/device/repeat_program_factory_higher_dim.hpp
            repeat/device/repeat_program_factory_last_dim.hpp
            # repeat_interleave/
            repeat_interleave/repeat_interleave.hpp
            repeat_interleave/repeat_interleave_nanobind.hpp
            # reshape_on_device/
            reshape_on_device/reshape.hpp
            reshape_on_device/reshape_nanobind.hpp
            reshape_on_device/device/reshape_device_operation_types.hpp
            reshape_on_device/device/reshape_op.hpp
            reshape_on_device/device/reshape_rm_program_factory.hpp
            reshape_on_device/device/reshape_tile_program_factory.hpp
            # reshape_view/
            reshape_view/reshape_nanobind.hpp
            reshape_view/reshape_common.hpp
            reshape_view/device/reshape_device_operation.hpp
            reshape_view/device/reshape_device_operation_types.hpp
            reshape_view/device/reshape_row_major_program_factory.hpp
            reshape_view/device/reshape_tiled_program_factory.hpp
            # roll/
            roll/roll.hpp
            roll/roll_nanobind.hpp
            roll/device/roll_device_operation.hpp
            roll/device/roll_device_operation_types.hpp
            roll/device/roll_program_factory.hpp
            # scatter/
            scatter/scatter.hpp
            scatter/scatter_nanobind.hpp
            scatter/scatter_enums.hpp
            scatter/tosa_scatter.hpp
            scatter/tosa_scatter_nanobind.hpp
            scatter/device/scatter_common.hpp
            scatter/device/scatter_device_operation.hpp
            scatter/device/scatter_device_operation_types.hpp
            scatter/device/scatter_program_factory.hpp
            scatter/device/scatter_reduce_bfloat16_program_factory.hpp
            # sharded/
            sharded/sharded_common.hpp
            sharded/interleaved_to_sharded/interleaved_to_sharded_nanobind.hpp
            sharded/interleaved_to_sharded/device/interleaved_to_sharded_op_types.hpp
            sharded/interleaved_to_sharded/device/interleaved_to_sharded_program_factory.hpp
            sharded/reshard/reshard_nanobind.hpp
            sharded/reshard/device/reshard_device_operation.hpp
            sharded/reshard/device/reshard_device_operation_types.hpp
            sharded/reshard/device/reshard_program_factory_generic.hpp
            sharded/reshard/device/reshard_program_factory_same_height.hpp
            sharded/reshard/device/reshard_program_factory_same_width.hpp
            sharded/reshard/device/nd_reshard_program_factory_copy_local.hpp
            sharded/reshard/device/nd_reshard_program_factory_copy_pages.hpp
            sharded/sharded_to_interleaved/sharded_to_interleaved.hpp
            sharded/sharded_to_interleaved/sharded_to_interleaved_nanobind.hpp
            # sharded_partial/
            sharded_partial/interleaved_to_sharded_partial/interleaved_to_sharded_partial.hpp
            sharded_partial/interleaved_to_sharded_partial/interleaved_to_sharded_partial_nanobind.hpp
            sharded_partial/interleaved_to_sharded_partial/device/interleaved_to_sharded_partial_op.hpp
            sharded_partial/interleaved_to_sharded_partial/device/interleaved_to_sharded_partial_op_types.hpp
            sharded_partial/interleaved_to_sharded_partial/device/interleaved_to_sharded_partial_program_factory.hpp
            sharded_partial/sharded_to_interleaved_partial/sharded_to_interleaved_partial.hpp
            sharded_partial/sharded_to_interleaved_partial/sharded_to_interleaved_partial_nanobind.hpp
            sharded_partial/sharded_to_interleaved_partial/device/sharded_to_interleaved_partial_device_operation.hpp
            sharded_partial/sharded_to_interleaved_partial/device/sharded_to_interleaved_partial_device_operation_types.hpp
            sharded_partial/sharded_to_interleaved_partial/device/sharded_to_interleaved_partial_program_factory.hpp
            # slice/
            slice/slice_nanobind.hpp
            slice/device/slice_device_operation.hpp
            slice/device/slice_device_operation_types.hpp
            slice/device/slice_program_factory_rm.hpp
            slice/device/slice_program_factory_rm_sharded.hpp
            slice/device/slice_program_factory_rm_stride.hpp
            slice/device/slice_program_factory_tile.hpp
            slice/device/slice_program_factory_tile_tensor_args.hpp
            # sort/
            sort/sort.hpp
            sort/sort_nanobind.hpp
            sort/device/sort_device_operation.hpp
            sort/device/sort_device_operation_types.hpp
            sort/device/sort_program_factory.hpp
            # split/
            split/split.hpp
            split/split_nanobind.hpp
            split/device/split_device_operation.hpp
            split/device/split_device_operation_types.hpp
            split/device/split_program_factory.hpp
            # squeeze/
            squeeze/squeeze.hpp
            squeeze/squeeze_nanobind.hpp
            # stack/
            stack/stack.hpp
            stack/stack_nanobind.hpp
            # tilize/
            tilize/tilize.hpp
            tilize/tilize_nanobind.hpp
            tilize/device/tilize_device_operation.hpp
            tilize/device/tilize_device_operation_types.hpp
            tilize/device/tilize_multi_core_block_program_factory.hpp
            tilize/device/tilize_multi_core_default_program_factory.hpp
            tilize/device/tilize_multi_core_sharded_program_factory.hpp
            tilize/device/tilize_multi_core_sharded_retile_program_factory.hpp
            tilize/device/tilize_single_core_program_factory.hpp
            # tilize_with_val_padding/
            tilize_with_val_padding/tilize_with_val_padding_nanobind.hpp
            tilize_with_val_padding/device/tilize_with_val_padding_device_operation_types.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_factory_helper.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_multi_core_block_interleaved_program_factory.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_multi_core_default_program_factory.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_multi_core_sharded_program_factory.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_shared_variables.hpp
            tilize_with_val_padding/device/factories/tilize_with_val_padding_single_core_program_factory.hpp
            # transpose/
            transpose/transpose_nanobind.hpp
            transpose/device/transpose_cn_program_factory.hpp
            transpose/device/transpose_device_operation.hpp
            transpose/device/transpose_device_operation_types.hpp
            transpose/device/transpose_hc_rm_program_factory.hpp
            transpose/device/transpose_hc_sharded_program_factory.hpp
            transpose/device/transpose_hc_tiled_interleaved_program_factory.hpp
            transpose/device/transpose_hc_tiled_program_factory.hpp
            transpose/device/transpose_wh_program_factory.hpp
            transpose/device/transpose_wh_sharded_program_factory.hpp
            transpose/device/transpose_utils.hpp
            transpose/device/transpose_wh_sharded_rm_program_factory.hpp
            # unsqueeze/
            unsqueeze/unsqueeze.hpp
            unsqueeze/unsqueeze_nanobind.hpp
            # untilize/
            untilize/untilize_nanobind.hpp
            untilize/device/untilize_device_operation.hpp
            untilize/device/untilize_device_operation_types.hpp
            untilize/device/factories/untilize_multi_core_block_program_factory.hpp
            untilize/device/factories/untilize_multi_core_input_and_output_nd_shard_type_and_shard_spec_identical_program_factory.hpp
            untilize/device/factories/untilize_multi_core_input_and_output_shard_type_and_shard_spec_identical_program_factory.hpp
            untilize/device/factories/untilize_multi_core_nd_shard_input_program_factory.hpp
            untilize/device/factories/untilize_multi_core_parallelize_column_program_factory.hpp
            untilize/device/factories/untilize_multi_core_program_factory.hpp
            untilize/device/factories/untilize_multi_core_sub_core_grids_program_factory.hpp
            untilize/device/factories/untilize_single_core_program_factory.hpp
            # untilize_with_unpadding/
            untilize_with_unpadding/untilize_with_unpadding_nanobind.hpp
            untilize_with_unpadding/device/untilize_with_unpadding_device_operation.hpp
            untilize_with_unpadding/device/untilize_with_unpadding_device_operation_types.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_block_interleaved_program_factory.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_interleaved_program_factory.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_sharded_program_factory.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_shared_variables.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_single_core_program_factory.hpp
            untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_nd_sharded_program_factory.hpp
            # view/
            view/view.hpp
            view/view_nanobind.hpp
    PRIVATE
        ${TTNN_OP_DATA_MOVEMENT_SRCS}
)

target_include_directories(ttnn_op_data_movement PRIVATE ${FixmeOpIncDirs})
target_link_libraries(ttnn_op_data_movement PUBLIC TTNN::Core PRIVATE TT::Metalium)

install(
    TARGETS
        ttnn_op_data_movement
    FILE_SET
    api
        COMPONENT ttnn-dev
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/data_movement
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_data_movement LIBRARY COMPONENT tar)

# Python bindings for this op are registered directly on the shared `ttnn`
# Python module target here, rather than in the centrally-owned
# ttnn/sources.cmake — the target itself is necessarily shared (nanobind
# builds one Python extension module), but which file lists a given op's
# own registration source doesn't need to be. `ttnn` only exists when
# WITH_PYTHON_BINDINGS is on, hence the guard.
#
# The actual file list (TTNN_OP_DATA_MOVEMENT_NANOBIND_SRCS) lives in sources.cmake, not here: this
# file carries metalium-developers-infra as a required co-owner (so infra
# can land sweeping build-system changes), and routine add/remove/rename of
# a nanobind source shouldn't need to go through infra. This wiring line
# itself is build logic and is expected to change rarely.
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_DATA_MOVEMENT_NANOBIND_SRCS})
endif()
