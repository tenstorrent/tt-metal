include(CTest)
enable_testing()

set(SOURCES
    core/tensor_utils_test.cpp
    core/mesh_1x2_utils_test.cpp
    core/scoped_test.cpp
    core/clip_grad_norm_test.cpp
    core/parameter_dtype_test.cpp
    core/synchronize_tensor_test.cpp
    core/clip_grad_norm_tp_test.cpp
    core/random_tests.cpp
    core/program_utils_test.cpp
    core/two_command_queues_test.cpp
    model/linear_regression_ddp_test.cpp
    model/model_names_test.cpp
    model/gpt2s_test.cpp
    model/linear_regression_full_test.cpp
    model/weight_tying_test.cpp
    ttnn_fixed/concat_op_test.cpp
    ttnn_fixed/distributed/distributed_ttnn_ops_test.cpp
    ttnn_fixed/trivial_ttnn_ops_test.cpp
    ttnn_fixed/matmuls_test.cpp
    ttnn_fixed/reduce_ops_test.cpp
    ttnn_fixed/dropout_op_test.cpp
    ttnn_fixed/slice_op_test.cpp
    autograd/autograd_tensor.cpp
    autograd/autograd_test.cpp
    autograd/module_base_parameters_test.cpp
    schedulers/schedulers_test.cpp
    tokenizers/char_tokenizer_trainer_test.cpp
    tokenizers/char_tokenizer_test.cpp
    3rd_party/xtensor_test.cpp
    datasets/in_memory_token_dataset_test.cpp
    datasets/random_split_test.cpp
    datasets/utils_test.cpp
    datasets/generators_test.cpp
    datasets/dataloader_test.cpp
    optimizers/adamw_composite_test.cpp
    optimizers/bf16_parameter_guard_test.cpp
    optimizers/sgd_test.cpp
    optimizers/adamw_test.cpp
    optimizers/muon_composite_test.cpp
    ops/newton_schulz_op_test.cpp
    ops/frobenius_normalize_test.cpp
    ops/clip_grad_norm_op_test.cpp
    ops/k_split_gram_matmul_op_test.cpp
    ops/all_gather_minimal_matmul_outer_dim_stripe_layout_test.cpp
    ops/minimal_matmul_row_reduce_scatter_stripe_layout_test.cpp
    optimizers/adamw_fp32_parameter_test.cpp
    ops/matmul_op_test.cpp
    ops/grad_skipping_test.cpp
    optimizers/no_op_test.cpp
    serialization/model_serializer_test.cpp
    serialization/flatbuffer_serializer_test.cpp
    serialization/tensor_serializer_test.cpp
    serialization/safetensors_test.cpp
    serialization/get_value_type_test.cpp
    ops/cross_entropy_fw_op_test.cpp
    ops/select_target_logit_op_test.cpp
    ops/subtract_at_target_op_test.cpp
    ops/layernorm_composite_test.cpp
    ops/distributed/comm_ops_test.cpp
    ops/distributed/all_gather_minimal_matmul_outer_dim_async_test.cpp
    ops/distributed/minimal_matmul_row_reduce_scatter_async_test.cpp
    ops/distributed/ring_shift_test.cpp
    ops/distributed/cp_sharding_test.cpp
    ops/distributed/ring_sdpa_test.cpp
    ops/distributed/ring_sdpa_schedule_test.cpp
    ops/distributed/ring_attention_merge_test.cpp
    ops/distributed/ring_sdpa_chunk_test.cpp
    ops/distributed/sdpa_span_mask_mesh_test.cpp
    ops/distributed/mesh_workload_cache_hit_test.cpp
    ops/distributed/gumbel_sample_mesh_test.cpp
    ops/distributed/concat_slice_mesh_test.cpp
    ops/distributed/moe_ep_mesh_test.cpp
    ops/distributed/vocab_parallel_cross_entropy_loss_test.cpp
    ops/linear_op_test.cpp
    ops/profiler_no_op_test.cpp
    ops/program_cache_placement_test.cpp
    ops/cross_entropy_bw_op_test.cpp
    ops/rope_test.cpp
    ops/rmsnorm_op_test.cpp
    ops/rmsnorm_planner_test.cpp
    ops/polynorm_op_test.cpp
    ops/unary_ops_test.cpp
    ops/embedding_op_test.cpp
    ops/softmax_test.cpp
    ops/softmax_backward_op_test.cpp
    ops/silu_op_test.cpp
    ops/qkv_causal_conv1d_silu_op_test.cpp
    ops/chunk_gated_delta_rule_fw_composite_test.cpp
    ops/sdpa_fw_op_test.cpp
    ops/sdpa_bw_op_test.cpp
    ops/layernorm_bw_fused_op_test.cpp
    ops/layernorm_fw_fused_op_test.cpp
    ops/swiglu_op_test.cpp
    ops/swiglu_packed_op_test.cpp
    ops/swigluoai_op_test.cpp
    ops/chunk_gated_delta_rule_bw_op_test.cpp
    ops/moe_ffn_swiglu_op_test.cpp
    ops/moe_group_op_test.cpp
    ops/moe_ungroup_op_test.cpp
    ops/moe_profile_sweep_test.cpp
    ops/binary_ops_fw_test.cpp
    ops/binary_ops_bw_test.cpp
    ops/concat_slice_op_test.cpp
    ops/conv3d_op_test.cpp
    ops/mla_kv_assemble_op_test.cpp
    ops/multi_head_test.cpp
    ops/variable_matmul_test.cpp
    utils/memory_utils_test.cpp
    utils/training_utils_test.cpp
    ops/mla_q_rope_op_test.cpp
    ops/gumbel_sample_op_test.cpp
)

add_executable(ttml_tests ${SOURCES})
target_link_libraries(
    ttml_tests
    GTest::gmock_main
    ttml
)

# Reuse the ttml precompiled header for test compilation.
# Force -fPIC to match ttml's compile flags (executables default to -fPIE,
# which is incompatible with library PCH in Clang).
set_target_properties(
    ttml_tests
    PROPERTIES
        POSITION_INDEPENDENT_CODE
            TRUE
        INSTALL_RPATH
            "$ORIGIN/../lib"
)
target_compile_options(ttml_tests PRIVATE -fPIC)
tt_reuse_precompile_headers(ttml_tests ttml_pch)
install(TARGETS ttml_tests RUNTIME COMPONENT ttml-validation)

# GCC emits a false -Wnonnull for the std::equal in xtensor's xbroadcast::has_linear_assign.
# This is GCC bug 105705, which is open and has no fixed release.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_source_files_properties(
        ops/binary_ops_bw_test.cpp
        PROPERTIES
            COMPILE_OPTIONS
                "-Wno-error=nonnull"
    )
endif()

add_definitions(-DTEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")

# Define the target file location
set(TOKENIZER_URL "https://huggingface.co/togethercomputer/RedPajama-INCITE-Chat-3B-v1/resolve/main/tokenizer.json")
set(TOKENIZER_FILE "${CMAKE_SOURCE_DIR}/data/tokenizer.json")

# Check if the file already exists before downloading
if(NOT EXISTS "${TOKENIZER_FILE}")
    message(STATUS "Downloading Tokenizer text file to ${TOKENIZER_FILE}")
    file(
        DOWNLOAD
            ${TOKENIZER_URL}
            ${TOKENIZER_FILE}
        SHOW_PROGRESS
    )
else()
    message(STATUS "Tokenizer text file already exists at ${TOKENIZER_FILE}, skipping download.")
endif()

add_definitions(-DTEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
add_definitions(-DTEST_LOCAL_DATA_DIR="${CMAKE_SOURCE_DIR}/tt-train/tests/local_data")

include(GoogleTest)
gtest_discover_tests(ttml_tests)

add_executable(swiglu_fusion_benchmark benchmark/swiglu_fusion_benchmark.cpp)
target_link_libraries(
    swiglu_fusion_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(swiglu_fusion_benchmark ttml_pch)

add_executable(moe_ffn_swiglu_benchmark benchmark/moe_ffn_swiglu_benchmark.cpp)
target_link_libraries(
    moe_ffn_swiglu_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(moe_ffn_swiglu_benchmark ttml_pch)

add_executable(sdpa_fw_benchmark benchmark/sdpa_fw_benchmark.cpp)
target_link_libraries(
    sdpa_fw_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(sdpa_fw_benchmark ttml_pch)

add_executable(sdpa_bw_benchmark benchmark/sdpa_bw_benchmark.cpp)
target_link_libraries(
    sdpa_bw_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(sdpa_bw_benchmark ttml_pch)

add_executable(sdpa_span_mask_benchmark benchmark/sdpa_span_mask_benchmark.cpp)
target_link_libraries(
    sdpa_span_mask_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(sdpa_span_mask_benchmark ttml_pch)

add_executable(swiglu_packed_benchmark benchmark/swiglu_packed_benchmark.cpp)
target_link_libraries(
    swiglu_packed_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(swiglu_packed_benchmark ttml_pch)

add_executable(ring_attention_benchmark benchmark/ring_attention_benchmark.cpp)
target_link_libraries(
    ring_attention_benchmark
    PUBLIC
        ttml
        TTNN::TTNN
)
tt_reuse_precompile_headers(ring_attention_benchmark ttml_pch)
############################################################################################################################
# Benchmark tests (using Google Benchmark)
# Only available when building via tt-metal (Build from tt-train would require adding new dependency)
############################################################################################################################

if(TARGET benchmark::benchmark)
    set(BENCHMARK_SOURCES
        benchmark/matmuls_benchmark.cpp
        benchmark/from_vector_benchmark.cpp
        benchmark/adamw_benchmark.cpp
        benchmark/frobenius_normalize_benchmark.cpp
        benchmark/clip_grad_norm_benchmark.cpp
        benchmark/polynorm_fusion_benchmark.cpp
        benchmark/rmsnorm_benchmark.cpp
        benchmark/grad_skipping_benchmark.cpp
        benchmark/gram_matmul_benchmark.cpp
        benchmark/mla_q_rope_benchmark.cpp
        benchmark/mla_kv_assemble_benchmark.cpp
        benchmark/transpose_matmul_benchmark.cpp
        benchmark/qkv_causal_conv1d_silu_benchmark.cpp
    )

    foreach(BENCH_SRC ${BENCHMARK_SOURCES})
        get_filename_component(BENCH_TARGET ${BENCH_SRC} NAME_WE)
        add_executable(${BENCH_TARGET} ${BENCH_SRC})
        target_link_libraries(
            ${BENCH_TARGET}
            PUBLIC
                ttml
                TTNN::TTNN
                benchmark::benchmark
        )
        target_include_directories(${BENCH_TARGET} PRIVATE "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>")
        tt_reuse_precompile_headers(${BENCH_TARGET} ttml_pch)
    endforeach()
endif()
