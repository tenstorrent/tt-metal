# Source files for tt_metal jit_build tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_JIT_BUILD_SRC
    test_compile_stress.cpp
    test_compiler_version.cpp
    test_depend.cpp
    test_file_renamer.cpp
    test_firmware_build_dedup.cpp
    test_jit_build_telemetry.cpp
    test_jit_compile_deduper.cpp
    test_jit_server_cache_pruner.cpp
    test_kernel_signature_parser.cpp
    test_named_ct_arg_channels.cpp
    test_named_ct_arg_map.cpp
    test_noc_counters_build.cpp
    test_pch_build.cpp
    test_queued_kernel_builds.cpp
    test_remote_compile_coordinator.cpp
    test_riscv_pmc_build.cpp
    test_sfpu_replay_opt_out.cpp
    test_sync_build_steps.cpp
    test_trisc2_rvv.cpp
)
