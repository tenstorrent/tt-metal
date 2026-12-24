# Fabric decode: reads one rank's manifest and capture, and turns the bytes capture read into typed values.
#
# fabric_decode_core is everything decode does short of the tool. It reads its inputs through capture's readers
# (read_manifest_file, load_capture), so it links fabric_capture_core, and through it tt_metal for the manifest's model,
# nlohmann_json and TT::STL. It opens no chip and starts none of the runtime.
add_library(fabric_decode_core STATIC)
target_sources(
    fabric_decode_core
    PRIVATE
        fabric_decode_activity.cpp
        fabric_decode_capture.cpp
        fabric_decode_findings.cpp
        fabric_decode_inputs.cpp
        fabric_decode_interpret.cpp
        fabric_decode_mesh_geometry.cpp
        fabric_decode_packet_header.cpp
        fabric_decode_packet_path.cpp
        fabric_decode_rank.cpp
        fabric_decode_read.cpp
        fabric_decode_router.cpp
        fabric_decode_router_analysis.cpp
        fabric_decode_routing.cpp
        fabric_decode_routing_table.cpp
        fabric_decode_slot_states.cpp
        fabric_decode_stream_registers.cpp
        fabric_decode_uncredited_at_peer.cpp
)
target_include_directories(fabric_decode_core PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(
    fabric_decode_core
    PUBLIC
        fabric_capture_core
        fabric_visualizer_common
)

# fabric_decode: the tool, one process per rank's capture. It sits beside fabric_capture in build/tools. Only the tool
# links the build identity, which it hands the core for the decoded file's provenance.
add_executable(fabric_decode fabric_decode_main.cpp)
target_link_libraries(
    fabric_decode
    PRIVATE
        fabric_decode_core
        fabric_visualizer_build_identity
        cxxopts::cxxopts
)
set_target_properties(
    fabric_decode
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/tools
)

if(NOT TT_METAL_SKIP_LINKING AND (NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR))
    set(ui_dir "${CMAKE_CURRENT_SOURCE_DIR}/../ui")
    set(ui_build_dir "${PROJECT_BINARY_DIR}/fabric_visualizer")
    file(
        CONFIGURE
        OUTPUT "${ui_build_dir}/tsconfig.json"
        CONTENT
            [=[
{
  "extends": "@ui_dir@/tsconfig.json",
  "compilerOptions": { "rootDirs": ["@ui_dir@/js", "."] }
}
]=]
        @ONLY
    )
    add_custom_command(
        OUTPUT
            "${ui_build_dir}/decoded_types.d.ts"
        COMMAND
            fabric_decode --emit-ts --output "${ui_build_dir}/decoded_types.d.ts"
        DEPENDS
            fabric_decode
        VERBATIM
    )
    add_custom_target(fabric_visualizer_types ALL DEPENDS "${ui_build_dir}/decoded_types.d.ts")
endif()
