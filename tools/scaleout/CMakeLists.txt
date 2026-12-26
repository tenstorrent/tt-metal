project(scaleout_tools)

include(sources.cmake)

add_executable(run_cluster_validation)
target_sources(run_cluster_validation PRIVATE ${RUN_CLUSTER_VALIDATION_SRCS})

add_executable(run_fabric_manager)
target_sources(run_fabric_manager PRIVATE ${RUN_FABRIC_MANAGER_SRCS})

# Library target
add_library(scaleout_tools OBJECT)
add_library(TT::ScaleoutTools ALIAS scaleout_tools)

include(protobuf)

# GENERATE_PROTO_FILES feeds these into a custom build command, which needs absolute paths
# (a relative path would be resolved against the build dir, not this source dir).
list(TRANSFORM SCALEOUT_PROTO_SCHEMAS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

set(GENERATED_PROTO_SRCS)
foreach(PROTO_FILE ${SCALEOUT_PROTO_SCHEMAS})
    GENERATE_PROTO_FILES(${PROTO_FILE} OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
    list(APPEND GENERATED_PROTO_SRCS ${PROTO_SRCS})
endforeach()

# Ensure protobufs are generated before compiling the executable
add_custom_target(scaleout_generated_protos DEPENDS ${GENERATED_PROTO_SRCS})
add_dependencies(run_cluster_validation scaleout_generated_protos)

# TODO: Should refactor into an API directory
target_sources(
    scaleout_tools
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${SCALEOUT_TOOLS_API_HEADERS}
    PRIVATE
        ${SCALEOUT_TOOLS_SRCS}
        ${GENERATED_PROTO_SRCS}
)

target_include_directories(scaleout_tools PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(scaleout_tools SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_include_directories(run_cluster_validation PRIVATE "$<TARGET_PROPERTY:TT::Metalium,INCLUDE_DIRECTORIES>")
target_include_directories(run_cluster_validation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(run_cluster_validation SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_include_directories(run_fabric_manager PRIVATE "$<TARGET_PROPERTY:TT::Metalium,INCLUDE_DIRECTORIES>")
target_include_directories(run_fabric_manager PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(run_fabric_manager SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    scaleout_tools
    PUBLIC
        TT::STL
        umd::tt-umd
    PRIVATE
        enchantum::enchantum
        tt-logger::tt-logger
        $<BUILD_INTERFACE:protobuf::libprotobuf>
)

# yaml-cpp is a static library, and it is already linked into libtt_metal.so and libtt-umd.so (which every consumer
# of scaleout_tools links, directly or via umd::tt-umd) and exported from them. Linking it into scaleout_tools as
# well would propagate it to every consumer (the objects of this OBJECT library are linked into them directly),
# giving each executable a second copy of yaml-cpp that ASan reports as an ODR violation (e.g. on the vtable of
# YAML::Exception). Take only its headers and resolve the symbols from the shared libraries.
target_include_directories(
    scaleout_tools
    SYSTEM
    PUBLIC
        "$<BUILD_INTERFACE:$<TARGET_PROPERTY:yaml-cpp::yaml-cpp,INTERFACE_INCLUDE_DIRECTORIES>>"
)

# Do not export scaleout_tools' symbols from the shared libraries it is linked into (libtt_metal.so
# via TT::Metalium and TT::Metalium::Fabric). This extends to the generated protobuf message classes
# the same treatment libprotobuf already gets in third_party/CMakeLists.txt ("Setting visibility to
# hidden to avoid symbol conflicts with other protobuf libraries when tt-metal package is used").
#
# libprotobuf being hidden is not sufficient on its own. Every generated .pb.cc also defines a
# `descriptor_table_<file>_2eproto` object plus an AddDescriptorsRunner static initializer, and those
# were still exported with default visibility. Any consumer that compiles these same schemas against
# its own protobuf -- which it must, because we forward-declare the message types in public headers
# (e.g. CablingGenerator::generate_factory_system_descriptor returns one by value) and do not install
# the generated headers -- ends up defining the same symbols. The executable wins the global symbol
# lookup scope, so libtt_metal.so's references to its own descriptor tables get preempted by the
# consumer's; shared library initializers run first, so our protobuf calls AddDescriptors on THEIR
# table, consumes its call_once flag, and registers the file into OUR descriptor pool. Their pool is
# left empty and their first reflection-based call (TextFormat::ParseFromString, say) aborts in
# AssignDescriptorsImpl on "CHECK failed: file != nullptr"
# (generated_message_reflection.cc:3012). Hiding these symbols makes each module resolve to its own
# copy and register into its own pool.
#
# NOTE: run_fabric_manager and the tools/tests/scaleout targets already link TT::ScaleoutTools
# directly, so they are unaffected -- they get their own copy of these objects. Targets that reach
# scaleout_tools only transitively through tt_metal must link TT::ScaleoutTools explicitly; see
# run_cluster_validation below and test_link_retraining in tools/tests/scaleout/CMakeLists.txt.
set_target_properties(
    scaleout_tools
    PROPERTIES
        CXX_VISIBILITY_PRESET
            "hidden"
        VISIBILITY_INLINES_HIDDEN
            TRUE
)

# We are adding yaml-cpp include like this to avoid including
# scaleout_tools headers because that would cause protobuf issues.
target_include_directories(
    run_cluster_validation
    SYSTEM
    PRIVATE
        $<TARGET_PROPERTY:yaml-cpp::yaml-cpp,INTERFACE_INCLUDE_DIRECTORIES>
)

# TT::ScaleoutTools is required explicitly: this target's sources call into scaleout_tools (and
# include its generated protobuf headers), and those symbols are no longer exported from
# libtt_metal.so. Matches how run_fabric_manager already links.
target_link_libraries(
    run_cluster_validation
    PRIVATE
        TT::ScaleoutTools
        enchantum::enchantum
        protobuf::libprotobuf
        tt_metal
        cxxopts::cxxopts
)

# Separate binary to get functional coverage for CI. End user fabric manager tool is productized at https://github.com/tenstorrent/tt-fabric-manager
target_link_libraries(
    run_fabric_manager
    PRIVATE
        TT::ScaleoutTools
        enchantum::enchantum
        protobuf::libprotobuf
        tt_metal
)
target_compile_features(scaleout_tools PUBLIC cxx_std_20)
tt_reuse_precompile_headers(scaleout_tools TT::CommonPCH)

install(TARGETS scaleout_tools EXPORT Metalium LIBRARY COMPONENT metalium-runtime FILE_SET api COMPONENT metalium-dev)

add_executable(2d_big_mesh_cabling_gen)
target_sources(2d_big_mesh_cabling_gen PRIVATE ${SCALEOUT_2D_BIG_MESH_CABLING_GEN_SRCS})

set_target_properties(
    2d_big_mesh_cabling_gen
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

add_dependencies(2d_big_mesh_cabling_gen scaleout_generated_protos)

target_include_directories(2d_big_mesh_cabling_gen SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    2d_big_mesh_cabling_gen
    PRIVATE
        scaleout_tools
        protobuf::libprotobuf
        cxxopts::cxxopts
)

add_executable(run_cabling_generator)
target_sources(run_cabling_generator PRIVATE ${RUN_CABLING_GENERATOR_SRCS})

set_target_properties(
    run_cabling_generator
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

add_dependencies(run_cabling_generator scaleout_generated_protos)

target_include_directories(run_cabling_generator SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    run_cabling_generator
    PRIVATE
        scaleout_tools
        protobuf::libprotobuf
        cxxopts::cxxopts
)

add_executable(run_regen_descriptors)
target_sources(run_regen_descriptors PRIVATE ${RUN_REGEN_DESCRIPTORS_SRCS})

set_target_properties(
    run_regen_descriptors
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

add_dependencies(run_regen_descriptors scaleout_generated_protos)

target_include_directories(run_regen_descriptors SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    run_regen_descriptors
    PRIVATE
        scaleout_tools
        protobuf::libprotobuf
        cxxopts::cxxopts
)

add_executable(generate_cluster_descriptor)
target_sources(generate_cluster_descriptor PRIVATE ${GENERATE_CLUSTER_DESCRIPTOR_SRCS})

set_target_properties(
    generate_cluster_descriptor
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

add_dependencies(generate_cluster_descriptor scaleout_generated_protos)

target_include_directories(generate_cluster_descriptor SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    generate_cluster_descriptor
    PRIVATE
        scaleout_tools
        protobuf::libprotobuf
        cxxopts::cxxopts
)

add_executable(detect_bh_galaxy_revision)
target_sources(detect_bh_galaxy_revision PRIVATE ${DETECT_BH_GALAXY_REVISION_SRCS})

set_target_properties(
    detect_bh_galaxy_revision
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

add_dependencies(detect_bh_galaxy_revision scaleout_generated_protos)

target_include_directories(detect_bh_galaxy_revision SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(
    detect_bh_galaxy_revision
    PRIVATE
        scaleout_tools
        enchantum::enchantum
        protobuf::libprotobuf
)

# Generate MGD library
add_library(generate_mgd_lib OBJECT)
target_sources(generate_mgd_lib PRIVATE ${GENERATE_MGD_LIB_SRCS})

add_dependencies(
    generate_mgd_lib
    scaleout_generated_protos
    fabric_generated_protos
    fabric
)

target_include_directories(
    generate_mgd_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/generate_mgd
)
target_include_directories(
    generate_mgd_lib
    SYSTEM
    PUBLIC
        ${CMAKE_CURRENT_BINARY_DIR}
        $<TARGET_PROPERTY:fabric,BINARY_DIR>
)

target_link_libraries(
    generate_mgd_lib
    PUBLIC
        scaleout_tools
        protobuf::libprotobuf
)

# Generate MGD CLI tool (standalone, links against fabric for protobuf implementation)
add_executable(generate_mgd)
target_sources(generate_mgd PRIVATE ${GENERATE_MGD_SRCS})

add_dependencies(
    generate_mgd
    scaleout_generated_protos
    fabric_generated_protos
    fabric
)

set_target_properties(
    generate_mgd
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)

target_include_directories(
    generate_mgd
    SYSTEM
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
        $<TARGET_PROPERTY:fabric,BINARY_DIR>
)

target_sources(generate_mgd PRIVATE $<TARGET_OBJECTS:fabric>)

target_link_libraries(
    generate_mgd
    PRIVATE
        generate_mgd_lib
        scaleout_tools
        tt_metal
        protobuf::libprotobuf
        cxxopts::cxxopts
)

if(ENABLE_DISTRIBUTED)
    # MPI stress test: ring-based sendrecv packet validation across all ranks
    add_executable(run_mpi_stress_test)
    target_sources(run_mpi_stress_test PRIVATE ${RUN_MPI_STRESS_TEST_SRCS})

    set_target_properties(
        run_mpi_stress_test
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${Metalium_BINARY_DIR}/tools/scaleout
    )

    target_link_libraries(run_mpi_stress_test PRIVATE OpenMPI::MPI)

    # tt-run-rank wraps each workload process. tt-run-guard watches the launcher and signals the MPI job.
    # Always built; the graceful parts need PMIx, taken from the MPI install that launches the
    # job: the ULFM install tt_metal/distributed links, else the MPI it falls back to (find_package(MPI): every Open
    # MPI 5 installs its PMIx with it), else the distribution's libpmix. Header and library come from the same install.
    # Without PMIx it still wraps and guards, and tt-run forces a stop through the launcher instead of a graceful one.
    # OpenMPI::MPI is not defined yet at this point of the configure, so its properties cannot be read here.
    set(TT_RUN_RANK_ULFM_PREFIX
        /opt/openmpi-v5.0.7-ulfm
        CACHE PATH
        "The ULFM Open MPI install tt-run-rank takes PMIx from first"
    )
    set(_tt_run_rank_pmix_hints ${TT_RUN_RANK_ULFM_PREFIX}/include)
    if(NOT EXISTS ${TT_RUN_RANK_ULFM_PREFIX}/include/pmix_tool.h)
        find_package(MPI QUIET COMPONENTS C)
        if(MPI_C_FOUND)
            list(APPEND _tt_run_rank_pmix_hints ${MPI_C_INCLUDE_DIRS})
        endif()
    endif()
    list(APPEND _tt_run_rank_pmix_hints /usr/lib/x86_64-linux-gnu/pmix2/include)
    # NO_CACHE: looked up on every configure, so a changed TT_RUN_RANK_ULFM_PREFIX (or MPI) is followed and the header
    # and the library always come from one install.
    find_path(TT_RUN_RANK_PMIX_INCLUDE pmix_tool.h PATHS ${_tt_run_rank_pmix_hints} NO_DEFAULT_PATH NO_CACHE)
    if(TT_RUN_RANK_PMIX_INCLUDE)
        get_filename_component(_tt_run_rank_pmix_prefix ${TT_RUN_RANK_PMIX_INCLUDE} DIRECTORY)
        find_library(
            TT_RUN_RANK_PMIX_LIB
            pmix
            PATHS
                ${_tt_run_rank_pmix_prefix}/lib
                ${_tt_run_rank_pmix_prefix}/lib64
            NO_DEFAULT_PATH
            NO_CACHE
        )
    endif()
    add_executable(tt-run-rank src/tt_run_rank.cpp)
    add_executable(tt-run-guard src/tt_run_guard.cpp)
    # Build both launcher tools when building the rank wrapper explicitly.
    add_dependencies(tt-run-rank tt-run-guard)
    foreach(tool IN ITEMS tt-run-rank tt-run-guard)
        target_sources(
            ${tool}
            PRIVATE
                src/tt_run_common.cpp
                tt_run/rank_report_json.cpp
        )
        target_include_directories(${tool} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(
            ${tool}
            PRIVATE
                Threads::Threads
                nlohmann_json::nlohmann_json
        )
        set_target_properties(
            ${tool}
            PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY
                    ${Metalium_BINARY_DIR}/tools/scaleout
        )
        if(TT_RUN_RANK_PMIX_INCLUDE AND TT_RUN_RANK_PMIX_LIB)
            get_filename_component(_tt_run_rank_pmix_dir ${TT_RUN_RANK_PMIX_LIB} DIRECTORY)
            target_compile_definitions(${tool} PRIVATE TT_RUN_RANK_HAS_PMIX)
            target_include_directories(${tool} SYSTEM PRIVATE ${TT_RUN_RANK_PMIX_INCLUDE})
            target_link_libraries(${tool} PRIVATE ${TT_RUN_RANK_PMIX_LIB})
            set_target_properties(
                ${tool}
                PROPERTIES
                    BUILD_RPATH
                        "${_tt_run_rank_pmix_dir}"
                    INSTALL_RPATH
                        "${_tt_run_rank_pmix_dir}"
            )
        endif()
    endforeach()
    target_link_libraries(tt-run-rank PRIVATE ${CMAKE_DL_LIBS})
    if(NOT (TT_RUN_RANK_PMIX_INCLUDE AND TT_RUN_RANK_PMIX_LIB))
        message(WARNING "tt-run tools built without PMIx: graceful MPI job control is unavailable")
    endif()
    if(TT_INSTALL)
        install(
            TARGETS
                tt-run-rank
                tt-run-guard
            RUNTIME
                DESTINATION ${CMAKE_INSTALL_BINDIR}
                COMPONENT metalium-runtime
        )
    endif()

    # Generate rank bindings tool
    add_executable(generate_rank_bindings)
    target_sources(generate_rank_bindings PRIVATE ${GENERATE_RANK_BINDINGS_SRCS})

    set_target_properties(
        generate_rank_bindings
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${Metalium_BINARY_DIR}/tools/scaleout
            BUILD_RPATH
                "$ORIGIN/../../lib"
            INSTALL_RPATH
                "$ORIGIN/../lib"
    )

    add_dependencies(
        generate_rank_bindings
        scaleout_generated_protos
        fabric_generated_protos
        fabric
    )

    target_include_directories(
        generate_rank_bindings
        PRIVATE
            "$<TARGET_PROPERTY:TT::Metalium,INCLUDE_DIRECTORIES>"
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        SYSTEM
        PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}
            $<TARGET_PROPERTY:fabric,BINARY_DIR>
    )

    target_link_libraries(
        generate_rank_bindings
        PRIVATE
            scaleout_tools
            tt_metal
            OpenMPI::MPI
            protobuf::libprotobuf
            cxxopts::cxxopts
    )
    target_compile_definitions(generate_rank_bindings PRIVATE OPEN_MPI=1)

    # Install generate_rank_bindings executable
    if(TT_INSTALL)
        install(
            TARGETS
                generate_rank_bindings
            RUNTIME
                DESTINATION ${CMAKE_INSTALL_BINDIR}
                COMPONENT metalium-runtime
        )

        # PGDs used by PhysicalGroupingDescriptor::find_and_load() (default + arch/cluster-specific under
        # TT_METAL_HOME/tests/tt_metal/tt_fabric/physical_groupings/). Mirror that tree under the install datadir.
        file(
            GLOB _generate_rank_bindings_pgd_files
            CONFIGURE_DEPENDS
            "${CMAKE_SOURCE_DIR}/tests/tt_metal/tt_fabric/physical_groupings/*.textproto"
        )
        if(_generate_rank_bindings_pgd_files)
            install(
                FILES
                    ${_generate_rank_bindings_pgd_files}
                DESTINATION ${CMAKE_INSTALL_DATADIR}/tt-metalium/tests/tt_metal/tt_fabric/physical_groupings
                COMPONENT metalium-runtime
            )
        endif()
    endif()
endif()

# First-step triage, device side. Driven by kmd_triage/device_side.sh from the
# exabox health check. Deliberately depends on nothing in this repo: it reaches
# tt-kmd through its ioctl interface so it still reports on a host where the
# runtime will not load, which is exactly when triage is needed. Keep it that
# way -- linking tt_metal or UMD here would defeat the point.
find_package(Threads REQUIRED)

add_executable(kmd_triage)
target_sources(kmd_triage PRIVATE ${KMD_TRIAGE_SRCS})

# Stated rather than inherited from CMAKE_CXX_STANDARD: the source uses
# designated initializers, so C++20 is a hard requirement, not a preference.
target_compile_features(kmd_triage PRIVATE cxx_std_20)

target_link_libraries(kmd_triage PRIVATE Threads::Threads)

set_target_properties(
    kmd_triage
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${Metalium_BINARY_DIR}/tools/scaleout
)
