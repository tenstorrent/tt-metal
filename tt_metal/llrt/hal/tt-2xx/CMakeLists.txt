# HAL_2xx - Hardware Abstraction Layer for Quasar

include(sources.cmake)

# FIXME: Don't want to be reaching above to project dir
# Prefer a library target to be explicit about the dependency in CMake
set(HAL_INCLUDE_DIRS
    .
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/tt_metal
    ${PROJECT_SOURCE_DIR}/tt_metal/llrt
)

add_library(qa_hal OBJECT ${QA_HAL_SRC})
add_dependencies(qa_hal hal_generate_dev_msgs_header)
target_sources(qa_hal PRIVATE ${QA_HAL_SOURCES})
set_source_files_properties(
    ${QA_HAL_VARIANT_L1_SOURCES}
    PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION
            TRUE
)
target_sources(qa_hal PRIVATE ${QA_HAL_VARIANT_L1_SOURCES})
target_include_directories(qa_hal BEFORE PRIVATE ${HAL_INCLUDE_DIRS})
target_include_directories(
    qa_hal
    SYSTEM
    PRIVATE
        ${PROJECT_SOURCE_DIR}/tt_metal/hw/inc/internal/tt-2xx/quasar
        ${PROJECT_SOURCE_DIR}/tt_metal/tt-llk/tt_llk_quasar/common/inc
)
target_link_libraries(
    qa_hal
    PRIVATE
        Tracy::TracyClient
        hw
        ${TT_METAL_FMT_TARGET}
        umd::tt-umd
        TT::STL
        tt-logger::tt-logger
)

add_library(hal_2xx STATIC)
add_dependencies(hal_2xx hal_generate_dev_msgs_header)
add_library(HAL::2xx ALIAS hal_2xx)
target_sources(hal_2xx PRIVATE ${HAL_2XX_SOURCES})
target_include_directories(hal_2xx BEFORE PRIVATE ${HAL_INCLUDE_DIRS})
target_link_libraries(
    hal_2xx
    PUBLIC
        qa_hal
    PRIVATE
        ${TT_METAL_FMT_TARGET}
        hw
        umd::tt-umd
        TT::STL
        tt-logger::tt-logger
)
