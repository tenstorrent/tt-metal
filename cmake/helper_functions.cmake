# Wrapper around target_precompile_headers(REUSE_FROM) that silently no-ops when
# CMAKE_DISABLE_PRECOMPILE_HEADERS is set, avoiding spurious CMake warnings about
# REUSE_FROM sources that have DISABLE_PRECOMPILE_HEADERS set on them.
function(tt_reuse_precompile_headers target pch_source)
    if(NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
        target_precompile_headers(${target} REUSE_FROM ${pch_source})
    endif()
endfunction()

function(CREATE_PGM_EXAMPLES_EXE TESTLIST SUBDIR)
    foreach(TEST_SRC ${TESTLIST})
        get_filename_component(TEST_TARGET ${TEST_SRC} NAME_WE)

        add_executable(${TEST_TARGET} ${TEST_SRC})
        target_link_libraries(
            ${TEST_TARGET}
            PUBLIC
                tt_metal
                m
                pthread
        )

        target_include_directories(${TEST_TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

        if(TARGET TT::CommonPCH)
            tt_reuse_precompile_headers(${TEST_TARGET} TT::CommonPCH)
        endif()

        set_target_properties(
            ${TEST_TARGET}
            PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY
                    ${PROJECT_BINARY_DIR}/programming_examples/${SUBDIR}
        )
        list(APPEND PROGRAMMING_EXAMPLES_TEST_TARGETS ${TEST_TARGET})
    endforeach()
    set(PROGRAMMING_EXAMPLES_TEST_TARGETS "${PROGRAMMING_EXAMPLES_TEST_TARGETS}" PARENT_SCOPE)
endfunction()
