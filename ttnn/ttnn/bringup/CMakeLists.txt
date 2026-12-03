# Derived ("forked") TTNN ops of agentic model bring-ups; see INDEX.md. Every subfolder with a CMakeLists.txt is
# either one legacy flat fork (target ttnn_op_bringup_<folder>) or a model namespace (a folder with
# namespace_nanobind.cpp: its CMakeLists.txt adds the model's forks, targets ttnn_op_bringup_<ns>_<op>, and returns
# them in BRINGUP_NAMESPACE_TARGETS). fork_op.py makes both kinds of fork. ttnncpp links TTNN::Ops::Bringup.
file(GLOB children RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt)
list(SORT children)
set(bringup_targets "")
foreach(child ${children})
    get_filename_component(dir ${child} DIRECTORY)
    set(BRINGUP_NAMESPACE_TARGETS "")
    add_subdirectory(${dir})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/namespace_nanobind.cpp)
        list(APPEND bringup_targets ${BRINGUP_NAMESPACE_TARGETS})
    else()
        list(APPEND bringup_targets ttnn_op_bringup_${dir})
    endif()
endforeach()

add_library(ttnn_op_bringup INTERFACE)
add_library(TTNN::Ops::Bringup ALIAS ttnn_op_bringup)
foreach(t ${bringup_targets})
    target_link_libraries(ttnn_op_bringup INTERFACE ${t})
    # OBJECT leaves only pass usage requirements through an INTERFACE library; splice their objects in (see
    # ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/CMakeLists.txt).
    target_sources(ttnn_op_bringup INTERFACE $<TARGET_OBJECTS:${t}>)
endforeach()

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bringup_nanobind.cpp)
endif()
