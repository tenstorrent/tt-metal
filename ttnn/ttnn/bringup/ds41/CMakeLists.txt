# deepseek_v41_flash_d_p's forks (ttnn.bringup.ds41.*; ttnn/ttnn/bringup/INDEX.md). Written by fork_op.py. Every subfolder with a
# CMakeLists.txt is one fork (target ttnn_op_bringup_ds41_<folder>); ../CMakeLists.txt links them into
# TTNN::Ops::Bringup.
file(GLOB children RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt)
list(SORT children)
set(targets "")
foreach(child ${children})
    get_filename_component(dir ${child} DIRECTORY)
    add_subdirectory(${dir})
    list(APPEND targets ttnn_op_bringup_ds41_${dir})
endforeach()
set(BRINGUP_NAMESPACE_TARGETS ${targets} PARENT_SCOPE)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/namespace_nanobind.cpp)
endif()
