set(CMAKE_SYSTEM_PROCESSOR "riscv64")

# Compiler intentionally not pinned: setting it here would override -DCMAKE_CXX_COMPILER.

# Use for configure time
set(ENABLE_LIBCXX FALSE CACHE INTERNAL "Using clang's libc++")

# Choose the fastest available linker
find_program(MOLD ld.mold)
if(MOLD)
    set(CMAKE_LINKER_TYPE MOLD)
else()
    find_program(LLD ld.lld)
    if(LLD)
        set(CMAKE_LINKER_TYPE LLD)
    endif()
endif()
