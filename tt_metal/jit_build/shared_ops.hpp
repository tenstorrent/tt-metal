// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Builds a kernel out of ops that are compiled once and shared with other kernels.
//
// A generated kernel is a long list of op calls. Many other kernels run the same ops with the same compile-time args,
// and each of them compiles those ops again. With shared ops, every distinct op variant (an op type and its
// compile-time args, for one processor and one set of compiler flags) is compiled once, to LTO bytecode in a store next
// to the kernels. The kernel's own source is compiled against small stand-in structs that call the variants, and the
// LTO link inlines them.
//
// A kernel opts in with internal::SHARED_OPS_DEFINE. The format of the op list is described there.
namespace tt::jit_build::shared_ops {

// The line of a kernel's source that lists its ops as JSON.
inline constexpr std::string_view OP_LIST_MARKER = "// tt-metal shared ops: ";

// Next to an object file: the store objects that the kernel links with it, one path per line.
inline constexpr std::string_view OBJECTS_SUFFIX = ".shared_ops";

struct PrecompiledHeader {
    std::string path;           // empty: compile without one
    std::string umbrella;       // the header it was built from
    std::string header_hashes;  // dependency hash lines of the headers it contains
};

// One kernel's compile for one processor.
struct Kernel {
    std::string name;
    std::string source;  // the generated kernel source, which holds its op list
    // The body of the generated blaze_ct_args struct of each op, by struct name.
    std::map<std::string, std::string> arg_structs;

    // The compile recipe of the processor's kernel.
    std::string gpp;
    std::string opt_level;
    std::string cflags;
    std::string includes;
    std::vector<std::string> defines;
    std::string entry_source;  // the firmware file with _start(), which includes the kernel in a normal build
    bool is_compute = false;
    std::function<PrecompiledHeader(const std::string& cflags)> precompiled_header;

    std::string generated_dir;  // the kernel's generated files
    std::string out_dir;        // the working directory of the compile, a subdirectory of generated_dir
    std::string object;         // the object file to write
    std::string log;            // where the compiler's messages go
    std::string store_dir;      // the store of this processor
};

// Compiles the variants of `kernel` that no kernel has needed before and then the kernel's own object. Writes the
// object, its ".dephash" and its OBJECTS_SUFFIX file. Safe to call from many threads and processes that share a store:
// each variant is compiled by one of them. Returns why the kernel cannot be built this way, in which case the caller
// compiles it as usual.
std::optional<std::string> compile(const Kernel& kernel);

// The linker arguments of the kernel object `object`: the store objects and flags to add, or empty if its ops are not
// shared.
std::string link_arguments(const std::string& object, bool is_compute);

// Whether every store object that `object` was compiled against still exists.
bool objects_exist(const std::string& object);

// Forgets what this process knows about the stores, so that the next compile reads them again and checks whether a
// header has changed.
void clear();

}  // namespace tt::jit_build::shared_ops
