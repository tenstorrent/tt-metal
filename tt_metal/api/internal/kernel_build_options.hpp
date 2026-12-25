// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace tt::tt_metal::internal {

/**
 * Kernel define that compiles a compute kernel without the SFPI compiler's replay optimization.
 *
 * A compute kernel whose defines contain this key (any value) builds its three TRISC binaries with
 * -mno-tt-tensix-optimize-replay. The optimization assumes the replay buffer is free on entry to every
 * function it compiles; a kernel that records a replay sequence in one function and replays it from another
 * can have that recording overwritten by the compiler's own (tenstorrent/tt-metal#58433).
 *
 * Set it through ComputeConfig::defines or KernelDescriptor::defines. Defines are already part of the kernel's
 * JIT cache key and of LightMetal capture. Kernels without it build exactly as before.
 *
 * @note Internal-only, temporary workaround for tenstorrent/tt-metal#58433, removed once the compiler respects
 *       recordings made outside the function it compiles. Not part of the public API; do not depend on it.
 */
inline constexpr const char* DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE = "TT_METAL_DISABLE_SFPU_REPLAY_OPTIMIZATION";

/**
 * Kernel define that shares the compiled ops of a generated kernel with other kernels.
 *
 * A kernel whose defines contain this key (any value) is built from ops that are compiled once per distinct set of
 * compile-time args and kept, as LTO bytecode, for every kernel with the same compiler flags
 * (jit_build/shared_ops.hpp). Its binary behaves as if the kernel had been compiled whole. Only Blackhole Tensix
 * kernels are built this way, and only from a source file that lists its ops. Any other kernel is compiled as usual,
 * and so is every kernel while the watcher, DPRINT, the streaming profiler or NoC event profiling is on.
 *
 * The source lists its ops in one line, "// tt-metal shared ops: " followed by a JSON object:
 *   prologue   Source text that the op headers need, such as #include lines.
 *   ops        For each op:
 *                name          the type that kernel_main() uses for it, in namespace shared_ops
 *                args          the name of its struct in namespace blaze_ct_args
 *                type          its C++ type, with $ARGS for that struct
 *                header        the header that defines the type
 *                declarations  (optional) more source text for it, with $KEY for a suffix that makes names unique
 *                methods       the void() methods that kernel_main() calls, with "call" for operator()
 *                predicates    (optional) the bool() methods that kernel_main() calls
 *                active_arg    (optional) a compile-time arg that is 0 where the op does nothing
 *   functions  The void() functions that kernel_main() calls: name, and optionally compute_only and
 *              reads_format_tables (in a constant expression).
 *   args       The [struct, field] args that kernel_main() reads, as shared_ops::args::<struct>::<field>().
 * The source is compiled with TT_METAL_SHARED_OPS_MAIN defined and must then include nothing. A header that the build
 * generates declares the listed names and DeviceZoneScopedN.
 *
 * The replay optimization is off for these kernels, as with DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE.
 *
 * @note Internal-only and experimental. Not part of the public API; do not depend on it.
 */
inline constexpr const char* SHARED_OPS_DEFINE = "TT_METAL_SHARED_OPS";

}  // namespace tt::tt_metal::internal
