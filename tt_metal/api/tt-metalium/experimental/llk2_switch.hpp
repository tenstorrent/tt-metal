// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// LLK 2.0 switch, detection hook and trace hook (LLK 2.0 regen, docs/contracts.md "Names on the tt-metal side").
//
// - TT_LLK2=1 turns on LLK 2.0 compute kernels for every op that has a 2.0 kernel.
// - TT_LLK2_KEEP_1_0=<id>[,<id>...] keeps the listed kernels (ids from kernels.json) on 1.0. An entry that ends in
//   '*' matches every id with that prefix. For bisecting only.
// - TT_LLK2_TRACE_DIR=<dir> logs every compute kernel the JIT prepares, and every op launch, as JSON lines under <dir>.
//   Off (unset) by default; when off nothing is logged and nothing changes.
//
// A program factory never reads these variables itself: the op reads them once at launch with Switch::at_launch()
// and stores the Switch in its operation_attributes, so the choice is part of the program-cache key and can be
// toggled within one process. The factory then asks the stored Switch: switch.use_llk2(kernel_id(...)).

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tt::tt_metal::distributed {
class MeshDevice;
class MeshWorkload;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal {
struct ComputeConfig;
struct KernelDescriptor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental::llk2 {

// LLK 2.0 compute kernels live here (relative to the tt-metal root). A compute kernel whose source is not under this
// directory is a 1.0 kernel: with TT_LLK2=1 the detection hook reports it as LLK2_SWITCH_MISS.
inline constexpr std::string_view kKernelDir = "tt_metal/tt-llk/llk2/kernels/";

// The switch as an op saw it at launch. Store it in the op's operation_attributes (it hashes and prints by reflection).
struct Switch {
    bool on = false;       // TT_LLK2=1 at launch
    std::string keep_1_0;  // TT_LLK2_KEEP_1_0 at launch (only kept when `on`, so the off state is one cache entry)

    // Reads TT_LLK2 and TT_LLK2_KEEP_1_0 now. With TT_LLK2=1 prints LLK2_SWITCH_ACTIVE once per process.
    static Switch at_launch();

    // True when the kernel with this kernels.json id should run its 2.0 version: the switch is on and the id is not
    // kept on 1.0.
    bool use_llk2(std::string_view kernel_id) const;
    // True when the id is listed in keep_1_0 (exact, or by a prefix entry ending in '*').
    bool kept_on_1_0(std::string_view kernel_id) const;
};

// The kernels.json id of a 1.0 compute kernel variant: <op>_<kernel stem>_<8 hex digits>.
// - op_type_name: the ttnn device operation type name (ttsl::get_type_name<Op>()); namespaces are dropped, the name is
//   converted to snake case and a trailing "_device_operation" is removed (UnaryDeviceOperation -> unary).
// - source: the kernel path as given to CreateKernel (relative to the tt-metal root).
// - config: the 1.0 ComputeConfig. The digits hash defines, compile args, named compile args, math fidelity,
//   fp32_dest_acc_en, dst_full_sync_en, math_approx_mode, unpack_to_dest_mode and bfp8_pack_precise.
// The detection and trace hooks compute the same id for every kernel they see, so a factory that calls this with the
// config it would give the 1.0 kernel gets exactly the id that kernels.json lists.
std::string kernel_id(std::string_view op_type_name, std::string_view source, const ComputeConfig& config);

// The same id for a compute KernelDescriptor (ProgramDescriptor factories): the ComputeConfig it lowers to.
// For an inline-source descriptor the source part is the hash of the code, as the hooks name it.
std::string kernel_id(std::string_view op_type_name, const KernelDescriptor& compute_kernel);

// The op name part of the id (see kernel_id).
std::string op_id_part(std::string_view op_type_name);

// True when a kernel source path (relative to the tt-metal root, or absolute) is a 2.0 kernel.
bool is_llk2_kernel_source(std::string_view source);

// ---- Hooks for the ttnn launch path (device_operation.hpp). Cheap no-ops unless TT_LLK2=1 or TT_LLK2_TRACE_DIR. ----

// True when TT_LLK2=1 or TT_LLK2_TRACE_DIR is set (read on every call).
bool hooks_on();
// True when TT_LLK2_TRACE_DIR is set.
bool trace_on();

// Tells the compile hook which ttnn op the programs with this runtime id belong to (the op name is not on a Program).
void set_launch_context(std::uint64_t runtime_id, std::string_view op_type_name);

// Trace hook: counts one launch of a workload, with the compute kernels of its programs and the per-device tensor
// descriptions ("<d0>x<d1>x...:<dtype>:<layout>[:<memory layout>]") of its inputs and outputs. Aggregated in memory
// and written to <TT_LLK2_TRACE_DIR>/launches-<pid>.jsonl periodically and at exit.
void record_launch(
    std::uint64_t runtime_id,
    std::string_view op_type_name,
    distributed::MeshDevice& mesh_device,
    distributed::MeshWorkload& workload,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs);

}  // namespace tt::tt_metal::experimental::llk2
