// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "llrt/hal.hpp"

namespace tt::tt_metal {
class Device;
class Hal;
class Program;
}  // namespace tt::tt_metal

// Slow dispatch building blocks for running a program on a single device, bypassing the command queue.
// `force_slow_dispatch` allows mixing with an active fast dispatch session (advanced feature, used internally to launch
// dispatch firmware, fabric, and profiler programs).
namespace tt::tt_metal::slow_dispatch {

// Compiles `program` for `device` and lays out its kernel-config blocks, once. Checks no size limit: launch checks the
// blocks against the KERNEL_CONFIG window.
void PrepareProgram(Device& device, Program& program);

// Allocates circular / dataflow buffers and writes kernel binaries and configs to the device.
void ConfigureDeviceWithProgram(Device& device, Program& program, bool force_slow_dispatch);

// Writes the runtime args saved in the program to the device.
void WriteRuntimeArgsToDevice(Device& device, Program& program, bool force_slow_dispatch);

// Compiles and configures `program`, writes its runtime args, and sends the go signal. Does not wait for completion,
// use WaitProgramDone for that.
void LaunchProgramAsync(Device& device, Program& program, bool force_slow_dispatch);

// Dispatches a program that was already compiled and finalized by a LaunchProgramAsync on another device.
void DispatchCompiledProgram(Device* device, Program& program);

// The two halves of DispatchCompiledProgram, for a caller that must run something between the writes that prepare
// every device and the go signals. Stage returns false when the program already ran (emulated devices). Send writes the
// launch messages with the go signal of a program that was staged on the device.
bool StageCompiledProgram(Device* device, Program& program);
void SendCompiledProgramGo(Device* device, Program& program);

// Waits until all cores used by the program, i.e. the cores LaunchProgramAsync sends the go signal to, are idle.
void WaitProgramDone(Device& device, const Program& program);

// Writes a kernel group's launch message, and its go message when send_go is set, to a core, counting them as
// program config in host transfer stats.
void WriteLaunchMsgToCore(
    Device& device,
    const CoreCoord& virtual_core,
    dev_msgs::launch_msg_t::View launch_msg,
    dev_msgs::go_msg_t::ConstView go_msg,
    bool send_go);

}  // namespace tt::tt_metal::slow_dispatch
