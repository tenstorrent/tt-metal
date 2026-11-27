// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

// How a MetalContext reaches its chips. Decided in MetalContext::initialize() and constant until that context is torn
// down (by the next initialize() that changes it, or at the end); MetalContext::chip_access() is the one place that
// holds it.
//   Live  the context resets, loads and launches its chips, as always.
//   None  the context builds its host state for the board that is there and reads or writes no chip.
//
// CONTRACT OF ChipAccess::None
//
// Who gets it. Only a context it was asked for (MetalContext::request_chip_access, request_default_chip_access), and
// only if the open does not need the chip: with the watcher, the profiler or dprint, when the open launches fabric
// routers (a fabric config, or fabric for dispatch on remote chips, with a manager mode that initializes fabric), and
// on a mock or emulated cluster, initialize() opens Live whatever was asked. Up-front precompile asks for it around
// its dry pass, so that every test's devices can be opened to find the kernels to build.
// The fabric reason is a stopgap. A device without chip access that gets fabric, asked for by the test or turned on
// for dispatch by the device manager, is meant to take one route in the fabric initializer, the one a mock takes: the
// router programs are built and their kernel builds queued, no routing table is written, and nothing is launched,
// synced or terminated. Once the initializer has that route, fabric is no reason to keep chip access, and the
// decision does not depend on fabric for dispatch any more. Until then such an open would throw at its first routing
// table write, so it is opened Live.
// A request that is not granted is never quiet: the reason is logged as a warning the first time, and the context
// counts those opens by reason (MetalContext::chip_access_fallbacks()), which the plugin prints after its dry pass.
//
// What a None context and its devices are.
//   - They report initialized. The cluster description, HAL, allocators, core mapping, dispatch core layout,
//     sub-device state, host-side command queues and the build environment (build key, firmware and kernel hashes)
//     are the live board's: the tt::Cluster was created with chip access and is the same object a Live context uses.
//   - Nothing on a chip is reset, cleared, loaded or launched, at open or at close.
//   - No work is sent. Enqueue, buffer write and read, event, finish, trace and command-list calls return as in a dry
//     run (experimental/dry_run.hpp), on every thread and outside dry runs too; a read leaves its destination
//     unfilled, and a program that would have been launched has its kernel builds queued instead.
//   - Any chip read or write still attempted through tt::Cluster throws before it reaches the driver and is counted
//     (Cluster::blocked_chip_io()). Cluster::launches_firmware() is false.
//
// What is skipped, against a Live open and close.
//   open   RiscFirmwareInitializer::run_async_build_phase: L1 and DRAM clear, clock read, ethernet launch-message
//          clear.
//          RiscFirmwareInitializer::run_launch_phase, all of it: ethernet terminate, NOC clear, ethernet firmware
//          wait, L1 ECC records, reset, firmware load and launch.
//          MetalContext::initialize: internal ethernet routing, watcher init and attach.
//          DispatchTopology::compile_cq_programs: the command-queue programs' kernel builds are queued; nothing is
//          laid out or written.
//          DispatchKernelInitializer::init_device_command_queues: the device-side command queue init.
//          Device, MeshDeviceImpl: SMC dispatch telemetry, the realtime profiler socket.
//          FDMeshCommandQueue::reset_worker_state: the sub-device worker-state reset commands.
//   close  MeshDeviceImpl::close_impl, FDMeshCommandQueue: last profiler read, worker-completion clear.
//          DispatchKernelInitializer::teardown: dispatch terminate.
//          RiscFirmwareInitializer::teardown: core assert, L1 ECC report, ethernet routing reset.
//
// Getting out of it.
//   - The next initialize() that decides Live tears the context down, again without touching a chip, and initializes
//     the chips in full, as the first open of a process does.
//   - Changing the access of a context while devices created from it are open is fatal. So is asking for Live while
//     devices opened without chip access are open: a dry pass must close its devices before it ends.
//
// What it does not promise.
//   - The chips hold whatever the last Live context, or another process, left: firmware, launch messages and memory
//     are stale. Nothing may read device state back, and nothing may wait for a device.
//   - Code that reaches a chip around tt::Cluster, through Cluster::get_driver() (sockets, the core writer, the system
//     memory manager's I/O windows, the streaming profiler), is not blocked by the cluster's switch. Such calls end a
//     dry body before they are made (tests/plugins/precompile.py).
//   - Fabric routers are not launched and no routing table is written. What a fabric mesh opened this way may be used
//     for is the fabric initializer's matter.
//   - A workload that is not made from a ProgramSpec is kept in the program cache by the op that made it, although
//     it was never compiled: its kernel builds were queued. The cache goes with the device when it closes.
//
// A dry run on a context that kept chip access (the request was not granted, or was never made).
//   This is the older "dry run on a real device", and none of the promises above hold for it: the chips are reset,
//   loaded and launched at open and stopped at close, and whatever runs outside a dry run (a test's fixtures) reaches
//   them as in a normal run. Inside a dry run (experimental/dry_run.hpp) the command queue sends nothing and a
//   program's kernel builds are queued; uncompiled workloads stay in the program cache as above; and calls that reach
//   the chip around the command queue (slow dispatch, sockets, the core writer, the tensor prefetcher, global
//   semaphores, direct L1 and DRAM access) are not stopped by Metal: the precompile plugin ends a dry body before
//   them. It is kept because an open that launches fabric routers, and a run with the watcher, the profiler or
//   dprint, cannot be opened in any other way today. To forbid it, decide_chip_access() would be fatal where it now
//   returns Live, and dry_run::begin() fatal while a context with chip access has devices open; fabric tests need an
//   open that launches no routers before that is possible.
enum class ChipAccess : uint8_t { Live, None };

}  // namespace tt::tt_metal
