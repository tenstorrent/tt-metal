// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

// How a MetalContext reaches its chips. Decided in MetalContext::initialize() and constant from there until that
// context is torn down; MetalContext::chip_access() is the one place that holds it.
//   Live  the context resets, loads and launches its chips, as always.
//   None  the context builds its host state for the board that is there and reads or writes no chip.
//
// CONTRACT OF ChipAccess::None
//
// Who gets it. Only a context it was asked for, and only if the open does not need the chip.
//   - Asked for: MetalContext::request_chip_access() on a context, or request_default_chip_access() for the default
//     context. The second is kept while the default context does not exist and taken by it when it is created, by
//     its implicit creation and from a MetalEnv alike. No other context takes it.
//   - Not granted, and opened Live whatever was asked: on a mock or emulated cluster, with the watcher, the profiler,
//     the streaming profiler or dprint, and when the open launches fabric routers (see Fabric below).
//   - A request that is not granted is never quiet: the reason is logged as a warning the first time, and the context
//     counts those opens by reason (MetalContext::chip_access_fallbacks()), which the precompile plugin prints after
//     its dry pass.
// Up-front precompile asks for it around its dry pass, so that every test's devices can be opened to find the kernels
// to build.
//
// From when it holds. From the initialize() that decides None, until the teardown of that context. Two things reach
// the chips outside that span, whatever the access is, because they are not a context's work:
//   - the construction of the tt::Cluster (driver open, topology discovery, the ethernet firmware version, the TDP
//     limit override), which happens when the MetalEnv is created;
//   - the physical discovery a control plane runs when it is built, on every change of the fabric config
//     (Cluster::get_driver_unchecked()).
//
// What a None context and its devices are.
//   - They report initialized. The cluster description, HAL, allocators, core mapping, dispatch core layout,
//     sub-device state, host-side command queues and the build environment (build key, firmware and kernel hashes)
//     are the live board's: the tt::Cluster was created with chip access and is the same object a Live context uses.
//   - Nothing on a chip is reset, cleared, loaded or launched, at open or at close.
//   - No work is sent. Enqueue, buffer write and read, event, finish, trace and command-list calls return as in a dry
//     run (experimental/dry_run.hpp), on every thread and outside dry runs too; a read leaves its destination
//     unfilled, and a program that would have been launched has its kernel builds queued instead.
//   - The cluster's chip I/O is switched off. Its methods that read or write a chip, and Cluster::get_driver(), throw
//     before they reach the driver and count the attempt (Cluster::blocked_chip_io()); tt_cluster.hpp lists what is
//     checked and what is not. Cluster::launches_firmware() is false. That predicate is therefore not constant for a
//     cluster's life: it changes at an initialize() that decides None and back at the teardown, and nothing may keep
//     its value across either.
//   - The system memory manager creates no I/O windows: they are made through the driver.
//   - Device::get_clock_rate_mhz() is 0: the clock is not read. DeviceManager::is_dispatch_firmware_active() is false:
//     no dispatcher runs.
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
//          SystemMemoryManager: the I/O windows of the command queues.
//          Device: SMC dispatch telemetry.
//          MeshDeviceImpl: the realtime profiler's socket, launch and sync; its two kernels' builds are queued.
//          FDMeshCommandQueue::reset_worker_state: the sub-device worker-state reset commands. The host half of the
//          reset (config buffer managers, expected worker counts, launch-message ring state) is done.
//   close  MeshDeviceImpl::close_impl, FDMeshCommandQueue: last profiler read, worker-completion clear.
//          DispatchKernelInitializer::teardown: dispatch terminate.
//          RiscFirmwareInitializer::teardown: core assert, L1 ECC report, ethernet routing reset, the simulator's
//          ethernet core teardown.
//
// Getting out of it.
//   - After its devices close, the context is still None and the cluster's chip I/O still off. That ends when Live is
//     requested (the context is torn down in that call, without touching a chip, and the cluster's chip I/O is on
//     again from there), or at the next initialize() that decides Live. The open that follows initializes the chips
//     in full, as the first open of a process does.
//   - Changing the access of a context while devices created from it are open is fatal. So is asking for Live while
//     devices opened without chip access are open: a dry pass must close its devices before it ends.
//   - An open without chip access that throws part-way leaves the context torn down, not half-open: its devices are
//     closed and the next open starts from nothing. A Live open that throws is left as main leaves it.
//
// What it does not promise.
//   - The chips hold whatever the last Live context, or another process, left: firmware, launch messages and memory
//     are stale. Nothing may read device state back, and nothing may wait for a device.
//   - Code that keeps a driver handle or a device handle from before the open (taken through get_driver() while the
//     context was Live, or through get_driver_unchecked()) is not stopped by the cluster's switch.
//   - A workload that is not made from a ProgramSpec is kept in the program cache by the op that made it, although
//     it was never compiled: its kernel builds were queued. The cache goes with the device when it closes.
//
// Fabric, today.
//   - The decision opens Live when the open would launch fabric routers: a manager mode that initializes fabric,
//     with a fabric config or with fabric turned on for dispatch (fast dispatch to a remote chip, or a Galaxy).
//     Such an open would otherwise throw at its first routing table write.
//   - The precompile plugin sets the manager mode of a dry pass's fabric opens to one that does not initialize
//     fabric, so those opens do not meet the condition above and are opened None. The fabric initializer then builds
//     the router programs and queues their kernel builds; no routing table is written and nothing is launched or
//     synced. What is left for the decision is fabric for dispatch on a remote chip, which the plugin does not set.
// Fabric, planned.
//   - A device without chip access that gets fabric, asked for by the test or turned on for dispatch, takes one
//     route in the fabric initializer whatever the manager mode, keyed on Cluster::launches_firmware(): router
//     programs built and their kernel builds queued, nothing written, launched, synced or terminated. With that
//     route fabric is no reason to keep chip access, the decision does not look at it, and the plugin sets no mode.
//
// A dry run on a context that kept chip access (the request was not granted, or was never made).
//   This is the older "dry run on a real device", and none of the promises above hold for it: the chips are reset,
//   loaded and launched at open and stopped at close, and whatever runs outside a dry run (a test's fixtures) reaches
//   them as in a normal run. Inside a dry run (experimental/dry_run.hpp) the command queue sends nothing and a
//   program's kernel builds are queued; uncompiled workloads stay in the program cache as above, and a later call of
//   the same op on the same device outside a dry run is a cache hit on such a workload, which is compiled and
//   launched then; and calls that reach the chip around the command queue (slow dispatch, sockets, the core writer,
//   the tensor prefetcher, global semaphores, direct L1 and DRAM access) are not stopped by Metal: the precompile
//   plugin ends a dry body before them. It is kept because an open that launches fabric routers, and a run with the
//   watcher, a profiler or dprint, cannot be opened in any other way today. To forbid it, decide_chip_access() would
//   be fatal where it now returns Live, and dry_run::begin() fatal while a context with chip access has devices open.
enum class ChipAccess : uint8_t { Live, None };

}  // namespace tt::tt_metal
