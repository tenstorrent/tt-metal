// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

// How a MetalContext reaches its chips. Decided in MetalContext::initialize() and constant until that context is torn
// down; MetalContext::chip_access() is the one place that holds it.
//   Live  the context resets, loads and launches its chips, as always.
//   None  the context builds its host state for the board that is there and reads or writes no chip.
//
// CONTRACT OF ChipAccess::None
//
// Who gets it. A context it was asked for (MetalContext::request_chip_access(), or request_default_chip_access(),
// which the default context takes when it is created, implicitly or from a MetalEnv), if the open does not need the
// chip. MetalContext::reason_to_keep_chip_access() is the whole list of opens that do, and stay Live: a mock or
// emulated cluster, a job of more than one MPI rank, the watcher, a profiler, dprint. Fabric (asked for by the test
// or turned on for dispatch, in any manager mode) and a simulator target are not on it. A request that is not
// granted is logged as a warning once per reason and counted (MetalContext::chip_access_fallbacks()).
//
// From when it holds. From the initialize() that decides None to the teardown of that context. The construction of
// the tt::Cluster (driver open, topology discovery, ethernet firmware version, TDP limit override) happens when the
// MetalEnv is created and reaches the chips whatever the access is. The physical discovery a control plane runs when
// it is built reads the cluster description taken then (Cluster::get_driver_unchecked()), not a chip.
//
// What a None context and its devices are.
//   - Initialized, with the live board's host state: cluster description, HAL, allocators, core mapping, dispatch
//     core layout, sub-device state, host-side command queues, build environment (build key, firmware and kernel
//     hashes). The tt::Cluster is the object a Live context uses.
//   - Nothing on a chip is reset, cleared, loaded or launched, at open or at close.
//   - No work is sent. Enqueue, buffer write and read, event, finish, trace replay and command-list calls return as
//     in a dry run (experimental/dry_run.hpp), on every thread; a read leaves its destination unfilled, and a
//     program that would have been launched has its kernel builds queued. Recording a trace is host bookkeeping and
//     is not stopped: the recording gets no programs, and its replay returns.
//   - The cluster's chip I/O is off: its methods that read or write a chip, and Cluster::get_driver(), throw before
//     they reach the driver and count the attempt (Cluster::blocked_chip_io(); tt_cluster.hpp lists what is
//     checked). Cluster::launches_firmware() is false, so that predicate changes at an initialize() that decides
//     None and back at the teardown: nothing may keep its value across either.
//   - The system memory manager holds null in place of its I/O windows, and its two writers are fatal on one.
//   - Device::get_clock_rate_mhz() is 0, and DeviceManager::is_dispatch_firmware_active() is false.
//
// What is skipped, against a Live open and close.
//   open   RiscFirmwareInitializer: L1 and DRAM clear, clock read, ethernet launch-message clear, and the whole
//          launch phase (ethernet terminate, NOC clear, ethernet firmware wait, L1 ECC records, reset, firmware load
//          and launch).
//          MetalContext::initialize: fabric routing-table setup and the pinning of remote-transfer cores before it,
//          internal ethernet routing, watcher init and attach.
//          DispatchTopology::compile_cq_programs: the command-queue programs' kernel builds are queued instead.
//          DispatchKernelInitializer: the device-side command queue init.
//          FabricFirmwareInitializer: simulator fabric registration, routing tables, router L1 clears, router launch
//          and sync; the router programs' kernel builds are queued if the manager mode compiles them.
//          SystemMemoryManager I/O windows, SMC dispatch telemetry, the realtime profiler, and the sub-device
//          worker-state reset commands (the host half of that reset is done).
//   close  the last profiler read and worker-completion clear, dispatch terminate, router and tensix mux terminate,
//          core assert, L1 ECC report, ethernet routing reset, the simulator's ethernet core teardown, the SMC
//          telemetry invalidate, and the channel-trimming export of set_fabric_config(DISABLED) after a fabric mesh.
//
// Getting out of it.
//   - After its devices close the context is still None and the cluster's chip I/O still off. That ends when Live is
//     requested (the context is torn down in that call, touching no chip) or at the next initialize() that decides
//     Live. The open that follows initializes the chips in full, as the first open of a process does.
//   - Changing the access of a context, or asking for Live, while its devices are open is fatal. An open that
//     throws after it activated all its devices closes them itself, unless other devices of the context were open.
//   - An initialize() without chip access that throws part-way leaves a half-built context. It is marked, and torn
//     down before its next use (by the next initialize(), or when Live is requested), never while the failed open
//     unwinds. A throw later in such an open leaves the context as the same failure leaves a Live one.
//   - request_chip_access() is called from the thread that opens the devices: it is not safe against a device open
//     or close on another thread.
//
// What it does not promise.
//   - The chips hold whatever the last Live context, or another process, left. Nothing may read device state back,
//     and nothing may wait for a device.
//   - A driver or device handle taken before the open is not stopped by the cluster's switch.
//   - A fabric mesh opened this way carries no traffic. Its host state (fabric context, router channel layouts, the
//     router kernels and their hashes) is the live board's, which is what an op needs to build its kernels.
//   - A workload that is not made from a ProgramSpec is kept in the program cache by the op that made it, although
//     it was never compiled. The cache goes with the device when it closes.
//
// A dry run on a context that kept chip access is the older "dry run on a real device", and none of the above holds
// for it. The chips are reset, loaded and launched, and a test's fixtures reach them. Inside the dry run the command
// queue sends nothing, but calls that reach the chip around it (slow dispatch, sockets, the core writer, the tensor
// prefetcher, global semaphores, direct L1 and DRAM access) are not stopped by Metal: the precompile plugin ends a
// dry body before them. An uncompiled workload it left in the program cache is compiled and launched by a later
// call of the same op outside the dry run. It is kept because a run with the watcher, a profiler or dprint cannot be
// opened in another way today.
enum class ChipAccess : uint8_t { Live, None };

}  // namespace tt::tt_metal
