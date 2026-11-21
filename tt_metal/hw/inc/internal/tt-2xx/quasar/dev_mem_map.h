// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// This file contains the memory map for the tensix device
//
// It is included on the device, on the host and in linker scripts to
// serve as a single source of truth for memory layout for both hw design and
// sw convention.  The requirement of including this in linker scripts
// requires that everything within be handled by the C pre-processor, hence
// the use of #define
//
// Before adding a define here, read the following:
// 1) Any "truly global" address must be specified explicitly here.  Truly
// global addresses are addresses that are referenced on both the host and
// device or between processors
// 2) Memory section sizes must be specified here, these are used in the
// linker scripts
// 3) static/global variables generally should NOT be listed here.  If
// they are global to a processor, declare them in the that processor's source
// code, they will get placed in local memory
// 4) L1 data sections are no longer supported as addressing them with XIP
// binaries requires runtime address patching.  Instead of using named
// variables in the L1 data section use a mailbox (or address in the mailbox
// range and initialize explicitly)
//

/////////////
// RISC-V Address map definition (hardware)
#define MEM_L1_BASE 0x0
// Note: RISC-V LR/SC and AMO atomics don't work with uncached L1 (they hang).
// Both require the cache coherence system. Only plain loads/stores with fences work uncached.
// Worker and DRAM uncached window. On idle ethernet this is the sibling CCE, not this core.
#define MEM_WORKER_UNCACHED_BASE (4 * 1024 * 1024)

#define MEM_ETH_BASE 0x0
// Top 64K is reserved for syseng but host reads/writes from that region
#define MEM_ETH_SIZE (512 * 1024)

#define MEM_DRAM_SIZE (4177920 * 1024U)
#define MEM_LOCAL_BASE 0x0802000

// Memory for (dram/l1)_bank_to_noc_xy arrays, size needs to be at least 2 * NUM_NOCS * (NUM_DRAM_BANKS + NUM_L1_BANKS)
#define MEM_BANK_TO_NOC_XY_SIZE 1024
// Memory for bank_to_dram_offset and bank_to_l1_offset arrays, size needs to be at least 4 * (NUM_DRAM_BANKS +
// NUM_L1_BANKS)
#define MEM_BANK_OFFSET_SIZE 1024

/////////////
// Firmware/kernel code holes
#define MEM_DM_FIRMWARE_SIZE (1024 * 12)
#define MEM_TRISC_FIRMWARE_SIZE (1024 * 5)
#define MEM_DM_KERNEL_SIZE (1024 * 48)
#define MEM_DM_GLOBAL_SIZE (1024 * 4)  // the DM .data section also holds .rodata (the ATT map tables)
#define MEM_TRISC_GLOBAL_SIZE (1024 * 2)
// Per-DM stride of the local region: crt0 puts tp at base + n * size and sp at base + (n+1) * size,
// so these also place every stack. The DM D$ indexes on addr[10:6] (2-way, 32 sets of 64 B), so keep
// both a multiple of 2 KB or DMs land on different sets.
#define MEM_DM_LOCAL_SIZE (1024 * 8)
#define MEM_DISPATCH_DM_LOCAL_SIZE (1024 * 10)
#define MEM_TRISC_LOCAL_SIZE (1024 * 4)
#define MEM_TRISC_KERNEL_SIZE (1024 * 24)
#define MEM_TRISC_LOCAL_OFFSET (0x2000)

#define NUM_DM_CORES 8
#define NUM_TRISC_CORES 4

#define MEM_TRISC0_KERNEL_SIZE (24 * 1024)
#define MEM_TRISC1_KERNEL_SIZE (24 * 1024)
#define MEM_TRISC2_KERNEL_SIZE (24 * 1024)
#define MEM_TRISC3_KERNEL_SIZE (24 * 1024)

#define MEM_LLK_DEBUG_SIZE 1024

#define MEM_BOOT_CODE_BASE 0
#define MEM_NOC_ATOMIC_RET_VAL_ADDR 4
#define MEM_L1_BARRIER 12

// Used by ARC FW and LLKs to store power throttling state
#define MEM_L1_ARC_FW_SCRATCH 16
#define MEM_L1_ARC_FW_SCRATCH_SIZE 16

// On Blackhole issuing inline writes and atomics requires all 4 memory ports to accept the transaction at the same
// time. If one port on the recipient has no back-pressure then the transaction will hang because there is no mechanism
// to allow one memory port to move ahead of another. To workaround this hang, we emulate inline writes on Blackhole by
// writing the value to be written to local L1 first and then issue a noc async write.
// Each noc has 16B to store value written out by inline writes.
// Base address for each noc to store the value to be written will be `MEM_{E,B,NC}RISC_L1_INLINE_BASE + (noc_index *
// 16)`
#define MEM_L1_INLINE_SIZE_PER_NOC 16
#define MEM_L1_INLINE_BASE 32  // MEM_L1_ARC_FW_SCRATCH + MEM_L1_ARC_FW_SCRATCH_SIZE

// Hardcode below due to compiler bug that cannot statically resolve the expression see GH issue #19265
#define MEM_MAILBOX_BASE 16
#define UNCACHED_MEM_MAILBOX_BASE (0x400010)  // workaround for https://github.com/tenstorrent/tt-metal/issues/19265
// Magic sizes must be big enough to hold mailboxes_t.  static_asserts will fire if either is too small.
// The dispatch engine mailbox is DM-only (8 processors).
#define MEM_MAILBOX_SIZE 59904
#define MEM_DISPATCH_MAILBOX_SIZE 23616
#define MEM_MAILBOX_END (MEM_MAILBOX_BASE + MEM_MAILBOX_SIZE)
#define MEM_DISPATCH_MAILBOX_END (MEM_MAILBOX_BASE + MEM_DISPATCH_MAILBOX_SIZE)

#define MEM_LLK_DEBUG_BASE ((MEM_MAILBOX_END + 31) & ~31)

#define MEM_DM0_LOCAL_BASE (MEM_DM_FIRMWARE_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM1_LOCAL_BASE (MEM_DM0_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM2_LOCAL_BASE (MEM_DM1_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM3_LOCAL_BASE (MEM_DM2_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM4_LOCAL_BASE (MEM_DM3_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM5_LOCAL_BASE (MEM_DM4_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM6_LOCAL_BASE (MEM_DM5_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DM7_LOCAL_BASE (MEM_DM6_LOCAL_BASE + MEM_DM_FIRMWARE_SIZE)

#define MEM_INTERRUPT_TABLE_BASE ((MEM_LLK_DEBUG_BASE + MEM_LLK_DEBUG_SIZE + 255) & ~255)
#define MEM_INTERRUPT_TABLE_SIZE (64 * 4)

#define MEM_DM_FIRMWARE_BASE (MEM_INTERRUPT_TABLE_BASE + MEM_INTERRUPT_TABLE_SIZE)
#define MEM_TRISC0_FIRMWARE_BASE (MEM_DM_FIRMWARE_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_TRISC1_FIRMWARE_BASE (MEM_TRISC0_FIRMWARE_BASE + MEM_TRISC_FIRMWARE_SIZE)
#define MEM_TRISC2_FIRMWARE_BASE (MEM_TRISC1_FIRMWARE_BASE + MEM_TRISC_FIRMWARE_SIZE)
#define MEM_TRISC3_FIRMWARE_BASE (MEM_TRISC2_FIRMWARE_BASE + MEM_TRISC_FIRMWARE_SIZE)
#define MEM_DM_GLOBAL_BASE (MEM_TRISC3_FIRMWARE_BASE + MEM_TRISC_FIRMWARE_SIZE)
#define MEM_TRISC0_GLOBAL_BASE (MEM_DM_GLOBAL_BASE + MEM_DM_GLOBAL_SIZE * NUM_DM_CORES + MEM_DM_GLOBAL_SIZE)
#define MEM_TRISC1_GLOBAL_BASE (MEM_TRISC0_GLOBAL_BASE + MEM_TRISC_GLOBAL_SIZE * 2)
#define MEM_TRISC2_GLOBAL_BASE (MEM_TRISC1_GLOBAL_BASE + MEM_TRISC_GLOBAL_SIZE * 2)
#define MEM_TRISC3_GLOBAL_BASE (MEM_TRISC2_GLOBAL_BASE + MEM_TRISC_GLOBAL_SIZE * 2)
#define MEM_DM_LOCAL_BASE (MEM_TRISC3_GLOBAL_BASE + MEM_TRISC_GLOBAL_SIZE * 2)
// kernels are loaded as part of kernel_config at MEM_MAP_END or after
// linker needs an address that doesn't overlap any of the FW and data sections
// so just give an address outside of physical memory
#define MEM_KERNEL_BASE (4 * 1024 * 1024)

#define MEM_TRISC_LOCAL_BASE (MEM_LOCAL_BASE)

#define MEM_NOC_COUNTER_SIZE 4
#define MEM_NOC_COUNTER_L1_SIZE (5 * 2 * 2 * MEM_NOC_COUNTER_SIZE)
#define MEM_NOC_COUNTER_BASE (MEM_DM_LOCAL_BASE + MEM_DM_LOCAL_SIZE * NUM_DM_CORES)

// Fabric transaction counters (similar to NoC counters)
// 3 barrier types × 8 DMs × 4 bytes = 96 bytes; +16 bytes padding = 112 bytes total (16-byte aligned, Quasar has 8 DMs)
#define MEM_FABRIC_COUNTER_SIZE 4
#define MEM_FABRIC_COUNTER_L1_SIZE (3 * 8 * MEM_FABRIC_COUNTER_SIZE + 16)
#define MEM_FABRIC_COUNTER_BASE (MEM_NOC_COUNTER_BASE + MEM_NOC_COUNTER_L1_SIZE)

// Fabric connection sync region for synchronization across RISCs (BRISC/NCRISC)
// Contains: lock (4) + initialized (4) + connection object (128) + padding (8) = 144 bytes (16-byte aligned)
#define MEM_FABRIC_CONNECTION_LOCK_SIZE 144
#define MEM_FABRIC_CONNECTION_LOCK_BASE (MEM_FABRIC_COUNTER_BASE + MEM_FABRIC_COUNTER_L1_SIZE)

// Tensix routing table for fabric networking
#define MEM_TENSIX_ROUTING_TABLE_BASE (MEM_FABRIC_CONNECTION_LOCK_BASE + MEM_FABRIC_CONNECTION_LOCK_SIZE)
#define MEM_ROUTING_TABLE_SIZE 2704  // struct layout: base(516) + union(1160) + exit(1024) + coords(2) + shape(2)
#define MEM_OFFSET_OF_ROUTING_PATHS 516
// Tail of routing_l1_info_t after exit_node_table: my_mesh_coord_y/x (2 B) + mesh_y/x_size (2 B).
// Must match the struct tail in hostdevcommon/fabric_common.h.
#define MEM_ROUTING_TABLE_PADDING 4

#define ROUTING_PATH_SIZE_1D 1024          // 64 chips × 16 bytes
#define COMPRESSED_ROUTING_PATH_SIZE_1D 0  // sizeof(intra_mesh_routing_path_t<1, true>)
#define ROUTE_TABLE_SIZE_2D 1160           // sizeof(route_table_2d_t)
// Union: 1D and 2D routing tables share the same offset
#define MEM_TENSIX_ROUTING_PATH_BASE (MEM_TENSIX_ROUTING_TABLE_BASE + MEM_OFFSET_OF_ROUTING_PATHS)
#define MEM_TENSIX_ROUTING_PATH_BASE_1D MEM_TENSIX_ROUTING_PATH_BASE  // 516
#define MEM_TENSIX_ROUTING_PATH_BASE_2D MEM_TENSIX_ROUTING_PATH_BASE  // 516
#define MEM_TENSIX_ROUTING_PATH_SIZE ROUTE_TABLE_SIZE_2D

#define MEM_TENSIX_EXIT_NODE_TABLE_BASE (MEM_TENSIX_ROUTING_PATH_BASE + MEM_TENSIX_ROUTING_PATH_SIZE)
#define MEM_EXIT_NODE_TABLE_SIZE 1024  // sizeof(exit_node_table_t)

// Tensix fabric connection metadata for workers
#define MEM_TENSIX_FABRIC_CONNECTIONS_BASE \
    (MEM_TENSIX_EXIT_NODE_TABLE_BASE + MEM_EXIT_NODE_TABLE_SIZE + MEM_ROUTING_TABLE_PADDING)
#define MEM_TENSIX_FABRIC_CONNECTIONS_SIZE 656        // sizeof(tensix_fabric_connections_l1_info_t)
#define MEM_TENSIX_FABRIC_OFFSET_OF_ALIGNED_INFO 400  // offsetof(tensix_fabric_connections_l1_info_t, read_write)

// Packet header pool sizing constants
#define PACKET_HEADER_MAX_SIZE 144  // sizeof(UDMHybridMeshPacketHeader)
#define NUM_PACKET_HEADERS \
    (6 * 2 * MaxDMProcessorsPerCoreType)  // (EAST, WEST, NORTH, SOUTH, UP, DOWN) * convention * (DM0, DM1)

// Packet header pool for fabric networking
// Size: 144 * 6 * 2 * 2 = 3456
#define MEM_PACKET_HEADER_POOL_BASE (MEM_TENSIX_FABRIC_CONNECTIONS_BASE + MEM_TENSIX_FABRIC_CONNECTIONS_SIZE)
#define MEM_PACKET_HEADER_POOL_SIZE (PACKET_HEADER_MAX_SIZE * NUM_PACKET_HEADERS)
#if (MEM_PACKET_HEADER_POOL_BASE % 16 != 0) || (MEM_PACKET_HEADER_POOL_SIZE % 16 != 0)
#error "Packet header pool base and size must be 16-byte aligned"
#endif

// Per-hart NoC-atomic return slots: R_SRC_ADDR is per-hart, so each hart gets a private word. The first half
// holds EXTERNAL down()'s CAS readback, read after the atomic barrier. The second half holds the watcher assert
// claim's, which can run while a down() CAS is still outstanding.
#define MEM_NOC_CAS_RET_BASE (((MEM_PACKET_HEADER_POOL_BASE + MEM_PACKET_HEADER_POOL_SIZE) + 63) & ~63)
#define MEM_NOC_CAS_RET_SIZE (2 * NUM_DM_CORES * 4)

// Per-semaphore EXTERNAL down() lock words, one per 16B row so the NoC-CAS always addresses
// the first 4-byte word: the NIU returns a corrupted value for an atomic at byte offset 0x8 of a
// 16B line (AIHWE-6582). Grow with NUM_SEMAPHORES.
#define MEM_NOC_SEM_LOCK_BASE (MEM_NOC_CAS_RET_BASE + MEM_NOC_CAS_RET_SIZE)
#define MEM_NOC_SEM_LOCK_SIZE 256  // NUM_SEMAPHORES * 16 (one 16B row per lock)

// Dedicated cached-only pool for DM_LOCAL_CACHED semaphores: whole 64B cache lines that
// nothing on the NoC/uncached path ever writes, so a cached AMO's line write-back can never
// clobber NoC-written data. 8B rows indexed by semaphore id: [0] = counter, [1] = the seed
// protocol word for the firmware's cached-pool entry/exit.
#define MEM_DM_CACHED_SEM_BASE (MEM_NOC_SEM_LOCK_BASE + MEM_NOC_SEM_LOCK_SIZE)
#define MEM_DM_CACHED_SEM_ROW 8
#define MEM_DM_CACHED_SEM_SIZE 128  // keep >= NUM_SEMAPHORES * MEM_DM_CACHED_SEM_ROW
#define MEM_DM_CACHED_SEM_LOCK_BASE (MEM_DM_CACHED_SEM_BASE + MEM_DM_CACHED_SEM_SIZE)
#define MEM_DM_CACHED_SEM_LOCK_ROW 64
#define MEM_DM_CACHED_SEM_LOCK_SIZE \
    ((MEM_DM_CACHED_SEM_SIZE / MEM_DM_CACHED_SEM_ROW) * MEM_DM_CACHED_SEM_LOCK_ROW)
// Guard size edits: all semaphore regions must stay whole, 64B-aligned cache lines.
#if (MEM_NOC_CAS_RET_SIZE % 64 != 0) || (MEM_NOC_SEM_LOCK_SIZE % 64 != 0) || (MEM_DM_CACHED_SEM_BASE % 64 != 0) || \
    (MEM_DM_CACHED_SEM_SIZE % 64 != 0) || (MEM_DM_CACHED_SEM_LOCK_BASE % 64 != 0) || \
    (MEM_DM_CACHED_SEM_LOCK_SIZE % 64 != 0)
#error "Semaphore regions must be whole, aligned 64B cache lines"
#endif

// Read-only reserved memory boundary for watcher checks
#define MEM_MAP_READ_ONLY_END (MEM_TENSIX_FABRIC_CONNECTIONS_BASE + MEM_TENSIX_FABRIC_OFFSET_OF_ALIGNED_INFO)
// Read-write reserved memory boundary for watcher checks
#define MEM_MAP_END (MEM_DM_CACHED_SEM_LOCK_BASE + MEM_DM_CACHED_SEM_LOCK_SIZE)

// Kernel config region size after MEM_MAP_END (see create_tensix_mem_map()).
#define MEM_KERNEL_CONFIG_SIZE (100 * 1024)

// Every address after MEM_MAP_END is a "scratch" address
// These can be used by FW during init, but aren't usable once FW reaches "ready"

/////////////
// Initialization relocation L1 memory
// Host downloads to these addresses, fw copies to destination
// Note: using xmov to copy ncrisc to addresses above 1M hangs the chip
// TODO review need
#define MEM_DM0_INIT_LOCAL_L1_BASE_SCRATCH MEM_MAP_END
#define MEM_TRISC0_INIT_LOCAL_L1_BASE_SCRATCH (MEM_DM0_INIT_LOCAL_L1_BASE_SCRATCH + MEM_DM_LOCAL_SIZE)
#define MEM_TRISC1_INIT_LOCAL_L1_BASE_SCRATCH (MEM_TRISC0_INIT_LOCAL_L1_BASE_SCRATCH + MEM_TRISC_LOCAL_SIZE)
#define MEM_TRISC2_INIT_LOCAL_L1_BASE_SCRATCH (MEM_TRISC1_INIT_LOCAL_L1_BASE_SCRATCH + MEM_TRISC_LOCAL_SIZE)
#define MEM_TRISC3_INIT_LOCAL_L1_BASE_SCRATCH (MEM_TRISC2_INIT_LOCAL_L1_BASE_SCRATCH + MEM_TRISC_LOCAL_SIZE)

#define MEM_BANK_TO_NOC_SCRATCH (MEM_TRISC3_INIT_LOCAL_L1_BASE_SCRATCH + MEM_TRISC_LOCAL_SIZE)
#define MEM_BANK_TO_NOC_SIZE (MEM_BANK_TO_NOC_XY_SIZE + MEM_BANK_OFFSET_SIZE)

// Scratch area for logical to virtual coordinate mapping.
// This size must match the firmware noc_size_x & noc_size Y. Size is largest chip (X + Y) * sizeof uint8_t.
// Chip sizes must round up to nearest multiple of 4 to deal with uint32_t alignment for L1 to local copies.
#define MEM_LOGICAL_TO_VIRTUAL_SCRATCH (MEM_BANK_TO_NOC_SCRATCH + MEM_BANK_TO_NOC_SIZE)
#define MEM_LOGICAL_TO_VIRTUAL_SIZE ((20 + 12) * sizeof(uint8_t))

// Dispatch-engine tile: DM-only reserved prefix. Dispatch engines have no TRISCs, so this chain omits the Tensix LLK
// debug, TRISC firmware/global, and TRISC init-local regions. The MEM_LLK_DEBUG_* and MEM_TRISC_* names describe the
// Tensix layout only and carry no meaning on a dispatch engine.
//
// Both layouts are always defined, and neither one overrides the other: the host builds the Tensix and the dispatch
// HAL map in a single process, so every name here has exactly one value. Code that runs on, or describes, a dispatch
// engine names the MEM_DISPATCH_* address it wants. Shared device code that has to work on both core types chooses
// between the two names at the point of use, keyed on COMPILE_FOR_DISPATCH_ENGINE.
#define MEM_DISPATCH_INTERRUPT_TABLE_BASE ((MEM_DISPATCH_MAILBOX_END + 255) & ~255)
#define MEM_DISPATCH_DM_FIRMWARE_BASE (MEM_DISPATCH_INTERRUPT_TABLE_BASE + MEM_INTERRUPT_TABLE_SIZE)
#define MEM_DISPATCH_DM_GLOBAL_BASE (MEM_DISPATCH_DM_FIRMWARE_BASE + MEM_DM_FIRMWARE_SIZE)
#define MEM_DISPATCH_DM_LOCAL_BASE (MEM_DISPATCH_DM_GLOBAL_BASE + MEM_DM_GLOBAL_SIZE * (NUM_DM_CORES + 1))

#define MEM_DISPATCH_NOC_COUNTER_BASE (MEM_DISPATCH_DM_LOCAL_BASE + MEM_DISPATCH_DM_LOCAL_SIZE * NUM_DM_CORES)
#define MEM_DISPATCH_FABRIC_COUNTER_BASE (MEM_DISPATCH_NOC_COUNTER_BASE + MEM_NOC_COUNTER_L1_SIZE)
#define MEM_DISPATCH_FABRIC_CONNECTION_LOCK_BASE (MEM_DISPATCH_FABRIC_COUNTER_BASE + MEM_FABRIC_COUNTER_L1_SIZE)
#define MEM_DISPATCH_TENSIX_ROUTING_TABLE_BASE \
    (MEM_DISPATCH_FABRIC_CONNECTION_LOCK_BASE + MEM_FABRIC_CONNECTION_LOCK_SIZE)
#define MEM_DISPATCH_TENSIX_ROUTING_PATH_BASE (MEM_DISPATCH_TENSIX_ROUTING_TABLE_BASE + MEM_OFFSET_OF_ROUTING_PATHS)
#define MEM_DISPATCH_TENSIX_EXIT_NODE_TABLE_BASE (MEM_DISPATCH_TENSIX_ROUTING_PATH_BASE + MEM_TENSIX_ROUTING_PATH_SIZE)
#define MEM_DISPATCH_TENSIX_FABRIC_CONNECTIONS_BASE \
    (MEM_DISPATCH_TENSIX_EXIT_NODE_TABLE_BASE + MEM_EXIT_NODE_TABLE_SIZE + MEM_ROUTING_TABLE_PADDING)
#define MEM_DISPATCH_PACKET_HEADER_POOL_BASE \
    (MEM_DISPATCH_TENSIX_FABRIC_CONNECTIONS_BASE + MEM_TENSIX_FABRIC_CONNECTIONS_SIZE)

// Dispatch-engine bases for the three semaphore side-regions above, whose sizes they share.
#define MEM_DISPATCH_SEM_REGIONS_BASE (MEM_DISPATCH_PACKET_HEADER_POOL_BASE + MEM_PACKET_HEADER_POOL_SIZE)
#define MEM_DISPATCH_NOC_CAS_RET_BASE ((MEM_DISPATCH_SEM_REGIONS_BASE + 63) & ~63)
#define MEM_DISPATCH_NOC_SEM_LOCK_BASE (MEM_DISPATCH_NOC_CAS_RET_BASE + MEM_NOC_CAS_RET_SIZE)
#define MEM_DISPATCH_DM_CACHED_SEM_BASE (MEM_DISPATCH_NOC_SEM_LOCK_BASE + MEM_NOC_SEM_LOCK_SIZE)
#define MEM_DISPATCH_DM_CACHED_SEM_LOCK_BASE (MEM_DISPATCH_DM_CACHED_SEM_BASE + MEM_DM_CACHED_SEM_SIZE)
#define MEM_DISPATCH_SEM_REGIONS_END \
    (MEM_DISPATCH_DM_CACHED_SEM_LOCK_BASE + MEM_DM_CACHED_SEM_LOCK_SIZE)
#if (MEM_DISPATCH_DM_CACHED_SEM_BASE % 64 != 0) || (MEM_DISPATCH_DM_CACHED_SEM_LOCK_BASE % 64 != 0)
#error "Dispatch cached semaphore regions must start on a 64B cache line"
#endif

// Watcher ring buffer head, taken with a cached AMO. Nothing else may share its line: writing back the dirty line
// would clobber neighbours written through the uncached alias.
#define MEM_DISPATCH_WATCHER_RING_HEAD MEM_DISPATCH_SEM_REGIONS_END
#define MEM_DISPATCH_WATCHER_RING_HEAD_END (MEM_DISPATCH_WATCHER_RING_HEAD + 64)
#if (MEM_DISPATCH_WATCHER_RING_HEAD % 64 != 0)
#error "Dispatch watcher ring buffer head must start on a 64B cache line"
#endif

// Everything above shifts with MEM_DISPATCH_MAP_END, so round the whole span up to the 2 kB L1 cache set
// period: otherwise the kernel config ring and kernel text land on different sets.
#define MEM_DISPATCH_MAP_END         \
    (MEM_DISPATCH_SEM_REGIONS_BASE + \
     (((MEM_DISPATCH_WATCHER_RING_HEAD_END - MEM_DISPATCH_SEM_REGIONS_BASE) + 2047) & ~2047))

// Pre-resolved form of the two layouts, so shared device code names one symbol instead of its own #if.
#if defined(COMPILE_FOR_DISPATCH_ENGINE)
#define MEM_SEM_CAS_RET_BASE MEM_DISPATCH_NOC_CAS_RET_BASE
#define MEM_SEM_LOCK_BASE MEM_DISPATCH_NOC_SEM_LOCK_BASE
#define MEM_SEM_CACHED_POOL_BASE MEM_DISPATCH_DM_CACHED_SEM_BASE
#define MEM_SEM_CACHED_LOCK_BASE MEM_DISPATCH_DM_CACHED_SEM_LOCK_BASE
#elif defined(COMPILE_FOR_DRISC)
#define MEM_SEM_CAS_RET_BASE MEM_MIMIR_CCE_NOC_CAS_RET_BASE
#define MEM_SEM_LOCK_BASE MEM_MIMIR_CCE_NOC_SEM_LOCK_BASE
#define MEM_SEM_CACHED_POOL_BASE MEM_MIMIR_CCE_SEM_CACHED_POOL_BASE
#define MEM_SEM_CACHED_LOCK_BASE MEM_MIMIR_CCE_SEM_CACHED_LOCK_BASE
#elif defined(COMPILE_FOR_IDLE_ERISC) || defined(COMPILE_FOR_ERISC)
#define MEM_SEM_CAS_RET_BASE MEM_IERISC_NOC_CAS_RET_BASE
#define MEM_SEM_LOCK_BASE MEM_IERISC_NOC_SEM_LOCK_BASE
#define MEM_SEM_CACHED_POOL_BASE MEM_IERISC_SEM_CACHED_POOL_BASE
#define MEM_SEM_CACHED_LOCK_BASE MEM_IERISC_SEM_CACHED_LOCK_BASE
#else
#define MEM_SEM_CAS_RET_BASE MEM_NOC_CAS_RET_BASE
#define MEM_SEM_LOCK_BASE MEM_NOC_SEM_LOCK_BASE
#define MEM_SEM_CACHED_POOL_BASE MEM_DM_CACHED_SEM_BASE
#define MEM_SEM_CACHED_LOCK_BASE MEM_DM_CACHED_SEM_LOCK_BASE
#endif
#define MEM_SEM_CAS_RET_SIZE MEM_NOC_CAS_RET_SIZE
#define MEM_WATCHER_CAS_RET_BASE (MEM_SEM_CAS_RET_BASE + MEM_SEM_CAS_RET_SIZE / 2)
#define MEM_SEM_LOCK_SIZE MEM_NOC_SEM_LOCK_SIZE
#define MEM_SEM_CACHED_POOL_ROW MEM_DM_CACHED_SEM_ROW
#define MEM_SEM_CACHED_POOL_SIZE MEM_DM_CACHED_SEM_SIZE
#define MEM_SEM_CACHED_LOCK_ROW MEM_DM_CACHED_SEM_LOCK_ROW
#define MEM_SEM_CACHED_LOCK_SIZE MEM_DM_CACHED_SEM_LOCK_SIZE

// Span covering all semaphore regions above, for the boot-time zeroing that treats them as one block.
#define MEM_SEM_REGIONS_BASE MEM_SEM_CAS_RET_BASE
#define MEM_SEM_REGIONS_SIZE (MEM_SEM_CACHED_LOCK_BASE + MEM_SEM_CACHED_LOCK_SIZE - MEM_SEM_CAS_RET_BASE)

// Only DM0 needs an init-local staging area on a dispatch engine. RTA/semaphore kernel config overlays its start.
#define MEM_DISPATCH_KERNEL_CONFIG_SIZE (2 * 1024)
#define MEM_DISPATCH_DM0_INIT_LOCAL_L1_BASE_SCRATCH MEM_DISPATCH_MAP_END
#define MEM_DISPATCH_BANK_TO_NOC_SCRATCH (MEM_DISPATCH_DM0_INIT_LOCAL_L1_BASE_SCRATCH + MEM_DISPATCH_DM_LOCAL_SIZE)
#define MEM_DISPATCH_LOGICAL_TO_VIRTUAL_SCRATCH (MEM_DISPATCH_BANK_TO_NOC_SCRATCH + MEM_BANK_TO_NOC_SIZE)

#define MEM_DISPATCH_DM0_KERNEL_BASE \
    (((MEM_DISPATCH_LOGICAL_TO_VIRTUAL_SCRATCH + MEM_LOGICAL_TO_VIRTUAL_SIZE) + 15) & ~15)
#define MEM_DISPATCH_DM1_KERNEL_BASE (MEM_DISPATCH_DM0_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM2_KERNEL_BASE (MEM_DISPATCH_DM1_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM3_KERNEL_BASE (MEM_DISPATCH_DM2_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM4_KERNEL_BASE (MEM_DISPATCH_DM3_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM5_KERNEL_BASE (MEM_DISPATCH_DM4_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM6_KERNEL_BASE (MEM_DISPATCH_DM5_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define MEM_DISPATCH_DM7_KERNEL_BASE (MEM_DISPATCH_DM6_KERNEL_BASE + MEM_DM_KERNEL_SIZE)
#define DISPATCH_MEM_MAP_END (MEM_DISPATCH_DM7_KERNEL_BASE + MEM_DM_KERNEL_SIZE)

/////////////
// Stack info
// Stack and globals share the same piece of memory, one grows at the
// expense of the other.
#define MEM_DM_STACK_MIN_SIZE (1024 / 4)
#define MEM_TRISC_STACK_MIN_SIZE (1024 / 4)
#define MEM_NCRISC_STACK_MIN_SIZE 256
#define MEM_TRISC0_STACK_MIN_SIZE 192
#define MEM_TRISC1_STACK_MIN_SIZE 192
#define MEM_TRISC2_STACK_MIN_SIZE 256
#define MEM_ERISC_STACK_MIN_SIZE 192

#define MEM_SYSENG_RESERVED_SIZE (64 * 1024)
// This Barrier is not the same as the metal L1 barrier (MEM_L1_BARRIER)
#define MEM_ERISC_L1_BARRIER_SIZE 64
#define MEM_ERISC_APP_ROUTING_INFO_SIZE 48
#define MEM_MAX_NUM_CONCURRENT_TRANSACTIONS 8
#define MEM_ERISC_SYNC_INFO_SIZE (160 + 16 * MEM_MAX_NUM_CONCURRENT_TRANSACTIONS)
#define MEM_ERISC_FABRIC_ROUTER_RESERVED_SIZE 3088
// Routing path sizes (union = same memory, consolidated from intermediate aliases)
#define MEM_ERISC_FABRIC_ROUTING_PATH_SIZE_1D ROUTING_PATH_SIZE_1D
#define MEM_ERISC_FABRIC_ROUTING_PATH_SIZE ROUTE_TABLE_SIZE_2D  // Union size
// Eight ethernet harts instantiate the same mailboxes_t as a CCE. The active slot is a CCE whose Ethernet link
// has a peer; this size is that CCE's mailbox size, MEM_IERISC_MAILBOX_SIZE.
#define MEM_ERISC_MAILBOX_SIZE 32768
#define MEM_ERISC_KERNEL_CONFIG_SIZE (25 * 1024)
#define MEM_ERISC_BASE 0

// From the top of L1. Common.
// Start from the top and work downward
#define MEM_SYSENG_RESERVED_BASE (MEM_ETH_SIZE - MEM_SYSENG_RESERVED_SIZE)
#define MEM_ERISC_BARRIER_BASE (MEM_SYSENG_RESERVED_BASE - MEM_ERISC_L1_BARRIER_SIZE)
#define MEM_ERISC_APP_ROUTING_INFO_BASE (MEM_ERISC_BARRIER_BASE - MEM_ERISC_APP_ROUTING_INFO_SIZE)

#define MEM_ERISC_APP_SYNC_INFO_BASE (MEM_ERISC_APP_ROUTING_INFO_BASE - MEM_ERISC_SYNC_INFO_SIZE)
#define MEM_ERISC_FABRIC_ROUTER_RESERVED_BASE (MEM_ERISC_APP_SYNC_INFO_BASE - MEM_ERISC_FABRIC_ROUTER_RESERVED_SIZE)

// This is now the maximum size available for your application
#define MEM_ERISC_MAX_SIZE MEM_ERISC_FABRIC_ROUTER_RESERVED_BASE

// For your static assert, use the base of the lowest reserved section
#define MEM_ERISC_TOP MEM_ERISC_FABRIC_ROUTER_RESERVED_BASE
// Common Misc
#define MEM_RETRAIN_COUNT_ADDR 0x7CC10
#define MEM_RETRAIN_FORCE_ADDR 0x1EFC

#define MEM_SYSENG_ETH_RESULTS_BASE_ADDR 0x7CC00
#define MEM_SYSENG_ETH_MAILBOX_BASE_ADDR 0x7D000

#define MEM_ERISC_LOCAL_SIZE (8 * 1024)
#define MEM_SUBORDINATE_ERISC_LOCAL_SIZE (8 * 1024)
#define MEM_ERISC_FIRMWARE_SIZE (24 * 1024)
#define MEM_SUBORDINATE_ERISC_FIRMWARE_SIZE (24 * 1024)
#define MEM_ERISC_KERNEL_SIZE (24 * 1024)
#define MEM_ERISC_RESERVED1 0
#define MEM_ERISC_RESERVED1_SIZE 1024

/////////////
// Idle ERISC memory map
//
// Eight harts share one firmware image. The local CPU view is 4 MiB at 0, which is the host window
// for that core. The uncached alias is 8 MiB above the cached window. +4 MiB is the sibling core,
// so the mailbox is not placed there. Offsets 0..63 are reset-vector registers, not SRAM.
// Register-width write of offset 0 programs the reset vector. A larger write stays in SRAM.
#define MEM_IERISC_L1_SIZE (4 * 1024 * 1024)
#define MEM_IERISC_UNCACHED_BASE 0x800000
// This core's uncached alias of its own SRAM: 8 MiB above the CCE's own base (CCE0 8 MiB, CCE1 12 MiB), so a
// CCE-relative offset plus this name is the alias address. Every other core uses the worker window.
// Callers use this name; MEM_WORKER_UNCACHED_BASE is the +4 MiB window only.
// Device code otherwise takes MEM_L1_UNCACHED_BASE from overlay_addresses.h (the variant's register headers);
// that header leaves it to this one on idle-eth builds. The worker window is the fallback where it is not included,
// as in host code.
#if defined(COMPILE_FOR_IDLE_ERISC) || defined(COMPILE_FOR_ERISC)
// Every Quasar Ethernet core is a Keraunos CCE.
#define KERAUNOS_CCE
#undef MEM_L1_UNCACHED_BASE
#define MEM_L1_UNCACHED_BASE (ETH_CCE_LOCAL_BASE + MEM_IERISC_UNCACHED_BASE)
#elif !defined(MEM_L1_UNCACHED_BASE)
#define MEM_L1_UNCACHED_BASE MEM_WORKER_UNCACHED_BASE
#endif
// Distance from a cached address to its uncached alias: uncached = cached + MEM_L1_UNCACHED_OFFSET. A core whose own
// cached view starts at 0 has MEM_L1_UNCACHED_OFFSET == MEM_L1_UNCACHED_BASE. A Keraunos CCE's own cached view starts at
// ETH_CCE_LOCAL_BASE (CCE1: 4 MiB), so subtracting MEM_L1_UNCACHED_BASE there would land in the sibling CCE's SRAM.
#if defined(COMPILE_FOR_IDLE_ERISC) || defined(COMPILE_FOR_ERISC)
#define MEM_L1_UNCACHED_OFFSET MEM_IERISC_UNCACHED_BASE
#else
#define MEM_L1_UNCACHED_OFFSET MEM_L1_UNCACHED_BASE
#endif
#define MEM_IERISC_LOCAL_SIZE MEM_DM_LOCAL_SIZE
#define MEM_SUBORDINATE_IERISC_LOCAL_SIZE MEM_IERISC_LOCAL_SIZE
#define MEM_IERISC_LOCAL_HARTS 8
// One idle-ethernet core is one CCE of an HSIO tile, so a tile is two cores (CCE0 and CCE1). Each CCE sees
// its own SRAM at local 0, and the sibling CCE's SRAM in the next window, MEM_IERISC_PEER_CCE_BASE (cached;
// the uncached alias is MEM_L1_UNCACHED_BASE above it). Bring-up programs that view for both CCEs.
#define MEM_IERISC_ETH_CCES 2
#define MEM_IERISC_ETH_CCE_BASE(eth_cce) ((eth_cce) * MEM_IERISC_L1_SIZE)
// The host and the HAL use CCE-relative offsets (CCE0's view). A firmware or kernel build is linked at its own CCE's
// native addresses, where ETH_CCE_LOCAL_BASE is that CCE's SRAM and ETH_CCE_PEER_BASE its sibling's (the JIT defines
// both per build).
#ifndef ETH_CCE_LOCAL_BASE
#define ETH_CCE_LOCAL_BASE 0
#endif
#ifndef ETH_CCE_PEER_BASE
#define ETH_CCE_PEER_BASE MEM_IERISC_L1_SIZE
#endif
#define MEM_IERISC_PEER_CCE_BASE ETH_CCE_PEER_BASE
// Offsets 0..63 are reset-vector registers, not SRAM. Reserve through 128 and start the mailbox there.
#define MEM_IERISC_RESERVED_SIZE 128
// Watcher ring buffer lock (cached view of this CCE's own SRAM). A Keraunos CCE has no NEO cluster semaphore to claim
// slots with, so harts claim them under this lock, as a Mimir CCE does. Offsets 0..63 are registers and 64 is the
// barrier word; the lock sits in the same reserved block, above them.
#define MEM_IERISC_WATCHER_RING_BUFFER_LOCK 96
#define MEM_IERISC_MAILBOX_BASE MEM_IERISC_RESERVED_SIZE
#define MEM_IERISC_MAILBOX_SIZE 32768
#define MEM_IERISC_MAILBOX_END (MEM_IERISC_MAILBOX_BASE + MEM_IERISC_MAILBOX_SIZE)
#define MEM_IERISC_L1_INLINE_BASE MEM_IERISC_MAILBOX_END
#define MEM_IERISC_L1_INLINE_END MEM_IERISC_L1_INLINE_BASE
#define MEM_IERISC_FIRMWARE_BASE MEM_IERISC_L1_INLINE_END
#define MEM_IERISC_FIRMWARE_SIZE (24 * 1024)
// One image for every hart. The subordinate symbols name that same image.
#define MEM_SUBORDINATE_IERISC_FIRMWARE_BASE MEM_IERISC_FIRMWARE_BASE
#define MEM_SUBORDINATE_IERISC_FIRMWARE_SIZE MEM_IERISC_FIRMWARE_SIZE
#define MEM_SUBORDINATE_IERISC_FIRMWARE_END (MEM_IERISC_FIRMWARE_BASE + MEM_IERISC_FIRMWARE_SIZE)
#define MEM_IERISC_GLOBAL_BASE MEM_SUBORDINATE_IERISC_FIRMWARE_END
#define MEM_IERISC_GLOBAL_SIZE MEM_DM_GLOBAL_SIZE
#define MEM_IERISC_LOCAL_BASE (MEM_IERISC_GLOBAL_BASE + MEM_IERISC_GLOBAL_SIZE * (MEM_IERISC_LOCAL_HARTS + 1))
#define MEM_IERISC_MAP_END (MEM_IERISC_LOCAL_BASE + (MEM_IERISC_LOCAL_SIZE * MEM_IERISC_LOCAL_HARTS))
#define MEM_IERISC_INIT_LOCAL_L1_BASE_SCRATCH MEM_IERISC_MAP_END
#define MEM_SUBORDINATE_IERISC_INIT_LOCAL_L1_BASE_SCRATCH MEM_IERISC_INIT_LOCAL_L1_BASE_SCRATCH
#define MEM_IERISC_STACK_MIN_SIZE MEM_DM_STACK_MIN_SIZE
#define MEM_SUBORDINATE_IERISC_STACK_MIN_SIZE MEM_IERISC_STACK_MIN_SIZE
// The top of the scratch holds the semaphore regions.
#define MEM_IERISC_SEM_REGIONS_SIZE \
    (MEM_NOC_CAS_RET_SIZE + MEM_NOC_SEM_LOCK_SIZE + MEM_DM_CACHED_SEM_SIZE + MEM_DM_CACHED_SEM_LOCK_SIZE)
#define MEM_IERISC_BANK_TO_NOC_SCRATCH (MEM_IERISC_INIT_LOCAL_L1_BASE_SCRATCH + 1024 + MEM_IERISC_SEM_REGIONS_SIZE)
#define MEM_IERISC_BANK_TO_NOC_SIZE (MEM_BANK_TO_NOC_XY_SIZE + MEM_BANK_OFFSET_SIZE)
// The four semaphore regions as one block in the top of the init-local scratch, in the order worker and dispatch
// cores use: NoC CAS return slots, EXTERNAL lock words, cached pool, cached lock rows. The loader only copies
// init data there for sections linked at MEM_LOCAL_BASE, and a CCE build links none. These are offsets into one
// CCE's SRAM: CCE0 and CCE1 each have the block, and each zeroes its own at boot.
#define MEM_IERISC_NOC_CAS_RET_BASE (MEM_IERISC_BANK_TO_NOC_SCRATCH - MEM_IERISC_SEM_REGIONS_SIZE)
#define MEM_IERISC_NOC_SEM_LOCK_BASE (MEM_IERISC_NOC_CAS_RET_BASE + MEM_NOC_CAS_RET_SIZE)
#define MEM_IERISC_SEM_CACHED_POOL_BASE (MEM_IERISC_NOC_SEM_LOCK_BASE + MEM_NOC_SEM_LOCK_SIZE)
#define MEM_IERISC_SEM_CACHED_LOCK_BASE (MEM_IERISC_SEM_CACHED_POOL_BASE + MEM_DM_CACHED_SEM_SIZE)
#if (MEM_IERISC_NOC_CAS_RET_BASE % 64 != 0)
#error "Idle-eth semaphore regions must start on a 64B cache line"
#endif
// KeraunosSpaRoutes (hostdev/keraunos_spa_routes.h), host-written per core, read by experimental/keraunos_cce.h.
#define MEM_IERISC_SPA_ROUTES_BASE (MEM_IERISC_BANK_TO_NOC_SCRATCH + MEM_IERISC_BANK_TO_NOC_SIZE)
#define MEM_IERISC_SPA_ROUTES_SIZE 128
#define MEM_IERISC_KERNEL_CONFIG_BASE (MEM_IERISC_SPA_ROUTES_BASE + MEM_IERISC_SPA_ROUTES_SIZE)
#define MEM_IERISC_KERNEL_CONFIG_SIZE (2 * 1024)
#define MEM_IERISC_KERNEL_BASE ((MEM_IERISC_KERNEL_CONFIG_BASE + MEM_IERISC_KERNEL_CONFIG_SIZE + 63) & ~63)
#define MEM_IERISC_KERNEL_SIZE MEM_DM_KERNEL_SIZE

// Fabric symbols stay defined for the shared headers. They sit after the kernels.
#define MEM_IERISC_ROUTING_TABLE_BASE \
    ((MEM_IERISC_KERNEL_BASE + MEM_IERISC_KERNEL_SIZE * MEM_IERISC_LOCAL_HARTS + 31) & ~31)
#define MEM_IERISC_FABRIC_ROUTING_PATH_BASE (MEM_IERISC_ROUTING_TABLE_BASE + MEM_OFFSET_OF_ROUTING_PATHS)
#define MEM_IERISC_FABRIC_ROUTING_PATH_BASE_1D MEM_IERISC_FABRIC_ROUTING_PATH_BASE
#define MEM_IERISC_FABRIC_ROUTING_PATH_BASE_2D MEM_IERISC_FABRIC_ROUTING_PATH_BASE
#define MEM_IERISC_FABRIC_ROUTING_PATH_END (MEM_IERISC_FABRIC_ROUTING_PATH_BASE + MEM_ERISC_FABRIC_ROUTING_PATH_SIZE)
#define MEM_IERISC_EXIT_NODE_TABLE_BASE MEM_IERISC_FABRIC_ROUTING_PATH_END
#define MEM_IERISC_EXIT_NODE_TABLE_END (MEM_IERISC_EXIT_NODE_TABLE_BASE + MEM_EXIT_NODE_TABLE_SIZE)
// The CCE's NOC routes (CceNocRoutes, hostdev/cce_noc_routes.h), written by the host before launch.
#define MEM_IERISC_NOC_ROUTES_SIZE 320
#define MEM_IERISC_NOC_ROUTES_BASE ((MEM_IERISC_ROUTING_TABLE_BASE + MEM_IERISC_ROUTING_TABLE_SIZE + 63) & ~63)
// A fabric worker on a CCE: the connection table the control plane writes, and the packet header pool, as the
// Tensix map has them.
#define MEM_IERISC_FABRIC_CONNECTIONS_BASE (MEM_IERISC_NOC_ROUTES_BASE + MEM_IERISC_NOC_ROUTES_SIZE)
#define MEM_IERISC_FABRIC_CONNECTIONS_SIZE MEM_TENSIX_FABRIC_CONNECTIONS_SIZE
#define MEM_IERISC_PACKET_HEADER_POOL_BASE (MEM_IERISC_FABRIC_CONNECTIONS_BASE + MEM_IERISC_FABRIC_CONNECTIONS_SIZE)
#if (MEM_IERISC_PACKET_HEADER_POOL_BASE % 16 != 0)
#error "IERISC packet header pool base must be 16-byte aligned"
#endif
// MEM_PACKET_HEADER_POOL_SIZE with MaxDMProcessorsPerCoreType = MEM_IERISC_LOCAL_HARTS, which a host build of this map
// cannot see.
#define MEM_IERISC_PACKET_HEADER_POOL_SIZE (PACKET_HEADER_MAX_SIZE * 6 * 2 * MEM_IERISC_LOCAL_HARTS)
// The Ethernet link of this CCE, written by the host before launch: EthLink (hostdev/eth_link.h).
#define MEM_IERISC_FABRIC_ETH_LINK_SIZE 16
#define MEM_IERISC_FABRIC_ETH_LINK_BASE (MEM_IERISC_PACKET_HEADER_POOL_BASE + MEM_IERISC_PACKET_HEADER_POOL_SIZE)
// Unreserved L1 of an idle Ethernet core: above the regions both Ethernet slots have.
#define MEM_IERISC_UNRESERVED_BASE ((MEM_IERISC_FABRIC_ETH_LINK_BASE + MEM_IERISC_FABRIC_ETH_LINK_SIZE + 63) & ~63)
// Fabric router regions on a linked Keraunos CCE (ACTIVE_ETH), after the routing table. Router state and command
// alias the routing table head, as on Blackhole.
#define MEM_IERISC_ROUTING_TABLE_SIZE MEM_ROUTING_TABLE_SIZE
#define MEM_IERISC_FABRIC_ROUTER_STATE_BASE MEM_IERISC_ROUTING_TABLE_BASE
#define MEM_IERISC_FABRIC_ROUTER_COMMAND_BASE (MEM_IERISC_ROUTING_TABLE_BASE + 16)
// sizeof(FabricTelemetry), including the postcode (4 B) and scratch (28 B) words at its end.
#define MEM_IERISC_FABRIC_TELEMETRY_SIZE 160
#define MEM_IERISC_FABRIC_TELEMETRY_BASE MEM_IERISC_UNRESERVED_BASE
#define MEM_IERISC_FABRIC_POSTCODES_SIZE 4
#define MEM_IERISC_FABRIC_SCRATCH_SIZE 28
#define MEM_IERISC_FABRIC_POSTCODES_BASE                                                                      \
    (MEM_IERISC_FABRIC_TELEMETRY_BASE + MEM_IERISC_FABRIC_TELEMETRY_SIZE - MEM_IERISC_FABRIC_POSTCODES_SIZE - \
     MEM_IERISC_FABRIC_SCRATCH_SIZE)
#define MEM_IERISC_FABRIC_SCRATCH_BASE \
    (MEM_IERISC_FABRIC_TELEMETRY_BASE + MEM_IERISC_FABRIC_TELEMETRY_SIZE - MEM_IERISC_FABRIC_SCRATCH_SIZE)
#define MEM_IERISC_FABRIC_KERNEL_HEARTBEAT_SIZE 16
#define MEM_IERISC_FABRIC_KERNEL_HEARTBEAT_BASE (MEM_IERISC_FABRIC_TELEMETRY_BASE + MEM_IERISC_FABRIC_TELEMETRY_SIZE)
#define MEM_IERISC_FABRIC_ROUTER_END (MEM_IERISC_FABRIC_KERNEL_HEARTBEAT_BASE + MEM_IERISC_FABRIC_KERNEL_HEARTBEAT_SIZE)
#define MEM_IERISC_ROUTER_UNRESERVED_BASE ((MEM_IERISC_FABRIC_ROUTER_END + 63) & ~63)

// Offset 0 is the reset-vector register. Every hart starts there.
#define ETH_BOOT_HART_RESET_VECTOR 0
#define IERISC_RESET_PC ETH_BOOT_HART_RESET_VECTOR
#define SUBORDINATE_IERISC_RESET_PC ETH_BOOT_HART_RESET_VECTOR

/////////////
// Active ERISC memory map
// TODO: These are added here to enable aerisc compilation but are replicated in eth_l1_address_map
// eth_l1_address_map should be removed in favour of this file
#define MEM_AERISC_LOCAL_SIZE MEM_ERISC_LOCAL_SIZE
#define MEM_SUBORDINATE_AERISC_LOCAL_SIZE MEM_ERISC_LOCAL_SIZE
// A linked Ethernet core (ACTIVE_ETH) is a Keraunos CCE whose Ethernet link has a peer. Its map has the idle map's
// layout through the regions both Ethernet slots have; the fabric router regions follow them.
#define MEM_AERISC_RESERVED_SIZE 128
#define MEM_AERISC_MAILBOX_BASE MEM_AERISC_RESERVED_SIZE
#define MEM_AERISC_MAILBOX_SIZE MEM_ERISC_MAILBOX_SIZE
#define MEM_AERISC_MAILBOX_END (MEM_AERISC_MAILBOX_BASE + MEM_AERISC_MAILBOX_SIZE)
#define MEM_AERISC_L1_INLINE_BASE MEM_AERISC_MAILBOX_END
#define MEM_AERISC_L1_INLINE_END MEM_AERISC_L1_INLINE_BASE
#define MEM_AERISC_FIRMWARE_BASE MEM_AERISC_L1_INLINE_END
#define MEM_AERISC_FIRMWARE_SIZE MEM_ERISC_FIRMWARE_SIZE
#define MEM_SUBORDINATE_AERISC_FIRMWARE_BASE (MEM_AERISC_FIRMWARE_BASE + MEM_AERISC_FIRMWARE_SIZE)
#define MEM_SUBORDINATE_AERISC_FIRMWARE_SIZE MEM_ERISC_FIRMWARE_SIZE
#define MEM_AERISC_MAP_END (MEM_SUBORDINATE_AERISC_FIRMWARE_BASE + MEM_SUBORDINATE_AERISC_FIRMWARE_SIZE)
#define MEM_AERISC_LOCAL_HARTS 8
#define MEM_AERISC_GLOBAL_BASE (MEM_AERISC_FIRMWARE_BASE + MEM_AERISC_FIRMWARE_SIZE)
#define MEM_AERISC_GLOBAL_SIZE MEM_DM_GLOBAL_SIZE
#define MEM_AERISC_LOCAL_BASE (MEM_AERISC_GLOBAL_BASE + MEM_AERISC_GLOBAL_SIZE * (MEM_AERISC_LOCAL_HARTS + 1))
#define MEM_AERISC_MAP_END (MEM_AERISC_LOCAL_BASE + (MEM_AERISC_LOCAL_SIZE * MEM_AERISC_LOCAL_HARTS))
#define MEM_AERISC_INIT_LOCAL_L1_BASE_SCRATCH MEM_AERISC_MAP_END
#define MEM_AERISC_BANK_TO_NOC_SCRATCH (MEM_AERISC_INIT_LOCAL_L1_BASE_SCRATCH + 1024 + MEM_IERISC_SEM_REGIONS_SIZE)
#define MEM_AERISC_BANK_TO_NOC_SIZE (MEM_BANK_TO_NOC_XY_SIZE + MEM_BANK_OFFSET_SIZE)
#define MEM_AERISC_SPA_ROUTES_BASE (MEM_AERISC_BANK_TO_NOC_SCRATCH + MEM_AERISC_BANK_TO_NOC_SIZE)
#define MEM_AERISC_SPA_ROUTES_SIZE 128
#define MEM_AERISC_KERNEL_CONFIG_BASE (MEM_AERISC_SPA_ROUTES_BASE + MEM_AERISC_SPA_ROUTES_SIZE)
#define MEM_AERISC_KERNEL_CONFIG_SIZE (2 * 1024)
#define MEM_AERISC_KERNEL_BASE ((MEM_AERISC_KERNEL_CONFIG_BASE + MEM_AERISC_KERNEL_CONFIG_SIZE + 63) & ~63)
#define MEM_AERISC_KERNEL_SIZE MEM_DM_KERNEL_SIZE
#define MEM_AERISC_ROUTING_TABLE_BASE \
    ((MEM_AERISC_KERNEL_BASE + MEM_AERISC_KERNEL_SIZE * MEM_AERISC_LOCAL_HARTS + 31) & ~31)
#define MEM_AERISC_ROUTING_TABLE_SIZE MEM_ROUTING_TABLE_SIZE
// AERISC fabric routing paths (union = same offset for 1D and 2D)
#define MEM_AERISC_FABRIC_ROUTING_PATH_BASE (MEM_AERISC_ROUTING_TABLE_BASE + MEM_OFFSET_OF_ROUTING_PATHS)
#define MEM_AERISC_FABRIC_ROUTING_PATH_BASE_1D MEM_AERISC_FABRIC_ROUTING_PATH_BASE
#define MEM_AERISC_FABRIC_ROUTING_PATH_BASE_2D MEM_AERISC_FABRIC_ROUTING_PATH_BASE
#define MEM_AERISC_EXIT_NODE_TABLE_BASE (MEM_AERISC_FABRIC_ROUTING_PATH_BASE + MEM_ERISC_FABRIC_ROUTING_PATH_SIZE)
#define MEM_AERISC_NOC_CHANNELS_SIZE 64
#define MEM_AERISC_NOC_CHANNELS_BASE ((MEM_AERISC_ROUTING_TABLE_BASE + MEM_AERISC_ROUTING_TABLE_SIZE + 63) & ~63)
#define MEM_AERISC_FABRIC_CONNECTIONS_BASE (MEM_AERISC_NOC_CHANNELS_BASE + MEM_AERISC_NOC_CHANNELS_SIZE)
#define MEM_AERISC_FABRIC_CONNECTIONS_SIZE MEM_TENSIX_FABRIC_CONNECTIONS_SIZE
#define MEM_AERISC_PACKET_HEADER_POOL_BASE (MEM_AERISC_FABRIC_CONNECTIONS_BASE + MEM_AERISC_FABRIC_CONNECTIONS_SIZE)
#define MEM_AERISC_PACKET_HEADER_POOL_SIZE (PACKET_HEADER_MAX_SIZE * 6 * 2 * MEM_AERISC_LOCAL_HARTS)
#define MEM_AERISC_FABRIC_ETH_LINK_SIZE 16
#define MEM_AERISC_FABRIC_ETH_LINK_BASE (MEM_AERISC_PACKET_HEADER_POOL_BASE + MEM_AERISC_PACKET_HEADER_POOL_SIZE)
// Fabric router regions on a linked Keraunos CCE (ACTIVE_ETH), after the regions both Ethernet slots have. Router
// state and command alias the routing table head, as on Blackhole.
#define MEM_AERISC_FABRIC_ROUTER_STATE_BASE MEM_AERISC_ROUTING_TABLE_BASE
#define MEM_AERISC_FABRIC_ROUTER_COMMAND_BASE (MEM_AERISC_ROUTING_TABLE_BASE + 16)
// sizeof(FabricTelemetry), including the postcode (4 B) and scratch (28 B) words at its end.
#define MEM_AERISC_FABRIC_TELEMETRY_SIZE 160
#define MEM_AERISC_FABRIC_TELEMETRY_BASE \
    ((MEM_AERISC_FABRIC_ETH_LINK_BASE + MEM_AERISC_FABRIC_ETH_LINK_SIZE + 63) & ~63)
#define MEM_AERISC_FABRIC_POSTCODES_SIZE 4
#define MEM_AERISC_FABRIC_SCRATCH_SIZE 28
#define MEM_AERISC_FABRIC_POSTCODES_BASE                                                                      \
    (MEM_AERISC_FABRIC_TELEMETRY_BASE + MEM_AERISC_FABRIC_TELEMETRY_SIZE - MEM_AERISC_FABRIC_POSTCODES_SIZE - \
     MEM_AERISC_FABRIC_SCRATCH_SIZE)
#define MEM_AERISC_FABRIC_SCRATCH_BASE \
    (MEM_AERISC_FABRIC_TELEMETRY_BASE + MEM_AERISC_FABRIC_TELEMETRY_SIZE - MEM_AERISC_FABRIC_SCRATCH_SIZE)
#define MEM_AERISC_FABRIC_KERNEL_HEARTBEAT_SIZE 16
#define MEM_AERISC_FABRIC_KERNEL_HEARTBEAT_BASE (MEM_AERISC_FABRIC_TELEMETRY_BASE + MEM_AERISC_FABRIC_TELEMETRY_SIZE)
// Device address of the router heartbeat: the uncached alias, since the host polls it.
#define MEM_FABRIC_KERNEL_HEARTBEAT (MEM_AERISC_FABRIC_KERNEL_HEARTBEAT_BASE + MEM_IERISC_UNCACHED_BASE)
#define MEM_AERISC_UNRESERVED_BASE \
    ((MEM_AERISC_FABRIC_KERNEL_HEARTBEAT_BASE + MEM_AERISC_FABRIC_KERNEL_HEARTBEAT_SIZE + 63) & ~63)

#define MEM_AERISC_INIT_LOCAL_L1_BASE_SCRATCH MEM_AERISC_MAP_END
#define MEM_SUBORDINATE_AERISC_INIT_LOCAL_L1_BASE_SCRATCH (MEM_AERISC_INIT_LOCAL_L1_BASE_SCRATCH + MEM_ERISC_LOCAL_SIZE)

#define MEM_AERISC_STACK_MIN_SIZE MEM_ERISC_STACK_MIN_SIZE
#define MEM_SUBORDINATE_AERISC_STACK_MIN_SIZE MEM_ERISC_STACK_MIN_SIZE

#define MEM_AERISC_BANK_TO_NOC_SCRATCH \
    (MEM_SUBORDINATE_AERISC_INIT_LOCAL_L1_BASE_SCRATCH + MEM_SUBORDINATE_ERISC_LOCAL_SIZE)
#define MEM_AERISC_BANK_TO_NOC_SIZE (MEM_BANK_TO_NOC_XY_SIZE + MEM_BANK_OFFSET_SIZE)

#define AERISC_RESET_PC (MEM_LOCAL_BASE | 0x14000)
#define SUBORDINATE_AERISC_RESET_PC (MEM_LOCAL_BASE | 0x14008)

/////////////
// CCE (DRAM-core) memory map
//
// Mimir CCE SRAM is the Quasar analogue of Blackhole DRISC L1, but it has three different
// addresses depending on who is looking:
//
//   - Local CPU (the hart itself): its own SRAM at 0. Kernels that must be host-visible store
//     through MEM_L1_UNCACHED_BASE. On a CCE that is MEM_WORKER_UNCACHED_BASE.
//   - Host / local AXI: CCE n's SRAM at 0x40000000 + n * MEM_MIMIR_CCE_L1_SIZE. The host path does not
//     go through the hart cache, so this is not the uncached alias even where a numeric field
//     happens to match. No define for it here: host code never forms this address, and UMD owns it.
//   - Package-global SPA: 0x1280000000 + n * 4MB.
//
// Firmware is linked against the local CPU view, so MEM_MIMIR_CCE_SRAM_LOCAL_BASE is 0 and the offsets
// below serve as both the hart's addresses and the Mimir-local HAL's. Metal cluster access uses
// the DRAM-core coordinate plus this tag; UMD maps that tagged window onto the host AXI view.
// A package-ATT descriptor does not use this tag. Its HAL l1_noc_offset is the CCE SRAM window
// at 0x1280000000.
//
#define MEM_MIMIR_CCE_L1_NOC_OFFSET 0x2000000000ULL
#define MEM_MIMIR_CCE_SRAM_LOCAL_BASE 0x0
#define MEM_MIMIR_CCE_L1_BASE 0x0
#define MEM_MIMIR_CCE_L1_SIZE (4 * 1024 * 1024)
#define MEM_MIMIR_CCE_RESERVED_SIZE 128
// Cached watcher semaphore. Give it a dedicated cache line: host-visible mailbox state is updated
// through the uncached alias, and a cached writeback must not overwrite neighboring fields.
#define MEM_MIMIR_CCE_WATCHER_RING_BUFFER_LOCK 64
#define MEM_MIMIR_CCE_MAILBOX_BASE MEM_MIMIR_CCE_RESERVED_SIZE
// Must hold mailboxes_t as instantiated for CCE (COMPILE_FOR_DRISC, PROCESSOR_COUNT == 8):
// profiler_msg_t.buffer[8], DevicePrintBuffer<1632, 8>, and watcher already sized to
// MaxProcessorsPerCoreType. The static_assert in qa_hal_dram.cpp fires if this is too small.
#define MEM_MIMIR_CCE_MAILBOX_SIZE 32768
#define MEM_MIMIR_CCE_MAILBOX_END (MEM_MIMIR_CCE_MAILBOX_BASE + MEM_MIMIR_CCE_MAILBOX_SIZE)
#define MEM_MIMIR_CCE_FIRMWARE_BASE MEM_MIMIR_CCE_MAILBOX_END
#define MEM_MIMIR_CCE_FIRMWARE_SIZE (24 * 1024)
#define MEM_MIMIR_CCE_GLOBAL_BASE (MEM_MIMIR_CCE_FIRMWARE_BASE + MEM_MIMIR_CCE_FIRMWARE_SIZE)
#define MEM_MIMIR_CCE_GLOBAL_SIZE MEM_DM_GLOBAL_SIZE
// crt0 indexes TLS by mhartid. One shared firmware image, one TLS slot per CCE hart.
#define MEM_MIMIR_CCE_LOCAL_SIZE MEM_DM_LOCAL_SIZE
#define MEM_MIMIR_CCE_LOCAL_HARTS 8
// Global slot 0 is the firmware's .data/.bss (__fw_data); slots 1..MEM_MIMIR_CCE_LOCAL_HARTS are the
// per-hart kernel .data/.bss (__kn_data). Without the kernel slots, __kn_data would alias the TLS
// base below.
#define MEM_MIMIR_CCE_LOCAL_BASE (MEM_MIMIR_CCE_GLOBAL_BASE + MEM_MIMIR_CCE_GLOBAL_SIZE * (MEM_MIMIR_CCE_LOCAL_HARTS + 1))
#define MEM_MIMIR_CCE_MAP_END (MEM_MIMIR_CCE_LOCAL_BASE + (MEM_MIMIR_CCE_LOCAL_SIZE * MEM_MIMIR_CCE_LOCAL_HARTS))
#define MEM_MIMIR_CCE_INIT_LOCAL_L1_BASE_SCRATCH MEM_MIMIR_CCE_MAP_END
// The top of the scratch holds the semaphore regions.
#define MEM_MIMIR_CCE_SEM_REGIONS_SIZE \
    (MEM_NOC_CAS_RET_SIZE + MEM_NOC_SEM_LOCK_SIZE + MEM_DM_CACHED_SEM_SIZE + MEM_DM_CACHED_SEM_LOCK_SIZE)
#define MEM_MIMIR_CCE_INIT_LOCAL_L1_SCRATCH_SIZE (1 * 1024 + MEM_MIMIR_CCE_SEM_REGIONS_SIZE)
#define MEM_MIMIR_CCE_BANK_TO_NOC_SCRATCH (MEM_MIMIR_CCE_INIT_LOCAL_L1_BASE_SCRATCH + MEM_MIMIR_CCE_INIT_LOCAL_L1_SCRATCH_SIZE)
#define MEM_MIMIR_CCE_BANK_TO_NOC_SIZE (MEM_BANK_TO_NOC_XY_SIZE + MEM_BANK_OFFSET_SIZE)
// The four semaphore regions as one block in the top of the init-local scratch, in the order worker and dispatch
// cores use: NoC CAS return slots, EXTERNAL lock words, cached pool, cached lock rows. The loader only copies
// init data there for sections linked at MEM_LOCAL_BASE, and a CCE build links none.
#define MEM_MIMIR_CCE_NOC_CAS_RET_BASE (MEM_MIMIR_CCE_BANK_TO_NOC_SCRATCH - MEM_MIMIR_CCE_SEM_REGIONS_SIZE)
#define MEM_MIMIR_CCE_NOC_SEM_LOCK_BASE (MEM_MIMIR_CCE_NOC_CAS_RET_BASE + MEM_NOC_CAS_RET_SIZE)
#define MEM_MIMIR_CCE_SEM_CACHED_POOL_BASE (MEM_MIMIR_CCE_NOC_SEM_LOCK_BASE + MEM_NOC_SEM_LOCK_SIZE)
#define MEM_MIMIR_CCE_SEM_CACHED_LOCK_BASE (MEM_MIMIR_CCE_SEM_CACHED_POOL_BASE + MEM_DM_CACHED_SEM_SIZE)
#if (MEM_MIMIR_CCE_NOC_CAS_RET_BASE % 64 != 0)
#error "Mimir CCE semaphore regions must start on a 64B cache line"
#endif
// Written by the host after drisc.cc has copied the bank tables out of the preceding scratch
// range. It is persistent CCE-kernel configuration, not boot code or mailbox storage.
#define MEM_MIMIR_CCE_SPA_ROUTES_SIZE 128
#define MEM_MIMIR_CCE_SPA_ROUTES_BASE (MEM_MIMIR_CCE_BANK_TO_NOC_SCRATCH + MEM_MIMIR_CCE_BANK_TO_NOC_SIZE)
#define MEM_MIMIR_CCE_KERNEL_CONFIG_BASE (MEM_MIMIR_CCE_SPA_ROUTES_BASE + MEM_MIMIR_CCE_SPA_ROUTES_SIZE)
#define MEM_MIMIR_CCE_KERNEL_CONFIG_SIZE (2 * 1024)
#define MEM_MIMIR_CCE_KERNEL_BASE ((MEM_MIMIR_CCE_KERNEL_CONFIG_BASE + MEM_MIMIR_CCE_KERNEL_CONFIG_SIZE + 63) & ~63)
#define MEM_MIMIR_CCE_KERNEL_SIZE MEM_DM_KERNEL_SIZE
#define MEM_MIMIR_CCE_STACK_MIN_SIZE MEM_DM_STACK_MIN_SIZE
// Cached local offset, same as the host HAL. Device code adds MEM_L1_UNCACHED_BASE.
#define MEM_DRISC_MAILBOX_BASE MEM_MIMIR_CCE_MAILBOX_BASE
// Metal boot hart is 0. The value is a local CPU address, so it is the same on
// every CCE. CCE_RESET_VECTOR_BASE itself names CCE0; UMD offsets it per CCE.
#define CCE_RESET_VECTOR_BASE 0x02000000
#define MIMIR_CCE_BOOT_HART_RESET_VECTOR CCE_RESET_VECTOR_BASE

/////////////
// Padding/alignment restriction needed in linker scripts for erisc
#define MEM_IERISC_KERNEL_PAD 32
