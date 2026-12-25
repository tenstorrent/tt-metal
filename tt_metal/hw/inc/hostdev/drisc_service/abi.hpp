// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "internal/tt-1xx/blackhole/dev_mem_map.h"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"

// Defines the host <-> kernel contract. Only tt-metal's own client builds these structs, so they can change with the
// kernel.

namespace tt::tt_metal::internal::drisc_service::abi {

// Bump on any change to this file that the kernel and the host must agree on.
inline constexpr uint32_t ABI_VERSION = 16;

// GDDR6 MC MPFE round-robin weight: 0 = hardware default, 1..7 = extra round-robin slots.
// Only the bank's free-tile seat accesses MC registers (SYSIP-400 single-writer rule). It manages the MPFE ports of
// all 3 tiles of the bank, in this order:
//   [0] free tile
//   [1] NoC1-endpoint tile (worker_endpoint[1])
//   [2] NoC0-endpoint tile (worker_endpoint[0], ordinary traffic)
inline constexpr uint32_t MPFE_NUM_PORTS = 3;
// Port numbers, as the MC registers count them; port 0 is not a DRISC tile's and marks an unmanaged entry.
inline constexpr uint32_t MPFE_FIRST_PORT = 1;
inline constexpr uint32_t MPFE_LAST_PORT = MPFE_FIRST_PORT + MPFE_NUM_PORTS - 1;
inline constexpr uint32_t MPFE_MAX_WEIGHT = 7;
inline constexpr uint32_t MPFE_MAX_RETRIES = 3;

constexpr uint32_t pack_mpfe_weights(
    uint32_t free_weight, uint32_t noc1_endpoint_weight, uint32_t ordinary_weight = 0) {
    return (free_weight & 0xFu) | ((noc1_endpoint_weight & 0xFu) << 4) | ((ordinary_weight & 0xFu) << 8);
}
constexpr uint32_t unpack_mpfe_weight(uint32_t packed, uint32_t idx) { return (packed >> (4u * idx)) & 0xFu; }

// ServiceHeader::mpfe_status[idx] layout (written only by the free-tile seat; 0 on the NoC1-endpoint-tile seat):
//   [2:0]   observed weight after the last read/write (0..7)
//   [6:4]   expected weight of the last read/write (0..7)
//   [10:8]  MPFE port (1..3); 0 means this seat never accessed MC registers
//   [23:16] maximum verification retries across all writes to this port (boot, attach, detach, exit)
//   [30]    written bit: set if this kernel run issued at least one MC write to this port
//   [31]    sticky mismatch bit: set if any write still did not match after MPFE_MAX_RETRIES retries
inline constexpr uint32_t MPFE_STATUS_OBSERVED_MASK = 0x7u;
inline constexpr uint32_t MPFE_STATUS_EXPECTED_SHIFT = 4;
inline constexpr uint32_t MPFE_STATUS_EXPECTED_MASK = 0x7u;
inline constexpr uint32_t MPFE_STATUS_PORT_SHIFT = 8;
inline constexpr uint32_t MPFE_STATUS_PORT_MASK = 0x7u;
inline constexpr uint32_t MPFE_STATUS_RETRIES_SHIFT = 16;
inline constexpr uint32_t MPFE_STATUS_RETRIES_MASK = 0xFFu;
inline constexpr uint32_t MPFE_STATUS_WRITTEN_BIT = 1u << 30;
inline constexpr uint32_t MPFE_STATUS_MISMATCH_BIT = 1u << 31;

// ServiceHeader.state. Magic values, so L1 left over from anything else reads as not running.
enum ServiceState : uint32_t {
    SERVICE_BOOTING = 0xD15C0001,   // host: image loaded, reset about to be released
    SERVICE_RUNNING = 0xD15C0002,   // kernel: serving slots
    SERVICE_STOPPING = 0xD15C0003,  // kernel: no client left, last rescan before stopping
    SERVICE_STOPPED = 0xD15C0004,   // kernel: writes flushed, about to return; or host: core held in reset
};
constexpr bool is_service_state(uint32_t word) { return word >= SERVICE_BOOTING && word <= SERVICE_STOPPED; }

// One end of a NoC transfer: an address within a tile, and the tile.
struct NocEndpoint {
    uint64_t local_addr;   // tile-local address: DRAM offset, or host IOVA
    uint32_t noc_xy_addr;  // packed (y << 6) | x, as NOC_XY_COORD / *_ADDR_COORDINATE

    constexpr NocEndpoint at_offset(uint64_t offset) const { return NocEndpoint{local_addr + offset, noc_xy_addr}; }
};
static_assert(sizeof(NocEndpoint) == 16);

// Command that tells the kernel to transfer data from one endpoint to another.
struct KernelCommand {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t size;
    uint16_t src_noc_xy_addr;
    uint16_t dst_noc_xy_addr;  // low 12 bits coords, top 4 bits CommandKind
};
static_assert(sizeof(KernelCommand) == 24);

// Coords are {y[5:0], x[5:0]} (NOC_XY_ENCODING; the kernel asserts NOC_COORD_BITS against NOC_ADDR_NODE_ID_BITS), so
// dst_noc_xy_addr's top 4 bits carry the kind. CMD_SINGLE's kind is 0, and the kernel never routes the coords of a
// CMD_BATCH or CMD_LOCAL, so kind bits never reach the NIU.
//
// CMD_LOCAL copies within the GDDR bank of the kernel's seat, over the seat's DMA engine instead of the NoC. Its
// addresses are byte offsets within that bank, its coords are unused, and its size must be a multiple of
// LOCAL_SIZE_ALIGN. A batch may carry CMD_SINGLE and CMD_LOCAL entries.
//
// A CMD_BATCH lists up to LIST_MAX_COMMANDS copies. Its list lies in host memory for a client on the host, which sends
// at most BATCH_MAX_COMMANDS, or in any memory the seat can read for a client on the device.
//
// The kernel checks none of this, and only the shape of a CMD_STREAM (StreamRefusal). A command of size 0, or a batch
// that is empty, holds more than LIST_MAX_COMMANDS entries or holds a CMD_BATCH, is undefined: an empty batch stalls
// the client's slot for good.
enum CommandKind : uint16_t {
    CMD_SINGLE = 0,
    CMD_BATCH = 1,
    CMD_LOCAL = 2,
    CMD_STREAM = 3,
};

// Credit-paced GDDR -> Tensix streaming descriptor (PrefetcherPipe protocol: RecvContig, Streaming rotation,
// unified KRowMajor 48KB/24KB, DRAIN, and WAIT_SIG, sharing the 96 KB BounceArena & 24 KB fairness).
inline constexpr uint32_t STREAM_MAX_RECV = 8;

inline constexpr uint8_t STREAM_PIPE_ENABLE = 1u << 0;  // PrefetcherPipe mode (config_page_addr in dram_layer_blocks)
inline constexpr uint8_t STREAM_PIPE_STREAMING = 1u << 1;  // RecvContig with per-receiver rotation[] in recv_noc_xy[]
inline constexpr uint8_t STREAM_PIPE_KROW = 1u << 2;       // KRowMajor mode
inline constexpr uint8_t STREAM_PIPE_DRAIN = 1u << 3;      // Drain pipe config_page (wait acked == sent for all r)
inline constexpr uint8_t STREAM_PIPE_WAIT_SIG = 1u << 4;   // Wait signal slot at recv_sent_l1_addr >= block_bytes

inline constexpr uint8_t STREAM_OPT_NOC0 = 1u << 0;  // Route CMD_STREAM writes & SENT atomics via NIU0 (NOC0)

// Why the kernel refused a CMD_STREAM. A refused stream moves nothing and never completes, so it stalls its own slot
// until the client detaches; other slots keep running. DRAM addresses, strides and rotations are not checked.
enum StreamRefusal : uint32_t {
    STREAM_ACCEPTED = 0,
    STREAM_REFUSED_FLAGS = 1,      // pipe_flags is 0
    STREAM_REFUSED_RECEIVERS = 2,  // the pipe has no receiver, or more than STREAM_MAX_RECV
    // block_bytes is 0, not a multiple of LOCAL_SIZE_ALIGN, larger than the ring, or above STREAM_MAX_BLOCK_BYTES
    STREAM_REFUSED_BLOCK_BYTES = 3,
    STREAM_REFUSED_BLOCK_COUNT = 4,  // total_blocks is above STREAM_MAX_BLOCKS
    STREAM_REFUSED_ROW_BYTES = 5,    // KRowMajor: row bytes are 0, unaligned, or do not divide block_bytes
    STREAM_REFUSED_PACED = 6,        // the slot is device-paced, and a stream does not stop
};
inline constexpr uint32_t STREAM_REFUSED_SLOT_SHIFT = 8;
inline constexpr uint32_t STREAM_MAX_BLOCKS = 0xFFFF;
inline constexpr uint32_t STREAM_MAX_BLOCK_BYTES = 1024 * 1024;

struct StreamDesc {
    uint64_t dram_src_base;                 // bank-local GDDR base offset
    uint32_t dram_recv_stride;              // Pipe RecvContig: slab stride | Pipe KRow: row_stride
    uint32_t dram_layer_blocks;             // Pipe: config_page_addr in DRISC L1
    uint32_t recv_l1_base;                  // leave 0: the kernel fills it from the config page
    uint32_t recv_sent_l1_addr;             // Pipe KRow: row_bytes_per_recv | WaitSig: slot_addr
    uint32_t block_bytes;                   // bytes per receiver block | WaitSig: wait_value
    uint32_t window_blocks;                 // WaitSig: forward_noc_xy (0=none)
    uint32_t total_blocks;                  // total blocks (chunks) to deliver per receiver
    uint16_t num_receivers;                 // leave 0: the kernel fills it from the config page
    uint16_t max_coalesce;                  // max contiguous blocks per txn (0=auto)
    uint16_t recv_noc_xy[STREAM_MAX_RECV];  // Pipe streaming: rotation[r]
    uint8_t reserved[5];                    // reserved for future CMD_STREAM modes (must be 0)
    uint8_t pipe_flags;                     // STREAM_PIPE_* flags
    uint8_t stream_opts;                    // STREAM_OPT_* flags (0 = use seat's noc_index)
    uint8_t dma_read_cap;  // max in-flight DMA reads (0 = auto clamp(floor(96KB/chunk)-2, 1, 4); 1..4 = explicit)
};
static_assert(sizeof(StreamDesc) == 64);
inline constexpr uint32_t NOC_COORD_BITS = 6;
inline constexpr uint32_t CMD_KIND_SHIFT = 2 * NOC_COORD_BITS;
constexpr uint32_t noc_xy(uint32_t x, uint32_t y) { return (y << NOC_COORD_BITS) | x; }
inline constexpr uint32_t LOCAL_SIZE_ALIGN = 16;
static_assert(__builtin_popcount(LOCAL_SIZE_ALIGN) == 1, "the kernel checks this with a mask");

constexpr CommandKind command_kind(const KernelCommand& command) {
    return static_cast<CommandKind>(command.dst_noc_xy_addr >> CMD_KIND_SHIFT);
}

constexpr KernelCommand make_single_command(NocEndpoint src, NocEndpoint dst, uint32_t size) {
    return KernelCommand{
        .src_addr = src.local_addr,
        .dst_addr = dst.local_addr,
        .size = size,
        .src_noc_xy_addr = static_cast<uint16_t>(src.noc_xy_addr),
        .dst_noc_xy_addr = static_cast<uint16_t>(dst.noc_xy_addr & ((1u << CMD_KIND_SHIFT) - 1)),
    };
}

constexpr KernelCommand make_local_command(uint64_t src_offset, uint64_t dst_offset, uint32_t size) {
    return KernelCommand{
        .src_addr = src_offset,
        .dst_addr = dst_offset,
        .size = size,
        .src_noc_xy_addr = 0,
        .dst_noc_xy_addr = static_cast<uint16_t>(CMD_LOCAL << CMD_KIND_SHIFT),
    };
}

// Most clients one seat serves at once.
inline constexpr uint32_t MAX_CLIENTS = 8;

// Per-client command queue entries in L1.
inline constexpr uint32_t CLIENT_QUEUE_CAPACITY = 8;
static_assert(__builtin_popcount(CLIENT_QUEUE_CAPACITY) == 1, "CLIENT_QUEUE_CAPACITY must be a power of two");

// Most commands one batch from the host carries.
inline constexpr uint32_t BATCH_MAX_COMMANDS = 64;
// Most commands one CMD_BATCH runs.
inline constexpr uint32_t LIST_MAX_COMMANDS = UINT16_MAX;
inline constexpr size_t CONTROL_PAGE_SIZE = 4096;

// The kernel's build. Its ELF carries one in section BUILD_BLOCK_SECTION, which the host checks before loading it,
// and the kernel copies it to ServiceHeader.build when it boots.
inline constexpr uint32_t BUILD_BLOCK_MAGIC = 0x44525342;  // "DRSB"
inline constexpr const char* BUILD_BLOCK_SECTION = ".drisc_service_build";
struct KernelBuildBlock {
    uint32_t magic;
    uint32_t abi_version;
};

// Client slot handshake words: type in [31:30], generation in [29:0]. The generation is never 0, so a zeroed slot never
// matches a live one, and an exit write left armed by an earlier client of the slot never matches a later one.
enum SlotWordType : uint32_t {
    SLOT_FREE = 0,
    SLOT_ATTACH = 1,  // request: host asks to attach; ack: kernel serves the slot
    SLOT_DETACH = 2,  // exit_mailbox: the client left, cleanly or by dying
    SLOT_FREED = 3,   // ack: kernel finished the client's work and will not touch its memory again
};
inline constexpr uint32_t SLOT_TYPE_SHIFT = 30;
inline constexpr uint32_t SLOT_GEN_MASK = (1u << SLOT_TYPE_SHIFT) - 1;
constexpr uint32_t slot_word(SlotWordType type, uint32_t gen) {
    return (static_cast<uint32_t>(type) << SLOT_TYPE_SHIFT) | (gen & SLOT_GEN_MASK);
}
constexpr SlotWordType slot_word_type(uint32_t word) { return static_cast<SlotWordType>(word >> SLOT_TYPE_SHIFT); }
constexpr uint32_t slot_word_gen(uint32_t word) { return word & SLOT_GEN_MASK; }

inline constexpr uint32_t BANK_ENDPOINTS = 3;  // NoC endpoints of one GDDR bank, one per DRISC

inline constexpr uint32_t NOC_ALIGNMENT = std::max(PCIE_ALIGNMENT, DRAM_ALIGNMENT);  // kernel NoC transfers go to both

// Most bytes the kernel moves in one transaction, and a client's turn while clients share a seat.
inline constexpr uint32_t CHUNK_SIZE = 24 * 1024;

constexpr KernelCommand make_batch_command(NocEndpoint batch_slot, uint32_t command_count) {
    return KernelCommand{
        .src_addr = batch_slot.local_addr,
        .dst_addr = 0,
        .size = static_cast<uint32_t>(command_count * sizeof(KernelCommand)),
        .src_noc_xy_addr = static_cast<uint16_t>(batch_slot.noc_xy_addr),
        .dst_noc_xy_addr = static_cast<uint16_t>(CMD_BATCH << CMD_KIND_SHIFT),
    };
}

// Host batch region, per client: one slot per queue entry, so a batch issued
// into queue index i owns slot i until it retires. A slot holds commands only.
inline constexpr size_t BATCH_SLOT_SIZE = BATCH_MAX_COMMANDS * sizeof(KernelCommand);
static_assert(BATCH_SLOT_SIZE % NOC_ALIGNMENT == 0, "batch slots are NOC read sources");
inline constexpr size_t BATCH_REGION_SIZE = CLIENT_QUEUE_CAPACITY * BATCH_SLOT_SIZE;

struct ServiceHeader {
    // Kernel, at boot; zero before. First, so it stays at one address across ABI versions.
    KernelBuildBlock build;
    uint32_t state;                 // ServiceState; kernel, and the host before boot
    uint32_t heartbeat;             // kernel: bumped on every slot scan, copied to ControlPage; frozen = not running
    uint32_t free_pull_trid_count;  // kernel: batch window pull TRIDs free, of PULL_TRIDS; written on every slot scan
    // Host, before boot: the seat's bank. The kernel reads a CMD_SINGLE source inside it with the GDDR DMA engine.
    uint64_t bank_size;
    uint16_t bank_noc_xy_addr[BANK_ENDPOINTS];
    // Host, before boot: bit N set keeps NIU N in NOC2AXI mode, as tt-metal's DRISC firmware leaves it
    // (metal_SocDescriptor::get_dram_endpoint_noc_mask). The kernel sets both NIUs to it at boot.
    uint8_t noc2axi_niu_mask;
    // Host, before boot: GDDR6 MC MPFE ports (1..3, mirrored on channels 4..7) managed by this seat, in MPFE slot order
    // (free, NoC1-endpoint, NoC0-endpoint tile). Only the free-tile seat gets non-zero ports (SYSIP-400 single-writer
    // rule); the NoC1-endpoint-tile seat gets {0, 0, 0}.
    uint8_t mpfe_ports[MPFE_NUM_PORTS];
    // Kernel: MPFE_STATUS_* per port [0..2] on the free-tile seat; zero on seats with mpfe_ports == {0, 0, 0}.
    uint32_t mpfe_status[MPFE_NUM_PORTS];
    // Kernel: the last CMD_STREAM it refused, as slot << STREAM_REFUSED_SLOT_SHIFT | StreamRefusal; 0 = none.
    uint32_t stream_refused;
};
static_assert(offsetof(ServiceHeader, bank_size) == 24);
static_assert(offsetof(ServiceHeader, noc2axi_niu_mask) == 38);
static_assert(offsetof(ServiceHeader, mpfe_ports) == 39);
static_assert(offsetof(ServiceHeader, mpfe_status) == 44);
static_assert(sizeof(ServiceHeader) <= NOC_ALIGNMENT);

// How Tensix cores pace the slot they drive. It takes copies and lists, and refuses a CMD_STREAM.
//
// The slot's commands run while `run` is positive. One issuer may write run as an absolute 1 or 0; issuers on several
// cores add 1 to start and -1 to stop with NoC atomics, so a stop that overtakes its start still balances.
// To stop: lower run, then raise holds, in that order. The kernel starts no more of the slot's reads or writes, lets
// those in flight finish, and publishes holds as ControlPage::holds_acked. From then until the next start it sends
// nothing for this client but control pages; other clients of the seat keep copying.
// Start again only once holds_acked has reached holds: a start before that puts the ack off to the next stop.
// To drop commands before a start: write discard, and raise run once it has landed. The start copies none of them.
struct DevicePacing {
    uint32_t enabled;               // host: nonzero for a device-paced slot
    int32_t run;                    // device: copies while positive
    uint32_t holds;                 // device: stops so far
    uint32_t discard;               // device: commands below this index are dropped, and count as completed.
                                    // A refused stream may instead stay until the detach.
    uint32_t noc0_write_vc_plus_1;  // host: 0 writes on the seat's NoC
};

// One client's slot. The host fills control_page, mpfe_weights, pacing and doorbell, then writes
// request = ATTACH|gen. The kernel attaches when request is an ATTACH whose
// gen differs from ack's and exit_mailbox holds no DETACH of that gen, applies
// any needed MPFE weight changes (on the bank's free-tile seat), and answers
// ack = request. A client leaving cleanly writes exit_mailbox = DETACH|gen; when
// its ExitWrite fd closes, on a clean exit or a crash, the KMD writes the same.
// The kernel then stops carving the client's commands, lets its started reads and
// CMD_LOCAL copies finish, issues none of its NoC writes not yet started,
// recomputes the effective MPFE weights, and answers ack = FREED|gen once every
// read and write it issued for the client, control-page publishes included, has
// completed. It issues nothing for the slot after FREED, so the client may then
// unpin its memory.
struct ClientSlot {
    alignas(NOC_ALIGNMENT) uint32_t request;  // host
    uint32_t exit_mailbox;                    // host on a clean detach; KMD when the client's ExitWrite fd closes
    uint32_t ack;                             // kernel
    uint32_t doorbell;                        // host: commands submitted
    NocEndpoint control_page;                 // host: {host IOVA, PCIe tile coord}
    uint32_t mpfe_weights;                    // host: pack_mpfe_weights() on the free-tile seat; 0 otherwise
    DevicePacing pacing;
    alignas(NOC_ALIGNMENT) KernelCommand command_queue[CLIENT_QUEUE_CAPACITY];
};
static_assert(offsetof(ClientSlot, control_page) == 16);
static_assert(offsetof(ClientSlot, mpfe_weights) == 32);
static_assert(offsetof(ClientSlot, command_queue) == NOC_ALIGNMENT);
static_assert(sizeof(ClientSlot) == 256);

// The command block is the host's bridge to the kernel, in L1.
struct L1CommandBlock {
    alignas(NOC_ALIGNMENT) ServiceHeader header;
    ClientSlot slots[MAX_CLIENTS];
};
static_assert(offsetof(L1CommandBlock, slots) == alignof(ClientSlot));

// Where the command block sits in tt-metal DRISC firmware's mailbox area. Empirically, a slot whose doorbell and queue
// sit below about L1 0x400 is slower to poll (cause unknown); this offset keeps every slot above that with margin.
inline constexpr uint32_t COMMAND_BLOCK_MAILBOX_OFFSET = 0x880;

// Absolute L1 addresses of the command block's fields. The block sits below the text the service's own firmware-style
// ELF loads at MEM_DRISC_FIRMWARE_BASE.
struct L1CommandBlockLayout {
    static constexpr uint32_t base_addr = MEM_DRISC_MAILBOX_BASE + COMMAND_BLOCK_MAILBOX_OFFSET;
    static constexpr uint32_t end_addr = base_addr + sizeof(L1CommandBlock);
    static constexpr uint32_t build_addr =
        base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, build);
    static constexpr uint32_t state_addr =
        base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, state);
    static constexpr uint32_t heartbeat_addr =
        base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, heartbeat);
    static constexpr uint32_t free_pull_trid_count_addr =
        base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, free_pull_trid_count);
    static constexpr uint32_t mpfe_status_addr(uint32_t idx) {
        return base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, mpfe_status) +
               idx * sizeof(uint32_t);
    }
    static constexpr uint32_t stream_refused_addr =
        base_addr + offsetof(L1CommandBlock, header) + offsetof(ServiceHeader, stream_refused);
    static constexpr uint32_t slot_addr(uint32_t slot) {
        return base_addr + offsetof(L1CommandBlock, slots) + slot * sizeof(ClientSlot);
    }
    static constexpr uint32_t request_addr(uint32_t slot) { return slot_addr(slot) + offsetof(ClientSlot, request); }
    static constexpr uint32_t exit_mailbox_addr(uint32_t slot) {
        return slot_addr(slot) + offsetof(ClientSlot, exit_mailbox);
    }
    static constexpr uint32_t ack_addr(uint32_t slot) { return slot_addr(slot) + offsetof(ClientSlot, ack); }
    static constexpr uint32_t doorbell_addr(uint32_t slot) { return slot_addr(slot) + offsetof(ClientSlot, doorbell); }
    static constexpr uint32_t control_page_addr(uint32_t slot) {
        return slot_addr(slot) + offsetof(ClientSlot, control_page);
    }
    static constexpr uint32_t mpfe_weights_addr(uint32_t slot) {
        return slot_addr(slot) + offsetof(ClientSlot, mpfe_weights);
    }
    static constexpr uint32_t pacing_addr(uint32_t slot) { return slot_addr(slot) + offsetof(ClientSlot, pacing); }
    static constexpr uint32_t command_queue_addr(uint32_t slot) {
        return slot_addr(slot) + offsetof(ClientSlot, command_queue);
    }
};

static_assert(L1CommandBlockLayout::base_addr % NOC_ALIGNMENT == 0);

// Kernel -> client channel, one per attached client: in host memory, or at the device address given by a client
// attached with a device control page (the X280's LIM). The kernel writes all the words together, so the client reads
// them from its own memory, not over PCIe.
struct ControlPage {
    // Commands completed (a batch counts once). A command counts when:
    // - CMD_SINGLE, CMD_BATCH: every write has acked, so its data is visible at the destination. A CMD_LOCAL entry:
    //   the DMA engine reports its writes complete.
    // - CMD_STREAM with blocks: every write has left the NIU and every credit atomic has acked. Each receiver's credit
    //   follows its data on the same static VC, so its data is visible.
    // - CMD_STREAM with no blocks: its credit atomics have acked. DRAIN: every receiver has acked all it was sent.
    //   WAIT_SIG: the signal word reached the wait value and its forward write was issued.
    // A detaching client's writes are dropped; its commands still count. So do commands below DevicePacing::discard.
    alignas(NOC_ALIGNMENT) uint32_t done_count;
    uint32_t heartbeat;    // ServiceHeader::heartbeat, at least every CONTROL_PAGE_HEARTBEAT_TICKS
    uint32_t holds_acked;  // DevicePacing::holds, once its writes have landed
    // Bytes of the slot's copies landed, in issue order; wraps. A lower bound between publishes, exact once
    // holds_acked has reached holds.
    uint32_t retired_bytes;
};
inline constexpr uint32_t CONTROL_PAGE_WORDS = 4;
static_assert(offsetof(ControlPage, retired_bytes) == (CONTROL_PAGE_WORDS - 1) * sizeof(uint32_t));
static_assert(sizeof(ControlPage) <= CONTROL_PAGE_SIZE);

// Kernel wall-clock ticks (AICLK cycles) between heartbeat publishes to the control pages: 6.2 ms at 1.35 GHz, 10.5 ms
// at 800 MHz.
inline constexpr uint64_t CONTROL_PAGE_HEARTBEAT_TICKS = 1ull << 23;

// A tick is one accept/progress pass of the kernel main loop, so a scan period in wall time varies with load; under
// full load it must stay far below ALIVE_PROBE_MS.
inline constexpr uint32_t SLOT_SCAN_TICK_INTERVAL = 256;  // kernel ticks per slot scan + heartbeat bump
inline constexpr uint32_t ALIVE_PROBE_MS = 20;            // host: a heartbeat still this long is not running
inline constexpr uint32_t ATTACH_TIMEOUT_MS = 2000;       // host waits this long for ack = ATTACH|gen
inline constexpr uint32_t DETACH_TIMEOUT_MS = 2000;       // host waits this long for ack = FREED|gen
inline constexpr uint32_t BOOT_TIMEOUT_MS = 10000;        // host waits this long for a launched kernel's ack
inline constexpr uint32_t PULL_TRIDS = 7;                 // NIU transaction IDs the kernel pulls batch lists with
static_assert(__builtin_popcount(SLOT_SCAN_TICK_INTERVAL) == 1, "the kernel checks this with a mask");
static_assert(ALIVE_PROBE_MS < ATTACH_TIMEOUT_MS);

}  // namespace tt::tt_metal::internal::drisc_service::abi
