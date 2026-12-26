// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRISC service kernel: copies data between NOC endpoints and within its GDDR bank on host request.

#include <cstddef>
#include <cstdint>

#include "bounce_arena.hpp"
#include "experimental/gddr_mc.h"
#include "hostdev/drisc_service/abi.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "internal/crt1.h"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "transaction.hpp"

// Each in-flight transaction uses its ring index as its NIU transaction ID. Control-page publishes get the last ID, and
// batch window pulls share the ones between, so none aliases a transaction's completion counter.
#ifdef LAB_NOWRITE  // lab: deliver only the first 64 B of a block, for timing the read side alone
#define LAB_WR(n) 64u
#else
#define LAB_WR(n) (n)
#endif
constexpr uint32_t PUBLISH_TRID = NOC_MAX_TRANSACTION_ID;
constexpr uint32_t PULL_TRIDS_MASK = ((1u << PUBLISH_TRID) - 1) & ~((1u << MAX_INFLIGHT_TRANSACTIONS) - 1);
static_assert(__builtin_popcount(PULL_TRIDS_MASK) == abi::PULL_TRIDS);

// Read by the host out of the ELF before boot (abi::BUILD_BLOCK_SECTION).
__attribute__((section(".drisc_service_build"), used)) const abi::KernelBuildBlock build_block = {
    .magic = abi::BUILD_BLOCK_MAGIC,
    .abi_version = abi::ABI_VERSION,
};

// The host writes this block in our L1; the kernel writes only the header and the acks.
volatile abi::L1CommandBlock* const command_block =
    reinterpret_cast<volatile abi::L1CommandBlock*>(abi::L1CommandBlockLayout::base_addr);

// Copy one command out of L1 the host or the NOC writes (queue entry or batch
// slot). A volatile struct doesn't bind to the implicit copy ctor, so go field
// by field (scalar reads).
abi::KernelCommand read_command(const volatile abi::KernelCommand& entry) {
    abi::KernelCommand cmd;
    cmd.src_addr = entry.src_addr;
    cmd.dst_addr = entry.dst_addr;
    cmd.size = entry.size;
    cmd.src_noc_xy_addr = entry.src_noc_xy_addr;
    cmd.dst_noc_xy_addr = entry.dst_noc_xy_addr;
    return cmd;
}

Transaction transactions[MAX_INFLIGHT_TRANSACTIONS];
alignas(16) uint16_t krow_scatter_xy[MAX_INFLIGHT_TRANSACTIONS][abi::STREAM_MAX_RECV];

// The seat's bank, from the header the host wrote before boot.
uint64_t bank_size;
uint16_t bank_noc_xy_addr[abi::BANK_ENDPOINTS];
// True when NIU0 is in stream mode (always true on NOC0 seats and on NOC1 free_core seats).
bool niu0_stream_enabled;

// The GDDR DMA engine can read `bytes` at `src`: inside the seat's bank, in 16 B units. SeatClient::validate() mirrors
// this.
__attribute__((noinline, optimize("Os"))) bool dma_readable(const abi::NocEndpoint& src, uint32_t bytes) {
    if ((bytes & (abi::LOCAL_SIZE_ALIGN - 1)) != 0 || bytes > bank_size || src.local_addr > bank_size - bytes) {
        return false;
    }
    for (const uint16_t xy : bank_noc_xy_addr) {
        if (src.noc_xy_addr == xy) {
            return true;
        }
    }
    return false;
}

// The kernel's view of one client slot. ATTACHED: carve its commands and
// publish its done_count. DETACHING: the client left; stop carving, issue none
// of its NoC writes not yet started, and free the slot once none is in flight.
enum SlotState : uint8_t {
    SLOT_IDLE,
    SLOT_ATTACHED,
    SLOT_DETACHING,
};

// Carve cursor: the client's command being chopped into transactions — a queue command, or one entry of a CMD_BATCH's
// list. A command occupies the cursor until its last transaction is emitted; a CMD_BATCH occupies its queue entry until
// its list's last transaction is emitted.
enum CarveState : uint8_t {
    CARVE_IDLE,         // no command; the next one comes from the client's queue
    CARVE_SINGLE,       // cmd is a queue command
    CARVE_BATCH_ENTRY,  // cmd is an entry of the batch list
    CARVE_BATCH_NEXT,   // between entries; the next one may still be on its way into the window
    CARVE_STREAM_NEXT,  // CMD_STREAM: scan receiver ACK credits in L1 for next ready transfer
};

enum PipeSubState : uint8_t {
    PIPE_SUB_RUN = 0,
    PIPE_SUB_RESIZE = 1,
    PIPE_SUB_DRAIN = 2,
    PIPE_SUB_WAIT_SIG = 3,
};

// Single-point turn accounting contract: every accept_* helper returns what happened and updates `turn` by
// emitted bytes only; accept_transactions() is the sole owner of `turn_bytes`.
enum AcceptOutcome : uint8_t {
    ACCEPT_STALL_PIPE = 0,    // ring full / dma_cap / bounce_arena full / NIU busy
    ACCEPT_STALL_CREDIT = 1,  // receiver credit / control wait / batch pull stall
    ACCEPT_TURN_END = 2,      // shared turn byte budget reached
    ACCEPT_CMD_DONE = 3,      // command finished (carve.state == CARVE_IDLE)
};

struct alignas(256) StreamState {
    abi::StreamDesc desc;
    uint32_t ack_base;
    uint32_t target_seq;
    uint8_t stream_mode;  // 1 = MoE scatter, 2 = PrefetcherPipe
    bool all_issued;
    uint8_t stream_noc;    // NIU index for CMD_STREAM posted writes & SENT atomics (0 on noc0; 0 or 1 on noc1)
    uint8_t dma_read_cap;  // 1..4 in load_stream_desc() (0 in desc -> auto for Pipe, 4 for MoE)
    union {
        struct {
            uint32_t loads_addr;
            uint32_t expert_stride;
            uint32_t region_stride;
            uint32_t ring_end;  // Exclusive, zero for region-addressed loads.
            uint32_t cur_src;
            uint32_t cur_dst;
            uint32_t first_off;
            uint32_t c;
            uint16_t l;
            uint16_t ce;
            uint8_t first;
            uint8_t fan;
        } moe;
        struct {
            uint32_t ring_units;
            uint32_t usable_bytes;
            uint32_t blk_units;
            uint32_t gap_units;
            uint32_t local_sent_base;
            uint32_t remote_sent_base;
            uint32_t krow_row_bytes;
            uint32_t dram_pos[abi::STREAM_MAX_RECV];
            uint32_t sent_units[abi::STREAM_MAX_RECV];
            uint32_t wr_off[abi::STREAM_MAX_RECV];
            uint16_t blocks_done[abi::STREAM_MAX_RECV];
            uint16_t cur_blk[abi::STREAM_MAX_RECV];
            uint16_t blk_off_16[abi::STREAM_MAX_RECV];
            uint8_t next_r;
            uint8_t done_recv;
            uint8_t flags;
            uint8_t sub_state;
        } pipe;
    };
};
static_assert(sizeof(StreamState) == 256, "StreamState must be power-of-two sized for shift indexing");

struct CarveCursor {
    abi::KernelCommand cmd{};
    uint32_t off = 0;  // bytes of cmd emitted so far
    abi::NocEndpoint batch_list{};
    CarveState state = CARVE_IDLE;
    uint8_t batch_count = 0;    // entries in the list
    uint8_t batch_next = 0;     // next entry to load into cmd
    uint8_t halves_landed = 0;  // window halves of the list pulled into L1
    uint8_t pull_trid = 0;      // TRID of the next half's pull in flight; 0 = none
};

struct alignas(128) Client {
    abi::NocEndpoint control_page{};
    uint32_t gen = 0;
    uint32_t accepted = 0;   // commands fully carved
    uint32_t completed = 0;  // commands retired
    uint32_t inflight = 0;   // transactions not yet retired
    SlotState state = SLOT_IDLE;
    uint8_t mpfe_weight[abi::MPFE_NUM_PORTS] = {};
    CarveCursor carve;
};
static_assert(sizeof(Client) == 128, "Client must be power-of-two sized for shift indexing");
static_assert(abi::MAX_CLIENTS <= 32, "retire_transactions tracks clients in a 32-bit mask");
static_assert(is_power_of_2(abi::MAX_CLIENTS));
static_assert(abi::BATCH_MAX_COMMANDS <= 255, "CarveCursor counts list entries in a byte");
Client clients[abi::MAX_CLIENTS];
StreamState streams[abi::MAX_CLIENTS];

// Batch window pull TRIDs not in use, one bit per TRID.
uint32_t free_pull_trids = PULL_TRIDS_MASK;

// Writes issued as of the last publish; scratch may be reused once that many have left L1. Set after noc_boot:
// the NIU's sent counter survives RISC reset, so 0 is not a safe start.
uint32_t scratch_watermark;
// Writes the client's done_count and the heartbeat to its control page. Relies on acked host writes being visible
// before this one.
__attribute__((noinline, optimize("Os"))) void publish_control_page(const Client& client) {
    while (!noc_nonposted_writes_sent_since(noc_index, scratch_watermark));
    volatile uint32_t* scratch = reinterpret_cast<volatile uint32_t*>(l1::SCRATCH);
    scratch[0] = client.completed;
    scratch[1] = command_block->header.heartbeat;
    // L1 and the NoC registers are separate memory regions, so the stores could land after the NIU reads them. The
    // read-back returns once they are in L1, and the fence holds the NoC write until it has.
    (void)scratch[1];
    asm volatile("fence" ::: "memory");
    while (!noc_try_write_packet_with_trid(
        l1::SCRATCH,
        client.control_page.at_offset(offsetof(abi::ControlPage, done_count)),
        2 * sizeof(uint32_t),
        PUBLISH_TRID));
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
}
// Wall clock at the last heartbeat publish to every attached client.
uint64_t heartbeat_published_at;
// A bit per client slot in SLOT_ATTACHED, active (non-idle) slots, and the round-robin start of the next pick.
uint32_t attached_mask;
uint32_t active_mask;
uint32_t next_slot;
constexpr uint32_t ALL_SLOTS_MASK = (1u << abi::MAX_CLIENTS) - 1;

// DMA requests issued and not yet retired, per stream.
struct DmaInFlight {
    uint32_t reads = 0;
    uint32_t writes = 0;
    bool read_started = false;
};

uint32_t window_entry_addr(uint32_t slot, uint32_t entry) {
    const uint32_t e = entry & (2 * l1::WINDOW_HALF_COMMANDS - 1);
    return l1::BATCH_WINDOWS_START + ((slot << 8) + (slot << 7)) + ((e << 4) + (e << 3));
}

// Retires the cursor's window pull once it lands, then pulls the list's next half once the window half it lands in has
// been fully loaded. At most one pull per client is in flight.
__attribute__((noinline, optimize("Os"))) void pump_window(CarveCursor& carve, uint32_t slot) {
    if (carve.pull_trid != 0) {
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, carve.pull_trid)) {
            return;
        }
        free_pull_trids |= 1u << carve.pull_trid;
        carve.pull_trid = 0;
        ++carve.halves_landed;
    }
    const uint32_t first = carve.halves_landed * l1::WINDOW_HALF_COMMANDS;
    if (first >= carve.batch_count || first > carve.batch_next + l1::WINDOW_HALF_COMMANDS || free_pull_trids == 0) {
        return;
    }
    const uint32_t entries =
        carve.batch_count - first < l1::WINDOW_HALF_COMMANDS ? carve.batch_count - first : l1::WINDOW_HALF_COMMANDS;
    carve.pull_trid = __builtin_ctz(free_pull_trids);
    free_pull_trids &= free_pull_trids - 1;
    noc_async_read_with_trid(
        window_entry_addr(slot, first),
        carve.batch_list.at_offset((first << 4) + (first << 3)),
        (entries << 4) + (entries << 3),
        carve.pull_trid);
}

// Auto DMA read-depth cap (when caller leaves dma_read_cap == 0):
// BH GDDR6 1-bank probe hits peak (63.8 GB/s) at ~24 KB in flight and saturates by cap=4; keep >= 2 arena
// slots free for in-flight NoC writes when >= 4 slots fit, 1 free slot for 3-slot chunks, and allow cap=2 on
// 2-slot sole KRowMajor chunks so DMA i+1 overlaps with chunk i's NIU scatter drain.
__attribute__((noinline, optimize("Os"))) static uint8_t compute_auto_dma_cap(
    uint32_t eff_chunk, bool allow_2slot_cap2) {
    if (eff_chunk == 0u) {
        return 4u;
    }
    const uint32_t aligned = align_power_of_2(eff_chunk, DRAM_ALIGNMENT);
    uint32_t slots = 0u;
    for (uint32_t rem = l1::BOUNCE_BUFFER_SIZE; rem >= aligned && slots < 8u; rem -= aligned) {
        ++slots;
    }
    uint32_t hi;
    if (slots >= 4u) {
        hi = slots - 2u;
    } else if (slots == 2u && allow_2slot_cap2) {
        hi = 2u;
    } else {
        hi = (slots > 1u) ? (slots - 1u) : 1u;
    }
    if (hi > 4u) {
        hi = 4u;
    }
    const uint32_t need = (24576u + eff_chunk - 1u) / eff_chunk;
    uint32_t cap = (need > 2u) ? need : 2u;
    if (cap > hi) {
        cap = hi;
    }
    return static_cast<uint8_t>(cap);
}

__attribute__((noinline, optimize("Os"))) static void compute_krow_plan(
    uint32_t cap,
    uint32_t row_bytes,
    uint32_t rows_per_block,
    uint32_t rbytes,
    uint32_t num_recv,
    uint16_t& out_rpc_rows,
    uint16_t& out_rpc_recv,
    uint32_t& out_eff_chunk,
    uint16_t& out_boff_step) {
    uint32_t rpc_rows = 1u;
    uint32_t rpc_recv = num_recv;
    uint32_t eff_chunk;
    if (row_bytes <= cap) {
        rpc_rows = cap / row_bytes;
        if (rpc_rows > rows_per_block) {
            rpc_rows = rows_per_block;
        }
        if (rpc_rows > 255u) {
            rpc_rows = 255u;
        }
        eff_chunk = rpc_rows * row_bytes;
    } else {
        uint32_t max_rpc = cap / rbytes;
        if (max_rpc > num_recv) {
            max_rpc = num_recv;
        }
        const uint32_t num_groups = (num_recv + max_rpc - 1u) / max_rpc;
        rpc_recv = (num_recv + num_groups - 1u) / num_groups;
        eff_chunk = rpc_recv * rbytes;
    }
    out_rpc_rows = static_cast<uint16_t>(rpc_rows);
    out_rpc_recv = static_cast<uint16_t>(rpc_recv);
    out_eff_chunk = eff_chunk;
    out_boff_step = static_cast<uint16_t>(rpc_rows * rbytes);
}

__attribute__((noinline, optimize("Os"))) void load_stream_desc(
    StreamState& st, uint32_t slot, uint32_t desc_addr, uint32_t init_seq) {
    const volatile abi::StreamDesc* src =
        reinterpret_cast<const volatile abi::StreamDesc*>(desc_addr != 0u ? desc_addr : l1::stream_desc_addr(slot, 0));
    st.desc.dram_src_base = src->dram_src_base;
    st.desc.dram_recv_stride = src->dram_recv_stride;
    st.desc.dram_layer_blocks = src->dram_layer_blocks;
    st.desc.recv_l1_base = src->recv_l1_base;
    st.desc.recv_sent_l1_addr = src->recv_sent_l1_addr;
    st.desc.block_bytes = src->block_bytes;
    st.desc.window_blocks = src->window_blocks;
    st.desc.total_blocks = src->total_blocks;
    st.desc.num_receivers = src->num_receivers;
    st.desc.max_coalesce = src->max_coalesce;
    st.desc.per_e = src->per_e;
    st.desc.n_load = src->n_load;
    st.desc.scatter_fan = src->scatter_fan;
    st.desc.pipe_flags = src->pipe_flags;
    st.desc.stream_opts = src->stream_opts;
    st.desc.dma_read_cap = src->dma_read_cap;
    const uint32_t raw_cap = st.desc.dma_read_cap;
    st.dma_read_cap = static_cast<uint8_t>((raw_cap == 0u || raw_cap > 4u) ? 4u : raw_cap);
    st.all_issued = false;
    if constexpr (noc_index == 0) {
        st.stream_noc = 0u;
    } else {
        st.stream_noc = ((st.desc.stream_opts & abi::STREAM_OPT_NOC0) != 0u && niu0_stream_enabled) ? 0u : noc_index;
    }

    if (st.desc.pipe_flags != 0u) {
        st.stream_mode = 2u;
        st.pipe.flags = st.desc.pipe_flags;
        if (st.pipe.flags & abi::STREAM_PIPE_WAIT_SIG) {
            st.pipe.sub_state = PIPE_SUB_WAIT_SIG;
            return;
        }
        const uint32_t cfg_addr = st.desc.dram_layer_blocks;
        const volatile uint32_t* cfg = reinterpret_cast<const volatile uint32_t*>(cfg_addr);
        const uint32_t num_recv = cfg[REMOTE_DFB_CFG_NUM_RECEIVERS];
        const uint32_t ring_base = cfg[REMOTE_DFB_CFG_FIFO_START];
        const uint32_t ring_bytes = cfg[REMOTE_DFB_CFG_FIFO_SIZE];
        const uint32_t applied_entry = cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE];
        const uint32_t noc_xy_ptr = cfg_addr + cfg[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET];
        const uint32_t local_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET];
        st.ack_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET];
        st.pipe.local_sent_base = local_sent_base;
        st.pipe.remote_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET];
        st.desc.num_receivers = static_cast<uint16_t>(num_recv);
        st.desc.recv_l1_base = ring_base;
        st.desc.window_blocks = ring_bytes;
        if (st.pipe.flags & abi::STREAM_PIPE_DRAIN) {
            st.pipe.sub_state = PIPE_SUB_DRAIN;
            return;
        }
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t gap_bytes = ring_bytes % blk;
        st.pipe.usable_bytes = ring_bytes - gap_bytes;
        st.pipe.ring_units = ring_bytes >> 4;
        st.pipe.blk_units = blk >> 4;
        st.pipe.gap_units = gap_bytes >> 4;
        st.pipe.krow_row_bytes = st.desc.recv_sent_l1_addr;
        const bool is_krow = (st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u;
        const bool is_streaming = (st.pipe.flags & abi::STREAM_PIPE_STREAMING) != 0u;

        const volatile uint32_t* xy_ptr = reinterpret_cast<const volatile uint32_t*>(noc_xy_ptr);
        uint32_t dslab = static_cast<uint32_t>(st.desc.dram_src_base);
        const uint32_t rstep = is_krow ? st.pipe.krow_row_bytes : st.desc.dram_recv_stride;
        for (uint32_t r = 0; r < num_recv; ++r) {
            const uint32_t rx = xy_ptr[2u * r];
            const uint32_t ry = xy_ptr[2u * r + 1u];
            st.desc.recv_noc_xy[r] = static_cast<uint16_t>((ry << 6) | rx);
            const volatile uint32_t* sslot = reinterpret_cast<const volatile uint32_t*>(local_sent_base + (r << 4));
            st.pipe.sent_units[r] = sslot[0];
            st.pipe.wr_off[r] = sslot[1];
            st.pipe.blocks_done[r] = 0u;
            st.pipe.blk_off_16[r] = 0u;
            const uint16_t cb = is_streaming ? src->recv_noc_xy[r] : 0u;
            st.pipe.cur_blk[r] = cb;
            st.pipe.dram_pos[r] = (cb != 0u) ? (dslab + cb * blk) : dslab;
            dslab += rstep;
        }

        uint32_t mc = 1u;
        uint32_t eff_chunk = 0u;
        bool krow_contig = false;
        if (is_krow) {
            st.pipe.cur_blk[6] = 0u;
            const uint32_t rbytes = st.pipe.krow_row_bytes;
            if (!is_streaming && num_recv >= 1u && rbytes > 0u && rbytes <= NOC_MAX_BURST_SIZE && blk >= rbytes) {
                const uint32_t rows_per_block = blk / rbytes;
                const uint32_t blk_rem = blk % rbytes;
                const uint32_t row_bytes = st.desc.dram_recv_stride;
                bool same_wr = true;
                for (uint32_t r = 1u; r < num_recv; ++r) {
                    if (st.pipe.wr_off[r] != st.pipe.wr_off[0]) {
                        same_wr = false;
                        break;
                    }
                }
                if (blk_rem == 0u && rows_per_block > 0u && rows_per_block <= 0xFFFFu &&
                    row_bytes == num_recv * rbytes && same_wr) {
                    krow_contig = true;
                    st.stream_mode = 3u;
                    // Precompute sole (48 KB) and shared (24 KB) chunk plans into unused per-receiver pipe fields.
                    compute_krow_plan(
                        l1::BOUNCE_BUFFER_SIZE / 2u,
                        row_bytes,
                        rows_per_block,
                        rbytes,
                        num_recv,
                        st.pipe.blocks_done[0],
                        st.pipe.blocks_done[1],
                        st.pipe.dram_pos[6],
                        st.pipe.blk_off_16[0]);
                    compute_krow_plan(
                        abi::CHUNK_SIZE,
                        row_bytes,
                        rows_per_block,
                        rbytes,
                        num_recv,
                        st.pipe.blocks_done[3],
                        st.pipe.blocks_done[4],
                        st.pipe.dram_pos[7],
                        st.pipe.blk_off_16[1]);
                    const uint8_t sole_cap =
                        (raw_cap == 0u) ? compute_auto_dma_cap(st.pipe.dram_pos[6], true) : st.dma_read_cap;
                    const uint8_t shared_cap =
                        (raw_cap == 0u) ? compute_auto_dma_cap(st.pipe.dram_pos[7], false) : st.dma_read_cap;
                    st.pipe.blocks_done[2] = sole_cap;
                    st.pipe.blocks_done[5] = shared_cap;
                    // Start active plan on sole (48 KB); accept_pipe_krow switches to shared at
                    // cur_row==0&&cur_recv==0.
                    st.pipe.cur_blk[0] = static_cast<uint16_t>(rows_per_block);
                    st.pipe.cur_blk[1] = st.pipe.blocks_done[0];
                    st.pipe.cur_blk[2] = st.pipe.blocks_done[1];
                    st.pipe.cur_blk[3] = 0u;  // cur_block
                    st.pipe.cur_blk[4] = 0u;  // cur_row
                    st.pipe.cur_blk[5] = 0u;  // cur_recv
                    st.pipe.cur_blk[6] = 1u;  // krow_contig enabled
                    st.pipe.cur_blk[7] = 0u;  // active plan: 0 = sole (48 KB), 1 = shared (24 KB)
                    st.pipe.dram_pos[0] = static_cast<uint32_t>(st.desc.dram_src_base);
                    st.pipe.dram_pos[1] = st.pipe.dram_pos[6];
                    st.pipe.dram_pos[2] = st.pipe.blk_off_16[0];
                    st.pipe.dram_pos[3] = 0u;  // cur_boff inside current K-block slot (bytes)
                    st.pipe.dram_pos[4] = 0u;  // cached min_free_u watermark across all receivers
                    st.pipe.dram_pos[5] = 0u;  // cumulative KRowMajor credit units reserved across all receivers
                    st.dma_read_cap = sole_cap;
                    eff_chunk = st.pipe.dram_pos[6];
                }
            }
        }
        constexpr uint32_t pipe_max_chunk = l1::BOUNCE_BUFFER_SIZE / 3u;
        if (!is_krow && blk <= pipe_max_chunk) {
            mc = 0u;
            for (uint32_t rem = pipe_max_chunk; rem >= blk; rem -= blk) {
                ++mc;
            }
            if (st.desc.max_coalesce != 0u && mc > st.desc.max_coalesce) {
                mc = st.desc.max_coalesce;
            }
            if (mc == 0u) {
                mc = 1u;
            }
            const uint32_t cap_blocks =
                (st.desc.total_blocks > 0u && st.desc.total_blocks < mc) ? st.desc.total_blocks : mc;
            eff_chunk = cap_blocks * blk;
        } else if (!krow_contig) {
            const uint32_t unit = is_krow ? st.pipe.krow_row_bytes : blk;
            if (unit <= abi::CHUNK_SIZE) {
                eff_chunk = unit;
            } else {
                const uint32_t n_sub = (unit + abi::CHUNK_SIZE - 1u) / abi::CHUNK_SIZE;
                eff_chunk = (unit + n_sub - 1u) / n_sub;
            }
        }
        st.desc.max_coalesce = static_cast<uint16_t>(mc);
        if (!krow_contig && raw_cap == 0u && eff_chunk > 0u) {
            st.dma_read_cap = compute_auto_dma_cap(eff_chunk, false);
        }
        st.pipe.next_r = 0u;
        st.pipe.done_recv = 0u;
        st.pipe.sub_state = (applied_entry == blk) ? PIPE_SUB_RUN : PIPE_SUB_RESIZE;
        return;
    }

    for (uint32_t r = 0; r < st.desc.num_receivers; ++r) {
        st.desc.recv_noc_xy[r] = src->recv_noc_xy[r];
    }
    st.ack_base = l1::stream_ack_addr(slot, 0);
    st.target_seq = init_seq + st.desc.total_blocks;

    // MoE load-list + contiguous scatter mode (n_load > 0).
    st.stream_mode = 1u;
    uint32_t fan = st.desc.scatter_fan;
    if (fan == 0u) {
        const uint32_t blk = st.desc.block_bytes;
        if (blk > 0u && blk <= abi::CHUNK_SIZE) {
            for (uint32_t rem = abi::CHUNK_SIZE; rem >= blk && fan < 4u; rem -= blk) {
                ++fan;
            }
        }
        if (fan == 0u) {
            fan = 1u;
        }
    }
    if (fan > 4u) {
        fan = 4u;
    }
    if (fan > st.desc.num_receivers) {
        fan = st.desc.num_receivers;
    }
    st.moe.fan = static_cast<uint8_t>(fan);
    st.moe.loads_addr = st.desc.dram_layer_blocks != 0u ? st.desc.dram_layer_blocks : l1::stream_loads_addr(slot);
    st.moe.expert_stride = st.desc.per_e * st.desc.dram_recv_stride;
    st.moe.region_stride = st.desc.per_e * st.desc.block_bytes;
    st.moe.l = 0u;
    st.moe.ce = 0u;
    st.moe.first = 0u;
    st.moe.first_off = 0u;
    st.moe.c = init_seq;
    const uint32_t lw = *reinterpret_cast<const volatile uint32_t*>(st.moe.loads_addr);
    st.moe.cur_src = (lw & 0xFFu) * st.moe.expert_stride;
    const bool ring = (st.desc.stream_opts & abi::STREAM_OPT_MOE_RING) != 0;
    st.moe.ring_end = ring ? st.desc.recv_l1_base + st.desc.max_coalesce * st.desc.block_bytes : 0u;
    st.moe.cur_dst = st.desc.recv_l1_base + (ring ? 0u : ((lw >> 8) & 0xFFu) * st.moe.region_stride);
}

// Shared KRowMajor all-receiver credit watermark refresh (only scans all receivers when cached min_free_u runs dry).
__attribute__((noinline, optimize("Os"))) bool krow_refresh_space(StreamState& st, uint32_t need_u) {
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t sent_delta = st.pipe.dram_pos[5];
    uint32_t min_avail = ring_u;
    for (uint32_t r = 0u; r < nrecv; ++r) {
        const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
        const uint32_t out_u = (st.pipe.sent_units[r] + sent_delta) - acked;
        const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
        if (avail_u < min_avail) {
            min_avail = avail_u;
        }
    }
    st.pipe.dram_pos[4] = min_avail;
    return min_avail >= need_u;
}

__attribute__((noinline, optimize("Os"))) bool pipe_carve_ready(uint32_t slot) {
    const Client& client = clients[slot];
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return false;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.desc.recv_sent_l1_addr);
        return static_cast<int32_t>(cur - st.desc.block_bytes) >= 0;
    }
    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            return false;
        }
        for (uint32_t r = 0; r < nrecv; ++r) {
            const uint32_t sent = *reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
            if (acked != sent) {
                return false;
            }
        }
        return true;
    }
    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        return client.inflight == 0u;
    }
    const uint32_t total = st.desc.total_blocks;
    if (total == 0u) {
        return client.inflight == 0u;
    }
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t blk = st.desc.block_bytes;
    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t usable = st.pipe.usable_bytes;
    if (st.stream_mode == 3u) {
        if (st.pipe.cur_blk[3] >= total) {
            return false;
        }
        if (st.pipe.cur_blk[4] != 0u || st.pipe.cur_blk[5] != 0u) {
            return true;
        }
        const uint32_t need_u = blk_u + ((st.pipe.wr_off[0] + blk == usable) ? gap_u : 0u);
        return (st.pipe.dram_pos[4] >= need_u) || krow_refresh_space(st, need_u);
    }
    uint32_t r = st.pipe.next_r;
    for (uint32_t tries = 0; tries < nrecv; ++tries) {
        if (st.pipe.blocks_done[r] < total) {
            if (st.pipe.blk_off_16[r] != 0u) {
                st.pipe.next_r = static_cast<uint8_t>(r);
                return true;
            }
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
            const uint32_t out_u = st.pipe.sent_units[r] - acked;
            const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
            const uint32_t need_u = blk_u + ((st.pipe.wr_off[r] + blk == usable) ? gap_u : 0u);
            if (avail_u >= need_u) {
                st.pipe.next_r = static_cast<uint8_t>(r);
                return true;
            }
        }
        r = (r + 1u == nrecv) ? 0u : (r + 1u);
    }
    return false;
}

// True once the client's cursor holds a command with bytes left to emit. Loads the client's next queue command or
// batch entry into the cursor, and keeps its batch window pulled ahead.
__attribute__((noinline)) bool carve_ready(uint32_t slot) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    if (carve.state == CARVE_IDLE) {
        if (command_block->slots[slot].doorbell == client.accepted) {
            return false;
        }
        carve.cmd =
            read_command(command_block->slots[slot].command_queue[client.accepted & (abi::CLIENT_QUEUE_CAPACITY - 1)]);
        carve.off = 0;
        const abi::CommandKind kind = abi::command_kind(carve.cmd);
        if (kind == abi::CMD_STREAM) {
            load_stream_desc(
                streams[slot],
                slot,
                static_cast<uint32_t>(carve.cmd.src_addr),
                static_cast<uint32_t>(carve.cmd.dst_addr));
            carve.state = CARVE_STREAM_NEXT;
        } else if (kind != abi::CMD_BATCH) {
            carve.state = CARVE_SINGLE;
            return true;
        } else {
            carve.batch_list = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr};
            carve.batch_count = carve.cmd.size / sizeof(abi::KernelCommand);
            carve.batch_next = 0;
            carve.halves_landed = 0;
            carve.state = CARVE_BATCH_NEXT;
        }
    }
    if (carve.state == CARVE_STREAM_NEXT) {
        StreamState& st = streams[slot];
        if (st.stream_mode >= 2u) {
            return pipe_carve_ready(slot);
        }
        const uint32_t nrecv = st.desc.num_receivers;
        const uint32_t ack_base = st.ack_base;
        const uint32_t window = st.desc.window_blocks;
        const uint32_t first = st.moe.first;
        const uint32_t fan = st.moe.fan;
        const uint32_t count = (nrecv - first < fan) ? (nrecv - first) : fan;
        const uint32_t c = st.moe.c;
        if (window == 0u) {
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t granted = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
                if (static_cast<int32_t>(granted - c) <= 0) {
                    return false;
                }
            }
        } else {
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
                if (c - acked >= window) {
                    return false;
                }
            }
        }
        return true;
    }
    if (carve.state != CARVE_BATCH_NEXT) {
        return true;
    }
    if ((carve.batch_next & (l1::WINDOW_HALF_COMMANDS - 1)) == 0) {
        pump_window(carve, slot);
    }
    if (carve.batch_next >= carve.halves_landed * l1::WINDOW_HALF_COMMANDS) {
        return false;
    }
    carve.cmd =
        read_command(*reinterpret_cast<const volatile abi::KernelCommand*>(window_entry_addr(slot, carve.batch_next)));
    ++carve.batch_next;
    carve.off = 0;
    carve.state = CARVE_BATCH_ENTRY;
    return true;
}

// Round-robin over the active clients: the first from next_slot whose cursor has bytes to emit. Turns average
// CHUNK_SIZE bytes (see turn_bytes), so clients share the seat equally by bytes.
FORCE_INLINE bool pick_client(uint32_t& slot) {
    const uint32_t start = next_slot;
    const uint32_t mask = active_mask;
    uint32_t pending = (mask >> start | mask << (abi::MAX_CLIENTS - start)) & ALL_SLOTS_MASK;
    for (; pending != 0; pending &= pending - 1) {
        slot = (start + __builtin_ctz(pending)) & (abi::MAX_CLIENTS - 1);
        if (carve_ready(slot)) {
            return true;
        }
        if (clients[slot].carve.state == CARVE_IDLE) {
            active_mask &= ~(1u << slot);
        }
    }
    return false;
}

// The picked client keeps the seat until it has carved CHUNK_SIZE bytes or has nothing to carve, so a run of small
// commands is picked once per chunk, like one large command. While another client is attached, a piece is cut to what
// is left of the turn, rounded down to DRAM_ALIGNMENT so pieces stay aligned: every turn carves CHUNK_SIZE to within
// one alignment unit, and clients share the seat equally by bytes whatever their command sizes. A client alone takes
// whole chunks.
// turn_bytes = CHUNK_SIZE: no client holds the seat.
uint32_t turn_slot;
uint32_t turn_bytes = abi::CHUNK_SIZE;

// Fill the freshly claimed transaction and start its read leg. trid == ring index.
FORCE_INLINE void start_transaction(
    Transaction& t,
    uint32_t trid,
    uint32_t slot,
    uint32_t payload_bytes,
    const BounceArena::Allocation& extent,
    DmaInFlight& dma) {
    const CarveCursor& carve = clients[slot].carve;
    const abi::NocEndpoint src = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr}.at_offset(carve.off);
    t.dst = abi::NocEndpoint{carve.cmd.dst_addr, carve.cmd.dst_noc_xy_addr}.at_offset(carve.off);
    t.l1_addr = extent.addr;
    t.payload_bytes = payload_bytes;
    t.alloc_bytes = extent.alloc_bytes;
    // Last of the queue command: a single command's last transaction, or the
    // last transaction of a batch list's last command.
    t.last_of_cmd = carve.off + payload_bytes == carve.cmd.size &&
                    (carve.state == CARVE_SINGLE || carve.batch_next == carve.batch_count);
    t.client_slot = static_cast<uint8_t>(slot);
    t.stream_recv = 0xFFu;
    t.stream_blocks = 0u;
    t.stream_fan = 0u;
    t.scatter_idx = 0u;
    t.krow_rows = 0u;
    t.krow_row_idx = 0u;
    const bool local = abi::command_kind(carve.cmd) == abi::CMD_LOCAL;
    t.dma_read_pending = local || dma_readable(src, payload_bytes);
    t.noc_read_pending = !t.dma_read_pending;
    t.dma_write = local;
    if (t.dma_read_pending) {
        if (dma.reads < 4) {
            experimental::dma_async_read<false>(dma_read_stream, src.local_addr, t.l1_addr, payload_bytes);
        } else {
            experimental::dma_async_read<true>(dma_read_stream, src.local_addr, t.l1_addr, payload_bytes);
        }
        dma.read_started = true;
        ++dma.reads;
    } else {
        noc_async_read_with_trid(t.l1_addr, src, payload_bytes, trid);
    }
}

// MoE load-list + contiguous scatter accept loop (kept out-of-line so main()'s TP/copy hot path has zero extra spills).
__attribute__((noinline)) AcceptOutcome accept_moe_stream(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t window = st.desc.window_blocks;
    const uint32_t blk_bytes = st.desc.block_bytes;
    const uint32_t ack_base = st.ack_base;
    const uint32_t fan = st.moe.fan;
    const uint32_t dma_cap = st.dma_read_cap;
    while (!txn_ring.full()) {
        if (dma.reads >= dma_cap) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t first = st.moe.first;
        const uint32_t count = (nrecv - first < fan) ? (nrecv - first) : fan;
        uint32_t bytes;
        if (count == 1u) {
            bytes = blk_bytes;
        } else if (count == 2u) {
            bytes = blk_bytes << 1;
        } else if (count == 3u) {
            bytes = (blk_bytes << 1) + blk_bytes;
        } else {
            bytes = blk_bytes << 2;
        }
        if (!bounce_arena.can_fit(bytes)) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t c = st.moe.c;
        bool ok = true;
        if (window == 0u) {
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t granted = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
                if (static_cast<int32_t>(granted - c) <= 0) {
                    ok = false;
                    break;
                }
            }
        } else {
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
                if (c - acked >= window) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            return ACCEPT_STALL_CREDIT;
        }
        if (shared && turn > 0 && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        const uint64_t src_addr = st.desc.dram_src_base + st.moe.cur_src + st.moe.first_off;
        const uint32_t dst_addr = st.moe.cur_dst;

        bool last = false;
        const uint32_t next_first = first + count;
        if (next_first < nrecv) {
            st.moe.first = static_cast<uint8_t>(next_first);
            st.moe.first_off += bytes;
        } else {
            st.moe.first = 0u;
            st.moe.first_off = 0u;
            // Advance once after the last scatter group, even across expert boundaries.
            // c includes the previous calls' init_seq, while each new ring starts at zero.
            st.moe.c = c + 1u;
            const uint32_t next_dst = st.moe.cur_dst + blk_bytes;
            st.moe.cur_dst = next_dst == st.moe.ring_end ? st.desc.recv_l1_base : next_dst;
            const uint32_t next_ce = st.moe.ce + 1u;
            if (next_ce < st.desc.per_e) {
                st.moe.ce = static_cast<uint16_t>(next_ce);
                st.moe.cur_src += st.desc.dram_recv_stride;
            } else {
                st.moe.ce = 0u;
                const uint32_t next_l = st.moe.l + 1u;
                if (next_l < st.desc.n_load) {
                    st.moe.l = static_cast<uint16_t>(next_l);
                    const bool packed = (st.desc.stream_opts & abi::STREAM_OPT_MOE_PACKED) != 0;
                    const uint32_t word = packed ? next_l / 2u : next_l;
                    const auto* loads = reinterpret_cast<const volatile uint32_t*>(st.moe.loads_addr);
                    const uint32_t lw = loads[word] >> (packed ? ((next_l & 1u) << 4) : 0u);
                    st.moe.cur_src = (lw & 0xFFu) * st.moe.expert_stride;
                    if (!st.moe.ring_end) {
                        st.moe.cur_dst = st.desc.recv_l1_base + ((lw >> 8) & 0xFFu) * st.moe.region_stride;
                    }
                } else {
                    last = true;
                    st.all_issued = true;
                    carve.state = CARVE_IDLE;
                    ++client.accepted;
                }
            }
        }

        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        t.dst.local_addr = dst_addr;
        t.dst.noc_xy_addr = st.desc.recv_noc_xy[first];
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.last_of_cmd = last;
        t.client_slot = static_cast<uint8_t>(slot);
        t.dma_read_pending = true;
        t.noc_read_pending = false;
        t.dma_write = false;
        t.stream_recv = static_cast<uint8_t>(first);
        t.stream_blocks = 1u;
        t.stream_sent_l1_addr = st.desc.recv_sent_l1_addr;
        t.stream_fan = static_cast<uint8_t>(count);
        t.scatter_idx = 0u;
        t.krow_rows = 0u;
        t.krow_row_idx = 0u;
        t.stream_noc = st.stream_noc;
        t.scatter_blk_bytes = blk_bytes;
        if (count > 1u) {
            for (uint32_t k = 0; k < count; ++k) {
                t.scatter_xy[k] = st.desc.recv_noc_xy[first + k];
            }
        }

#ifdef LAB_NOREAD
        t.dma_read_pending = false;
#else
        experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
#endif
        ++client.inflight;
        turn += bytes;
        if (last) {
            return ACCEPT_CMD_DONE;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
    }
    return ACCEPT_STALL_PIPE;
}

__attribute__((noinline)) bool issue_krow_scatter_write(
    uint32_t trid, Transaction& t, TransactionRing& txn_ring, bool wait_posted_depart);

// Scatter posted-write + pipelined SENT atomic emitter (MoE mode; out-of-line so TP single-recv issue_writes stays
// register-lean). Also dispatches KRowMajor multi-receiver scatter so main()'s hot loop keeps one branch/call.
__attribute__((noinline)) bool issue_scatter_write(
    uint32_t trid, Transaction& t, TransactionRing& txn_ring, bool wait_posted_depart) {
    if (__builtin_expect(t.krow_rows != 0u, 0)) {
        return issue_krow_scatter_write(trid, t, txn_ring, wait_posted_depart);
    }
    const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
    const uint32_t blk = t.scatter_blk_bytes;
    uint32_t k = t.scatter_idx;
    if (blk <= NOC_MAX_BURST_SIZE) {
        uint32_t src_off = (k == 0u) ? 0u : (k == 1u ? blk : (k == 2u ? (blk << 1) : (blk << 1) + blk));
        while (k < t.stream_fan) {
            const abi::NocEndpoint rdst{t.dst.local_addr, t.scatter_xy[k]};
            const uint32_t n = noc_try_posted_write_packet(t.l1_addr + src_off, rdst, blk, s_noc);
            if (n == 0) {
                t.scatter_idx = static_cast<uint8_t>(k);
                return false;
            }
            noc_inc_sent_credit(t.scatter_xy[k], t.stream_sent_l1_addr, 1u, s_noc);
            src_off += blk;
            ++k;
        }
    } else {
        uint32_t src_off = (k == 0u) ? 0u : (k == 1u ? blk : (k == 2u ? (blk << 1) : (blk << 1) + blk));
        while (k < t.stream_fan) {
            const abi::NocEndpoint rdst{t.dst.local_addr, t.scatter_xy[k]};
            while (txn_ring.write_issued_bytes() < blk) {
                const uint32_t done = txn_ring.write_issued_bytes();
                const uint32_t n =
                    noc_try_posted_write_packet(t.l1_addr + src_off + done, rdst.at_offset(done), blk - done, s_noc);
                if (n == 0) {
                    break;
                }
                txn_ring.add_write_issued_bytes(n);
            }
            if (txn_ring.write_issued_bytes() < blk) {
                t.scatter_idx = static_cast<uint8_t>(k);
                return false;
            }
            noc_inc_sent_credit(t.scatter_xy[k], t.stream_sent_l1_addr, 1u, s_noc);
            txn_ring.reset_write_issued_bytes();
            src_off += blk;
            ++k;
        }
    }
    t.posted_sent_target = noc_posted_writes_num_issued[s_noc];
    txn_ring.mark_write_issued();
    return true;
}

__attribute__((noinline, optimize("Os"))) void finish_pipe_stream(StreamState& st, Client& client, uint32_t next_wr) {
    volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.desc.dram_layer_blocks);
    cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = st.desc.recv_l1_base + next_wr;
    st.all_issued = true;
    client.carve.state = CARVE_IDLE;
    ++client.accepted;
}

// KRowMajor multi-receiver / multi-row posted-write + SENT atomic emitter on the unified TransactionRing.
// Checks write_reg_cmd_buf non-blockingly on entry; once started, drains this transaction's posted packets tightly
// (bounded hardware NIU latency, never waits on consumer credits). When wait_posted_depart is true (2-slot 48 KB
// chunk where BounceArena cannot fit another chunk until this chunk retires), waits ~30..68 cycles for the last
// posted packet to depart local L1 so retire_transactions() frees the slot on try #1 and accept launches DMA i+1
// with zero arena_stalls and zero mid-scatter yields.
__attribute__((noinline)) bool issue_krow_scatter_write(
    uint32_t trid, Transaction& t, TransactionRing& txn_ring, bool wait_posted_depart) {
    const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
    volatile uint32_t* const cb = noc_cmd_buf_base(s_noc, write_reg_cmd_buf);
    if (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY) {
        return false;
    }
    const uint32_t rbytes = t.scatter_blk_bytes;
    const uint32_t count = t.stream_fan;
    const uint32_t cur_rows = t.krow_rows;
    if (rbytes != last_pwrite_len[s_noc]) {
        cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = rbytes;
        last_pwrite_len[s_noc] = rbytes;
    }
    const uint32_t row_stride = (cur_rows > 1u) ? (count * rbytes) : 0u;
    uint32_t src_k = t.l1_addr;
    const uint32_t dst_base = static_cast<uint32_t>(t.dst.local_addr);
    uint32_t posted_issued = noc_posted_writes_num_issued[s_noc];
    const uint16_t* const xys = krow_scatter_xy[trid] + t.stream_recv;
    for (uint32_t k = 0u; k < count; ++k) {
        if (k != 0u) {
            while (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
        }
        cb[(NOC_RET_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = xys[k];
        uint32_t src = src_k;
        uint32_t dst = dst_base;
        for (uint32_t j = 0u; j < cur_rows; ++j) {
            if (j != 0u) {
                while (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
            }
            cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = src;
            cb[(NOC_RET_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = dst;
            cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
            ++posted_issued;
            src += row_stride;
            dst += rbytes;
        }
        src_k += rbytes;
    }
    noc_posted_writes_num_issued[s_noc] = posted_issued;
    t.posted_sent_target = posted_issued;
    if (t.stream_blocks != 0u) {
        volatile uint32_t* const at_cb = noc_cmd_buf_base(s_noc, write_at_cmd_buf);
        uint32_t sent_addr = t.stream_sent_l1_addr;
        while (at_cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
        at_cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) |
                                                            NOC_AT_IND_32((sent_addr >> 2) & 0x3) |
                                                            NOC_AT_IND_32_SRC(0);
        if (t.stream_blocks != last_sent_delta[s_noc]) {
            at_cb[(NOC_AT_DATA - NOC_REGS_START_ADDR) >> 2] = t.stream_blocks;
            last_sent_delta[s_noc] = t.stream_blocks;
        }
        for (uint32_t m = 0u; m < count; ++m) {
            if (m != 0u) {
                while (at_cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
            }
            at_cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = sent_addr;
            at_cb[(NOC_TARG_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = xys[m];
            at_cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
            sent_addr += 16u;
        }
        noc_nonposted_atomics_acked[s_noc] += count;
        last_sent_addr[s_noc] = ~0u;
    }
    if (wait_posted_depart) {
        if constexpr (noc_index == 0) {
            while (static_cast<int32_t>(NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT) - posted_issued) < 0);
        } else {
            while (static_cast<int32_t>(NOC_STATUS_READ_REG(s_noc, NIU_MST_POSTED_WR_REQ_SENT) - posted_issued) < 0);
        }
    }
    txn_ring.mark_write_issued();
    return true;
}

__attribute__((noinline, optimize("Os"))) static void krow_switch_plan(StreamState& st, uint32_t want_plan) {
    if (want_plan != 0u) {
        st.pipe.cur_blk[1] = st.pipe.blocks_done[3];
        st.pipe.cur_blk[2] = st.pipe.blocks_done[4];
        st.dma_read_cap = static_cast<uint8_t>(st.pipe.blocks_done[5]);
        st.pipe.dram_pos[1] = st.pipe.dram_pos[7];
        st.pipe.dram_pos[2] = st.pipe.blk_off_16[1];
    } else {
        st.pipe.cur_blk[1] = st.pipe.blocks_done[0];
        st.pipe.cur_blk[2] = st.pipe.blocks_done[1];
        st.dma_read_cap = static_cast<uint8_t>(st.pipe.blocks_done[2]);
        st.pipe.dram_pos[1] = st.pipe.dram_pos[6];
        st.pipe.dram_pos[2] = st.pipe.blk_off_16[0];
    }
    st.pipe.cur_blk[7] = static_cast<uint16_t>(want_plan);
}

__attribute__((noinline, optimize("Os"))) static void finish_pipe_krow(StreamState& st, Client& client, uint32_t wr) {
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t sent_delta = st.pipe.dram_pos[5];
    for (uint32_t r = 0u; r < nrecv; ++r) {
        st.pipe.sent_units[r] += sent_delta;
        st.pipe.wr_off[r] = wr;
        volatile uint32_t* sslot = reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
        sslot[0] = st.pipe.sent_units[r];
        sslot[1] = wr;
    }
    st.pipe.dram_pos[5] = 0u;
    finish_pipe_stream(st, client, wr);
}

// Unified KRowMajor contiguous-row/receiver carver on BounceArena (<= 48 KB sole / <= 24 KB shared) + TransactionRing.
// Reads StreamState fields directly from 1-cycle local RAM (no hoisting 20 locals across calls -> minimal stack frame
// and zero register-spill overhead on every chunk or arena-stall tick).
__attribute__((noinline)) AcceptOutcome accept_pipe_krow(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma) {
    Client& client = clients[slot];
    StreamState& st = streams[slot];

    while (!txn_ring.full()) {
        const uint32_t cur_blk = st.pipe.cur_blk[3];
        if (__builtin_expect(cur_blk >= st.desc.total_blocks, 0)) {
            return ACCEPT_CMD_DONE;
        }
        const uint32_t cur_row = st.pipe.cur_blk[4];
        const uint32_t cur_recv = st.pipe.cur_blk[5];
        const bool at_blk_start = (cur_row | cur_recv) == 0u;
        if (at_blk_start) {
            const uint32_t want_plan = shared ? 1u : 0u;
            if (__builtin_expect(want_plan != st.pipe.cur_blk[7], 0)) {
                krow_switch_plan(st, want_plan);
            }
        }
        if (dma.reads >= st.dma_read_cap) {
            return ACCEPT_STALL_PIPE;
        }

        const uint32_t rpc_rows = st.pipe.cur_blk[1];
        const uint32_t rpc_recv = st.pipe.cur_blk[2];
        const uint32_t rows_per_block = st.pipe.cur_blk[0];
        const uint32_t nrecv = st.desc.num_receivers;
        const uint32_t rem_rows = rows_per_block - cur_row;
        const uint32_t cur_rows = (rem_rows < rpc_rows) ? rem_rows : rpc_rows;
        const uint32_t rem_recv = nrecv - cur_recv;
        const uint32_t count = (rem_recv < rpc_recv) ? rem_recv : rpc_recv;
        const uint32_t rbytes = st.pipe.krow_row_bytes;
        const uint32_t bytes = __builtin_expect(cur_rows == rpc_rows && count == rpc_recv, 1)
                                   ? st.pipe.dram_pos[1]
                                   : ((cur_rows == 1u) ? (count * rbytes) : (cur_rows * st.desc.dram_recv_stride));

        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        const uint32_t wr = st.pipe.wr_off[0];
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t usable = st.pipe.usable_bytes;
        const uint32_t need_u = st.pipe.blk_units + ((wr + blk == usable) ? st.pipe.gap_units : 0u);
        if (at_blk_start && __builtin_expect(st.pipe.dram_pos[4] < need_u, 0)) {
            if (!krow_refresh_space(st, need_u)) {
                return ACCEPT_STALL_CREDIT;
            }
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        if (at_blk_start) {
            st.pipe.dram_pos[4] -= need_u;
            st.pipe.dram_pos[5] += need_u;
        }

        const uint32_t cur_boff = st.pipe.dram_pos[3];
        const uint32_t chunk_src = st.pipe.dram_pos[0];
        st.pipe.dram_pos[0] = chunk_src + bytes;

        const bool rows_end = (cur_row + cur_rows == rows_per_block);
        uint32_t next_recv = cur_recv + count;
        uint32_t next_blk = cur_blk;
        uint32_t next_wr = wr;
        if (next_recv == nrecv) {
            next_recv = 0u;
            const uint32_t next_row = cur_row + cur_rows;
            if (next_row == rows_per_block) {
                st.pipe.cur_blk[4] = 0u;
                st.pipe.dram_pos[3] = 0u;
                next_blk = cur_blk + 1u;
                st.pipe.cur_blk[3] = static_cast<uint16_t>(next_blk);
                next_wr = wr + blk;
                if (next_wr >= usable) {
                    next_wr = 0u;
                }
                st.pipe.wr_off[0] = next_wr;
            } else {
                st.pipe.cur_blk[4] = static_cast<uint16_t>(next_row);
                st.pipe.dram_pos[3] = cur_boff + ((cur_rows == rpc_rows) ? st.pipe.dram_pos[2] : (cur_rows * rbytes));
            }
        }
        st.pipe.cur_blk[5] = static_cast<uint16_t>(next_recv);

        const bool last = (next_blk == st.desc.total_blocks);
        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        t.dst.local_addr = st.desc.recv_l1_base + wr + cur_boff;
        t.dst.noc_xy_addr = st.desc.recv_noc_xy[cur_recv];
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.last_of_cmd = last;
        t.client_slot = static_cast<uint8_t>(slot);
        t.dma_read_pending = true;
        t.noc_read_pending = false;
        t.dma_write = false;
        t.stream_recv = static_cast<uint8_t>(cur_recv);
        t.stream_blocks = rows_end ? need_u : 0u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_recv << 4);
        t.stream_fan = static_cast<uint8_t>(count);
        t.scatter_idx = 0u;
        t.krow_row_idx = 0u;
        t.scatter_blk_bytes = rbytes;
        if constexpr (noc_index != 0) {
            t.stream_noc = st.stream_noc;
        }
        if (count > 1u) {
            static_assert(offsetof(abi::StreamDesc, recv_noc_xy) % 4u == 0u);
            static_assert(sizeof(st.desc.recv_noc_xy) == 16u);
            t.krow_rows = static_cast<uint8_t>(cur_rows);
            const uint32_t* const sxy = reinterpret_cast<const uint32_t*>(st.desc.recv_noc_xy);
            uint32_t* const dxy = reinterpret_cast<uint32_t*>(krow_scatter_xy[trid]);
            dxy[0] = sxy[0];
            dxy[1] = sxy[1];
            dxy[2] = sxy[2];
            dxy[3] = sxy[3];
        } else {
            t.krow_rows = 0u;
        }

        experimental::dma_async_read<false>(dma_read_stream, chunk_src, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;

        turn += bytes;
        if (__builtin_expect(last, 0)) {
            finish_pipe_krow(st, client, next_wr);
            return ACCEPT_CMD_DONE;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
        if (dma.reads >= st.dma_read_cap) {
            return ACCEPT_STALL_PIPE;
        }
    }
    return ACCEPT_STALL_PIPE;
}

// Cold PrefetcherPipe control states (WAIT_SIG / DRAIN / RESIZE) kept out-of-line at -Os so accept_pipe_stream
// stays compact and register-lean on the hot data path.
__attribute__((noinline, optimize("Os"))) AcceptOutcome
accept_pipe_control(uint32_t slot, uint32_t& done_changed, bool& continue_run) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    continue_run = false;

    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.desc.recv_sent_l1_addr);
        if (static_cast<int32_t>(cur - st.desc.block_bytes) < 0) {
            return ACCEPT_STALL_CREDIT;
        }
        if (st.desc.window_blocks != 0u) {
            const uint32_t s_noc = (noc_index == 0) ? 0u : st.stream_noc;
            const abi::NocEndpoint fdst{st.desc.recv_sent_l1_addr, static_cast<uint16_t>(st.desc.window_blocks)};
            if (noc_try_posted_write_packet(st.desc.recv_sent_l1_addr, fdst, sizeof(uint32_t), s_noc) == 0u) {
                return ACCEPT_STALL_PIPE;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }

    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        for (uint32_t r = 0; r < nrecv; ++r) {
            const uint32_t sent = *reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
            if (acked != sent) {
                return ACCEPT_STALL_CREDIT;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }

    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t ring_base = st.desc.recv_l1_base;
        const uint32_t ring_bytes = st.desc.window_blocks;
        const uint32_t ring_u = st.pipe.ring_units;
        const uint32_t usable = st.pipe.usable_bytes;
        for (uint32_t r = st.pipe.next_r; r < nrecv; ++r) {
            const uint32_t cur = st.pipe.wr_off[r];
            const uint32_t rem = cur % blk;
            uint32_t next = (rem != 0u) ? (cur + blk - rem) : cur;
            uint32_t adj_bytes = next - cur;
            if (next >= usable) {
                next = 0u;
                adj_bytes = ring_bytes - cur;
            }
            const uint32_t adj_units = adj_bytes >> 4;
            if (adj_units != 0u) {
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
                const uint32_t out_u = st.pipe.sent_units[r] - acked;
                const uint32_t free_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
                if (free_u < adj_units) {
                    st.pipe.next_r = static_cast<uint8_t>(r);
                    return ACCEPT_STALL_CREDIT;
                }
                st.pipe.sent_units[r] += adj_units;
                st.pipe.wr_off[r] = next;
                volatile uint32_t* sslot = reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
                sslot[0] = st.pipe.sent_units[r];
                sslot[1] = next;
                noc_inc_sent_credit(
                    st.desc.recv_noc_xy[r],
                    st.pipe.remote_sent_base + (r << 4),
                    adj_units,
                    (noc_index == 0) ? 0u : st.stream_noc);
            }
        }
        volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.desc.dram_layer_blocks);
        cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] = blk;
        cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = ring_base + st.pipe.wr_off[0];
        st.pipe.next_r = 0u;
        st.pipe.sub_state = PIPE_SUB_RUN;
    }
    if (st.desc.total_blocks == 0u) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        while (!ncrisc_noc_nonposted_atomics_flushed((noc_index == 0) ? 0u : st.stream_noc));
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }
    continue_run = true;
    return ACCEPT_STALL_PIPE;
}

// Real PrefetcherPipe protocol accept loop (out-of-line so main()'s hot path has zero extra spills).
// Supports: RecvContig (batched + streaming rotation, block_bytes <= 32 KB coalescing & > 32 KB sub-block
// chunking), fallback KRowMajor, fractional-ring trailing gaps, mid-flight page_size_switch, DRAIN, and WAIT_SIGNAL.
__attribute__((noinline)) AcceptOutcome accept_pipe_stream(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma,
    uint32_t& done_changed) {
    Client& client = clients[slot];
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;

    if (__builtin_expect(st.pipe.sub_state != PIPE_SUB_RUN || st.desc.total_blocks == 0u, 0)) {
        bool continue_run = false;
        const AcceptOutcome ctrl = accept_pipe_control(slot, done_changed, continue_run);
        if (!continue_run) {
            return ctrl;
        }
        if (st.stream_mode == 3u) {
            return ACCEPT_STALL_PIPE;
        }
    }

    const uint32_t blk = st.desc.block_bytes;
    const uint32_t ring_base = st.desc.recv_l1_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t usable = st.pipe.usable_bytes;
    const uint32_t total = st.desc.total_blocks;

    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t max_coal = st.desc.max_coalesce;
    const bool is_krow = (st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u;
    const bool sub_block = is_krow || (blk > (l1::BOUNCE_BUFFER_SIZE / 3u));
    const uint32_t dma_cap = st.dma_read_cap;
    uint32_t r = st.pipe.next_r;

    while (!txn_ring.full()) {
        if (dma.reads >= dma_cap) {
            return ACCEPT_STALL_PIPE;
        }

        bool found = false;
        uint32_t run = 1u;
        uint32_t bytes = 0u;
        uint32_t credit_u = 0u;
        uint32_t boff = 0u;
        uint32_t wr = 0u;
        bool block_done = false;
        bool krow_row_end = false;

        for (uint32_t tries = 0; tries < nrecv; ++tries) {
            const uint32_t bdone = st.pipe.blocks_done[r];
            if (bdone < total) {
                wr = st.pipe.wr_off[r];
                if (!sub_block) {
                    const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
                    const uint32_t out_u = st.pipe.sent_units[r] - acked;
                    const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
                    if (avail_u >= blk_u) {
                        uint32_t cand = max_coal;
                        const uint32_t rem = total - bdone;
                        if (rem < cand) {
                            cand = rem;
                        }
                        const uint32_t drem = total - st.pipe.cur_blk[r];
                        if (drem < cand) {
                            cand = drem;
                        }
                        uint32_t cbytes = cand * blk;
                        while (cand > 0u) {
                            if (wr + cbytes <= usable) {
                                const uint32_t nu = (cbytes >> 4) + ((wr + cbytes == usable) ? gap_u : 0u);
                                if (nu <= avail_u) {
                                    run = cand;
                                    bytes = cbytes;
                                    credit_u = nu;
                                    block_done = true;
                                    found = true;
                                    break;
                                }
                            }
                            --cand;
                            cbytes -= blk;
                        }
                        if (found) {
                            break;
                        }
                    }
                } else {
                    boff = static_cast<uint32_t>(st.pipe.blk_off_16[r]) << 4;
                    bool ok = true;
                    if (boff == 0u) {
                        const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
                        const uint32_t out_u = st.pipe.sent_units[r] - acked;
                        const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
                        const uint32_t nu = blk_u + ((wr + blk == usable) ? gap_u : 0u);
                        ok = (avail_u >= nu);
                    }
                    if (ok) {
                        if (is_krow) {
                            const uint32_t rbytes = st.pipe.krow_row_bytes;
                            if (rbytes <= abi::CHUNK_SIZE) {
                                bytes = rbytes;
                                krow_row_end = true;
                            } else {
                                const uint32_t in_row = boff % rbytes;
                                const uint32_t rem_row = rbytes - in_row;
                                bytes = (rem_row > abi::CHUNK_SIZE) ? abi::CHUNK_SIZE : rem_row;
                                krow_row_end = (in_row + bytes == rbytes);
                            }
                        } else {
                            const uint32_t rem_blk = blk - boff;
                            bytes = (rem_blk > abi::CHUNK_SIZE) ? abi::CHUNK_SIZE : rem_blk;
                        }
                        block_done = (boff + bytes == blk);
                        credit_u = block_done ? (blk_u + ((wr + blk == usable) ? gap_u : 0u)) : 0u;
                        run = 1u;
                        found = true;
                        break;
                    }
                }
            }
            r = (r + 1u == nrecv) ? 0u : (r + 1u);
        }

        if (!found) {
            return ACCEPT_STALL_CREDIT;
        }
        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }

        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        const uint64_t src_addr = st.pipe.dram_pos[r];
        const uint32_t dst_addr = ring_base + wr + boff;
        const uint16_t recv_xy = st.desc.recv_noc_xy[r];
        const uint8_t cur_r = static_cast<uint8_t>(r);

        if (is_krow && krow_row_end) {
            st.pipe.dram_pos[r] += st.desc.dram_recv_stride - st.pipe.krow_row_bytes + bytes;
        } else {
            st.pipe.dram_pos[r] += bytes;
        }

        bool last = false;
        if (block_done) {
            st.pipe.blk_off_16[r] = 0u;
            st.pipe.sent_units[r] += credit_u;
            uint32_t next_wr = wr + (sub_block ? blk : bytes);
            if (next_wr >= usable) {
                next_wr = 0u;
            }
            st.pipe.wr_off[r] = next_wr;
            if (!is_krow) {
                uint32_t next_cb = st.pipe.cur_blk[r] + run;
                if (next_cb >= total) {
                    next_cb = 0u;
                    st.pipe.dram_pos[r] = static_cast<uint32_t>(st.desc.dram_src_base) + r * st.desc.dram_recv_stride;
                }
                st.pipe.cur_blk[r] = static_cast<uint16_t>(next_cb);
            }
            const uint32_t new_done = st.pipe.blocks_done[r] + run;
            st.pipe.blocks_done[r] = static_cast<uint16_t>(new_done);
            if (new_done == total) {
                volatile uint32_t* sslot = reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
                sslot[0] = st.pipe.sent_units[r];
                sslot[1] = next_wr;
                ++st.pipe.done_recv;
                if (st.pipe.done_recv == nrecv) {
                    finish_pipe_stream(st, client, st.pipe.wr_off[0]);
                    last = true;
                }
            }
        } else {
            st.pipe.blk_off_16[r] = static_cast<uint16_t>((boff + bytes) >> 4);
        }

        r = (r + 1u == nrecv) ? 0u : (r + 1u);
        st.pipe.next_r = static_cast<uint8_t>(r);

        t.dst.local_addr = dst_addr;
        t.dst.noc_xy_addr = recv_xy;
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.last_of_cmd = last;
        t.client_slot = static_cast<uint8_t>(slot);
        t.dma_read_pending = true;
        t.noc_read_pending = false;
        t.dma_write = false;
        t.stream_recv = cur_r;
        t.stream_blocks = credit_u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_r << 4);
        t.stream_fan = 1u;
        t.scatter_idx = 0u;
        t.krow_rows = 0u;
        t.krow_row_idx = 0u;
        if constexpr (noc_index != 0) {
            t.stream_noc = st.stream_noc;
        }
        experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;
        turn += bytes;
        if (last) {
            return ACCEPT_CMD_DONE;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
    }
    return ACCEPT_STALL_PIPE;
}

// Non-stream copy/batch carve loop (out-of-line so main()'s MoE/TP hot loop stays compact and register-lean).
__attribute__((noinline)) AcceptOutcome accept_copy_turn(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    while (carve_ready(slot)) {
        if (carve.state == CARVE_STREAM_NEXT) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t remaining = carve.cmd.size - carve.off;
        // Don't fragment a <= CHUNK_SIZE command across a turn boundary: yield the turn and emit it whole.
        if (shared && turn > 0 && remaining <= abi::CHUNK_SIZE && remaining > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        const uint32_t limit = shared ? (abi::CHUNK_SIZE - turn) & ~(DRAM_ALIGNMENT - 1) : abi::CHUNK_SIZE;
        if (limit == 0) {
            return ACCEPT_TURN_END;
        }
        const uint32_t payload_bytes = remaining > limit ? limit : remaining;
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(payload_bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        start_transaction(t, trid, slot, payload_bytes, extent, dma);
        ++client.inflight;
        turn += payload_bytes;
        carve.off += payload_bytes;
        if (carve.off == carve.cmd.size) {
            if (t.last_of_cmd) {
                carve.state = CARVE_IDLE;
            } else {
                carve.state = CARVE_BATCH_NEXT;
            }
        }
        if (t.last_of_cmd) {
            ++client.accepted;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
        if (txn_ring.full()) {
            return ACCEPT_STALL_PIPE;
        }
    }
    // Queue empty (CARVE_IDLE) -> end command/turn so pick_client updates active_mask; batch pull wait -> credit stall.
    return (carve.state == CARVE_IDLE) ? ACCEPT_CMD_DONE : ACCEPT_STALL_CREDIT;
}

// Accept: carve client commands into transactions and start their read legs,
// until the transaction ring or the arena says stop. Never waits on
// completion — a full pipe just means the next tick retries.
// Single-point turn accounting: this function is the sole writer of `turn_bytes` during carving.
FORCE_INLINE uint32_t accept_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    uint32_t done_changed = 0u;
    while (!txn_ring.full()) {
        if (turn_bytes >= abi::CHUNK_SIZE) {
            uint32_t picked;
            if (!pick_client(picked)) {
                return done_changed;
            }
            turn_slot = picked;
            turn_bytes = 0;
            next_slot = (picked + 1) & (abi::MAX_CLIENTS - 1);
        }
        const uint32_t slot = turn_slot;
        Client& client = clients[slot];
        CarveCursor& carve = client.carve;
        const bool shared = (active_mask & ~(1u << slot)) != 0;
        uint32_t turn = turn_bytes;
        AcceptOutcome outcome;
        if (carve.state == CARVE_STREAM_NEXT) {
            StreamState& st = streams[slot];
            if (st.stream_mode == 3u && st.pipe.sub_state == PIPE_SUB_RUN && st.desc.total_blocks != 0u) {
                if (dma.reads >= st.dma_read_cap) {
                    outcome = ACCEPT_STALL_PIPE;
                } else {
                    outcome = accept_pipe_krow(slot, shared, turn, txn_ring, bounce_arena, dma);
                }
            } else if (st.stream_mode >= 2u) {
                outcome = accept_pipe_stream(slot, shared, turn, txn_ring, bounce_arena, dma, done_changed);
            } else {
                outcome = accept_moe_stream(slot, shared, turn, txn_ring, bounce_arena, dma);
            }
        } else {
            outcome = accept_copy_turn(slot, shared, turn, txn_ring, bounce_arena, dma);
        }
        if (outcome == ACCEPT_CMD_DONE) {
            turn_bytes = abi::CHUNK_SIZE;
            continue;
        }
        if (outcome == ACCEPT_TURN_END) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            if (shared) {
                continue;
            }
            return done_changed;
        }
        if (outcome == ACCEPT_STALL_CREDIT) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return done_changed;
        }
        turn_bytes = shared ? turn : 0u;
        return done_changed;
    }
    return done_changed;
}

// Retires writing transactions in ring order up to the first whose writes have not acked. Returns a bit per client
// slot whose done_count changed.
FORCE_INLINE uint32_t retire_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    uint32_t done_changed = 0;
    bool posted_read = false;
    uint32_t hw_posted_sent = 0;
    while (txn_ring.has_writing()) {
        const uint32_t trid = txn_ring.oldest_writing_trid();
        const Transaction& t = transactions[trid];
        bool flushed;
        if (t.stream_recv != 0xFFu) {
            if constexpr (noc_index == 0) {
                if (!posted_read) {
                    hw_posted_sent = NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT);
                    posted_read = true;
                }
                flushed = static_cast<int32_t>(hw_posted_sent - t.posted_sent_target) >= 0;
            } else {
                if (__builtin_expect(t.stream_noc == 0u, 1)) {
                    if (!posted_read) {
                        hw_posted_sent = NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT);
                        posted_read = true;
                    }
                    flushed = static_cast<int32_t>(hw_posted_sent - t.posted_sent_target) >= 0;
                } else {
                    const uint32_t hw1 = NOC_STATUS_READ_REG(1, NIU_MST_POSTED_WR_REQ_SENT);
                    flushed = static_cast<int32_t>(hw1 - t.posted_sent_target) >= 0;
                }
            }
        } else {
            flushed = ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid);
        }
        if (!flushed) {
            break;
        }
        // A DMA stream completes in order, so the oldest of its requests is done
        // once fewer than all of them are outstanding.
        if (t.dma_write) {
            if (experimental::dma_get_writes_outstanding(dma_write_stream) >= dma.writes) {
                break;
            }
            --dma.writes;
        }
        bounce_arena.free(t.alloc_bytes);
        Client& client = clients[t.client_slot];
        --client.inflight;
        if (t.last_of_cmd) {
            if (t.stream_recv != 0xFFu) {
                const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
                // Ensure all non-posted SENT atomics (ordered behind posted writes on the same VC) have acked.
                while (!ncrisc_noc_nonposted_atomics_flushed(s_noc));
            }
            ++client.completed;
            done_changed |= 1u << t.client_slot;
        }
        txn_ring.retire();
    }
    return done_changed;
}

// Helper for NOC1 single-receiver CMD_STREAM writes on drisc_service_noc1.elf (kept out-of-line so main()'s
// NIU0 stream path stays identical in register pressure and codegen to drisc_service_noc0.elf).
__attribute__((noinline, optimize("Os"))) static bool issue_stream_write_noc1(
    Transaction& t, TransactionRing& txn_ring) {
    if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
        if (noc_try_posted_write_packet_niu<1>(t.l1_addr, t.dst, LAB_WR(t.payload_bytes)) == 0) {
            return false;
        }
    } else {
        while (txn_ring.write_issued_bytes() < t.payload_bytes) {
            const uint32_t done = txn_ring.write_issued_bytes();
            const uint32_t n =
                noc_try_posted_write_packet_niu<1>(t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done);
            if (n == 0) {
                break;
            }
            txn_ring.add_write_issued_bytes(n);
        }
        if (txn_ring.write_issued_bytes() < t.payload_bytes) {
            return false;
        }
    }
    t.posted_sent_target = noc_posted_writes_num_issued[1];
    if (t.stream_blocks != 0u) {
        noc_inc_sent_credit_niu<1>(static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks);
    }
    txn_ring.mark_write_issued();
    return true;
}

// Issues writes for reading transactions in ring order up to the first whose read has not landed, then publishes the
// done_count of each client in done_changed. A done_count is published after its retired writes acked, so a visible
// done_count implies visible data. A detaching client's NoC writes are dropped: its host memory may already be
// unpinned.
FORCE_INLINE void issue_writes(
    TransactionRing& txn_ring, const BounceArena& bounce_arena, DmaInFlight& dma, uint32_t done_changed) {
    uint32_t hw_dma_reads = ~0u;
    while (txn_ring.has_reading()) {
        const uint32_t trid = txn_ring.oldest_reading_trid();
        Transaction& t = transactions[trid];
        if (t.dma_read_pending) {
            if (hw_dma_reads == ~0u) {
                if (dma.read_started) {
                    (void)READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_TRANSFER_ATTRIBUTES_REG_OFFSET);
                    dma.read_started = false;
                }
                DmaTxqStatus_u st;
                st.val = READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_STATUS_REG_OFFSET);
                hw_dma_reads = st.f.num_reads_outstanding;
            }
            if (hw_dma_reads >= dma.reads) {
                break;
            }
            --dma.reads;
            t.dma_read_pending = false;
        }
        // Once its first write packet is out, the TRID counts the write, not the
        // read.
        if (t.noc_read_pending) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                break;
            }
            t.noc_read_pending = false;
        }
        if (t.dma_write) {
            experimental::dma_async_write<false>(dma_write_stream, t.l1_addr, t.dst.local_addr, t.payload_bytes);
            ++dma.writes;
            txn_ring.mark_write_issued();
            continue;
        }
        if (txn_ring.write_issued_bytes() == 0 && t.scatter_idx == 0 && t.krow_row_idx == 0 &&
            clients[t.client_slot].state == SLOT_DETACHING) {
            t.stream_recv = 0xFFu;
            t.stream_fan = 0u;
            t.krow_rows = 0u;
            txn_ring.mark_write_issued();
            continue;
        }
        if (t.stream_recv != 0xFFu) {
            if (t.stream_fan > 1u) {
                const bool is_krow = (t.krow_rows != 0u);
                const bool wait_depart = is_krow && !bounce_arena.can_fit(t.payload_bytes);
                if (!issue_scatter_write(trid, t, txn_ring, wait_depart)) {
                    break;
                }
                if (is_krow) {
                    break;
                }
                continue;
            }
            if constexpr (noc_index != 0) {
                if (__builtin_expect(t.stream_noc != 0u, 0)) {
                    if (!issue_stream_write_noc1(t, txn_ring)) {
                        break;
                    }
                    continue;
                }
            }
            if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
                const uint32_t n = noc_try_posted_write_packet_niu<0>(t.l1_addr, t.dst, LAB_WR(t.payload_bytes));
                if (n == 0) {
                    break;
                }
                t.posted_sent_target = noc_posted_writes_num_issued[0];
                if (t.stream_blocks != 0u) {
                    noc_inc_sent_credit_niu<0>(
                        static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks);
                }
                txn_ring.mark_write_issued();
                continue;
            }
            const uint32_t total_len = t.payload_bytes;
            uint32_t done = txn_ring.write_issued_bytes();
            while (done < total_len) {
                const uint32_t n =
                    noc_try_posted_write_packet_niu<0>(t.l1_addr + done, t.dst.at_offset(done), total_len - done);
                if (n == 0) {
                    break;
                }
                done += n;
            }
            if (done < total_len) {
                txn_ring.add_write_issued_bytes(done - txn_ring.write_issued_bytes());
                break;
            }
            t.posted_sent_target = noc_posted_writes_num_issued[0];
            if (t.stream_blocks != 0u) {
                noc_inc_sent_credit_niu<0>(
                    static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks);
            }
            txn_ring.mark_write_issued();
            continue;
        }
        if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
            const uint32_t n = noc_try_write_packet_with_trid(t.l1_addr, t.dst, t.payload_bytes, trid);
            if (n == 0) {
                break;
            }
            txn_ring.mark_write_issued();
            continue;
        }
        while (txn_ring.write_issued_bytes() < t.payload_bytes) {
            const uint32_t done = txn_ring.write_issued_bytes();
            const uint32_t n =
                noc_try_write_packet_with_trid(t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done, trid);
            if (n == 0) {
                break;
            }
            txn_ring.add_write_issued_bytes(n);
        }
        if (txn_ring.write_issued_bytes() < t.payload_bytes) {
            break;
        }
        txn_ring.mark_write_issued();
    }
    for (uint32_t s = 0; done_changed != 0; s++, done_changed >>= 1) {
        const Client& client = clients[s];
        if ((done_changed & 1) == 0 || client.state != SLOT_ATTACHED) {
            continue;
        }
        publish_control_page(client);
    }
}

// Managed GDDR6 MC MPFE ports (1..3 = subchannel + 1, indexed by NoC [0..1]; {0, 0} on NoC0 seat so only the bank's
// free NoC1 seat accesses MC registers, avoiding SYSIP-400 APB arbiter contention).
uint8_t mpfe_ports[abi::MPFE_NUM_PORTS] = {};
uint8_t mpfe_cur_weight[abi::MPFE_NUM_PORTS] = {};
uint32_t mpfe_status_word[abi::MPFE_NUM_PORTS] = {};

// Write `target` to managed MPFE port `idx` with read-back verification and up to abi::MPFE_MAX_RETRIES retries.
// Updates ServiceHeader::mpfe_status[idx] with WRITTEN_BIT, port, this write's expected/observed weight, maximum retry
// count across all writes, and sticky mismatch bit.
__attribute__((noinline, optimize("Os"))) void mpfe_apply_weight(uint32_t idx, uint32_t target) {
    const uint8_t port = mpfe_ports[idx];
    if (port < 1u || port > 3u) {
        return;
    }
    uint32_t observed = 0;
    uint32_t retries = 0;
    for (uint32_t attempt = 0; attempt <= abi::MPFE_MAX_RETRIES; ++attempt) {
        gddr_mc_write_mpfe_weight(port, target);
        observed = gddr_mc_read_mpfe_weight(port);
        if (observed == target) {
            break;
        }
        if (attempt < abi::MPFE_MAX_RETRIES) {
            ++retries;
        }
    }
    const bool mismatch = (observed != target);
    const uint32_t prev_retries =
        (mpfe_status_word[idx] >> abi::MPFE_STATUS_RETRIES_SHIFT) & abi::MPFE_STATUS_RETRIES_MASK;
    const uint32_t max_retries = (retries > prev_retries) ? retries : prev_retries;
    const uint32_t prev_mismatch = mpfe_status_word[idx] & abi::MPFE_STATUS_MISMATCH_BIT;
    const uint32_t low = ((target & abi::MPFE_STATUS_EXPECTED_MASK) << abi::MPFE_STATUS_EXPECTED_SHIFT) |
                         (observed & abi::MPFE_STATUS_OBSERVED_MASK);
    mpfe_status_word[idx] =
        (prev_mismatch | (mismatch ? abi::MPFE_STATUS_MISMATCH_BIT : 0u)) | abi::MPFE_STATUS_WRITTEN_BIT |
        (max_retries << abi::MPFE_STATUS_RETRIES_SHIFT) |
        ((static_cast<uint32_t>(port) & abi::MPFE_STATUS_PORT_MASK) << abi::MPFE_STATUS_PORT_SHIFT) | low;
    command_block->header.mpfe_status[idx] = mpfe_status_word[idx];
    mpfe_cur_weight[idx] = static_cast<uint8_t>(observed);
}

// Read-check managed MPFE ports at boot; write 0 only if hardware is non-zero (e.g. after a crashed/hung prior run).
// Seats with mpfe_ports == {0, 0} (NoC0) perform zero MC accesses and leave header.mpfe_status zero.
__attribute__((noinline, optimize("Os"))) void mpfe_boot_check() {
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint8_t port = command_block->header.mpfe_ports[idx];
        mpfe_ports[idx] = port;
        mpfe_cur_weight[idx] = 0;
        mpfe_status_word[idx] = 0;
        if (port < 1u || port > 3u) {
            command_block->header.mpfe_status[idx] = 0;
            continue;
        }
        const uint32_t observed = gddr_mc_read_mpfe_weight(port);
        mpfe_cur_weight[idx] = static_cast<uint8_t>(observed);
        mpfe_status_word[idx] =
            ((static_cast<uint32_t>(port) & abi::MPFE_STATUS_PORT_MASK) << abi::MPFE_STATUS_PORT_SHIFT) |
            (observed & abi::MPFE_STATUS_OBSERVED_MASK);
        command_block->header.mpfe_status[idx] = mpfe_status_word[idx];
        if (observed != GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT) {
            mpfe_apply_weight(idx, GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT);
        }
    }
}

// Recompute the effective MPFE weight per managed port as the max across all live (attached or draining) slots, and
// write only on change.
__attribute__((noinline, optimize("Os"))) void recompute_mpfe_weights() {
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint8_t port = mpfe_ports[idx];
        if (port < 1u || port > 3u) {
            continue;
        }
        uint32_t target = GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT;
        for (uint32_t s = 0; s < abi::MAX_CLIENTS; ++s) {
            if (clients[s].state != SLOT_IDLE && clients[s].mpfe_weight[idx] > target) {
                target = clients[s].mpfe_weight[idx];
            }
        }
        if (target != mpfe_cur_weight[idx]) {
            mpfe_apply_weight(idx, target);
        }
    }
}

// Attach slot s if its request is an ATTACH the kernel has not answered yet, from a client that has not left.
// The host zeroed the doorbell and filled the control page and mpfe_weights before writing the request.
__attribute__((noinline, optimize("Os"))) bool try_attach(uint32_t s) {
    volatile abi::ClientSlot& slot = command_block->slots[s];
    const uint32_t request = slot.request;
    const uint32_t gen = abi::slot_word_gen(request);
    if (abi::slot_word_type(request) != abi::SLOT_ATTACH || gen == abi::slot_word_gen(slot.ack) ||
        slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, gen)) {
        return false;
    }
    Client& client = clients[s];
    client.gen = gen;
    client.accepted = 0;
    client.completed = 0;
    client.control_page.local_addr = slot.control_page.local_addr;
    client.control_page.noc_xy_addr = slot.control_page.noc_xy_addr;
    const uint32_t packed_weights = slot.mpfe_weights;
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint32_t w = abi::unpack_mpfe_weight(packed_weights, idx);
        client.mpfe_weight[idx] = (w <= abi::MPFE_MAX_WEIGHT) ? static_cast<uint8_t>(w) : 0u;
    }
    client.state = SLOT_ATTACHED;
    attached_mask |= 1u << s;
    active_mask |= 1u << s;
    // Apply before acking ATTACH so the client's first command runs under the requested weight.
    recompute_mpfe_weights();
    slot.ack = request;
    return true;
}

// One pass over the client slots: attach, notice exits, free drained slots.
// False once no client is left and none is attaching: the kernel stops.
__attribute__((noinline, optimize("Os"))) bool scan_slots() {
    command_block->header.heartbeat = command_block->header.heartbeat + 1;
    command_block->header.free_pull_trid_count = __builtin_popcount(free_pull_trids);
    const uint64_t now = get_timestamp();
    const bool publish_heartbeat = now - heartbeat_published_at >= abi::CONTROL_PAGE_HEARTBEAT_TICKS;
    if (publish_heartbeat) {
        heartbeat_published_at = now;
    }
    bool any_client = false;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        Client& client = clients[s];
        volatile abi::ClientSlot& slot = command_block->slots[s];
        if (client.state == SLOT_ATTACHED && slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, client.gen)) {
            client.state = SLOT_DETACHING;
            attached_mask &= ~(1u << s);
            active_mask &= ~(1u << s);
            if (s == turn_slot) {
                turn_bytes = abi::CHUNK_SIZE;
            }
            // Drop the rest of the command being carved for it; a window pull
            // in flight must land before its window and TRID are reused.
            CarveCursor& carve = client.carve;
            if (carve.pull_trid != 0) {
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, carve.pull_trid));
                free_pull_trids |= 1u << carve.pull_trid;
                carve.pull_trid = 0;
            }
            carve.state = CARVE_IDLE;
        }
        if (client.state == SLOT_DETACHING && client.inflight == 0) {
            // FREED lets the host unpin the client's pages, so a control-page publish still in flight lands first.
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
            if constexpr (noc_index != 0) {
                if (niu0_stream_enabled) {
                    while (!ncrisc_noc_nonposted_atomics_flushed(0));
                }
            }
            client.state = SLOT_IDLE;
            for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
                client.mpfe_weight[idx] = 0;
            }
            recompute_mpfe_weights();
            slot.ack = abi::slot_word(abi::SLOT_FREED, client.gen);
        }
        if (client.state == SLOT_IDLE) {
            try_attach(s);
        }
        if (publish_heartbeat && client.state == SLOT_ATTACHED) {
            publish_control_page(client);
        }
        any_client |= client.state != SLOT_IDLE;
    }
    if (any_client) {
        return true;
    }
    // A client may be attaching right now: it saw RUNNING and wrote its
    // request after the pass above. Announce STOPPING and look once more, so it
    // is served without a relaunch. Correctness does not rest on this look: a
    // client launches only on STOPPED, and on STOPPING waits for ack or STOPPED.
    command_block->header.state = abi::SERVICE_STOPPING;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        any_client |= try_attach(s);
    }
    if (any_client) {
        command_block->header.state = abi::SERVICE_RUNNING;
    }
    return any_client;
}

__attribute__((noinline, optimize("Os"))) void service_boot() {
    do_crt1(reinterpret_cast<uint32_t tt_l1_ptr*>(MEM_DRISC_INIT_LOCAL_L1_BASE_SCRATCH));
    const uint8_t noc2axi_mask = command_block->header.noc2axi_niu_mask;
    niu0_stream_enabled = (noc2axi_mask & 1u) == 0u;
    noc_boot(noc2axi_mask);
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
    dma_boot();
    bank_size = command_block->header.bank_size;
    for (uint32_t i = 0; i < abi::BANK_ENDPOINTS; i++) {
        bank_noc_xy_addr[i] = command_block->header.bank_noc_xy_addr[i];
    }
    // Read-check managed MPFE ports (NoC1 seat only); resets to 0 if left non-zero by a prior crash.
    mpfe_boot_check();
    command_block->header.build.magic = build_block.magic;
    command_block->header.build.abi_version = build_block.abi_version;
    command_block->header.state = abi::SERVICE_RUNNING;
}

__attribute__((noinline, optimize("Os"))) void service_shutdown() {
    // No client is left, so every transaction retired and every carve is idle.
    // Safety net: restore any managed MPFE port still non-zero before SERVICE_STOPPED.
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        if (mpfe_cur_weight[idx] != GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT) {
            mpfe_apply_weight(idx, GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT);
        }
    }
    // The last done_count publish must land before STOPPED tells the host it may reset the core.
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
    command_block->header.state = abi::SERVICE_STOPPED;
}

#ifndef CMDSTREAM_PORT_BURST
#define CMDSTREAM_PORT_BURST 64
#endif
int main() {
    service_boot();
    // cmd-stream port: the DMA burst register keeps its value across kernels; set it explicitly
    // (16 beats = the hardware default) so a run never inherits another kernel's setting
    experimental::dma_set_burst_size(CMDSTREAM_PORT_BURST);

    TransactionRing txn_ring;
    BounceArena bounce_arena(l1::BOUNCE_BUFFER_START, l1::BOUNCE_BUFFER_SIZE);
    DmaInFlight dma;

    // main loop: retire -> accept -> issue writes, one non-blocking pass per tick. Ticks
    // never wait on NOC completion, so slot scans keep running through
    // sustained load. The first tick scans, attaching the launching client.
    for (uint32_t spins = 0;; ++spins) {
        if ((spins & (abi::SLOT_SCAN_TICK_INTERVAL - 1)) == 0 && !scan_slots()) {
            break;
        }
        if (active_mask == 0 || (spins & 15) == 0) {
            uint32_t idle = attached_mask & ~active_mask;
            for (; idle != 0; idle &= idle - 1) {
                const uint32_t s = __builtin_ctz(idle);
                if (clients[s].carve.state != CARVE_IDLE || command_block->slots[s].doorbell != clients[s].accepted) {
                    active_mask |= 1u << s;
                }
            }
        }
        uint32_t done_changed = retire_transactions(txn_ring, bounce_arena, dma);
        done_changed |= accept_transactions(txn_ring, bounce_arena, dma);
        issue_writes(txn_ring, bounce_arena, dma, done_changed);
    }

    service_shutdown();
    return 0;
}
