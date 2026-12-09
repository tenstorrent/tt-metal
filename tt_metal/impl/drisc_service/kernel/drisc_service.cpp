// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRISC service kernel: copies data between NOC endpoints and within its GDDR bank on host request.

#include <cstddef>
#include <cstdint>

#include "bounce_arena.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "internal/crt1.h"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "transaction.hpp"

// Each in-flight transaction uses its ring index as its NIU transaction ID. Control-page publishes get the last ID, and
// batch window pulls share the ones between, so none aliases a transaction's completion counter.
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

// The seat's bank, from the header the host wrote before boot.
uint64_t bank_size;
uint16_t bank_noc_xy_addr[abi::BANK_ENDPOINTS];
// True when NIU0 is in stream mode (always true on NOC0 seats and on NOC1 free_core seats).
bool niu0_stream_enabled;

// The GDDR DMA engine can read `bytes` at `src`: inside the seat's bank, in 16 B units. SeatClient::validate() mirrors
// this.
bool dma_readable(const abi::NocEndpoint& src, uint32_t bytes) {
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

struct alignas(256) StreamState {
    abi::StreamDesc desc;
    uint32_t ack_base;
    uint32_t target_seq;
    uint8_t stream_mode;  // 0 = TP legacy, 1 = MoE, 2 = PrefetcherPipe
    bool all_issued;
    uint8_t stream_noc;  // NIU index for CMD_STREAM posted writes & SENT atomics (0 on noc0; 0 or 1 on noc1)
    uint8_t pad0;
    union {
        struct {
            uint32_t issued[abi::STREAM_MAX_RECV];
            uint32_t dram_off[abi::STREAM_MAX_RECV];
            uint32_t dram_end[abi::STREAM_MAX_RECV];
            uint32_t ring_addr[abi::STREAM_MAX_RECV];
            uint32_t ring_end;
            uint32_t dram_layer_bytes;
            uint32_t window_mask;
            uint32_t layer_mask;
            uint32_t max_coalesce;
            uint8_t next_r;
            uint8_t done_recv;
        } tp;
        struct {
            uint32_t loads_addr;
            uint32_t expert_stride;
            uint32_t region_stride;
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
void publish_control_page(const Client& client) {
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
__attribute__((noinline)) void pump_window(CarveCursor& carve, uint32_t slot) {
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

// Lightweight cycle profiler for CMD_STREAM hot-path analysis (written to l1::PROF_BLOCK_ADDR on stream end).
constexpr bool kProfileStream = false;
struct StreamProf {
    uint32_t t_start;
    uint32_t total_cyc;
    uint32_t passes;
    uint32_t txns;
    uint32_t c_retire;
    uint32_t c_sent_at;
    uint32_t c_accept;
    uint32_t c_issue;
    uint32_t c_dma_issue;
    uint32_t c_carve;
    uint32_t c_dma_poll;
    uint32_t c_noc_wr;
    uint32_t c_ret_poll;
    uint32_t blk_arena;
    uint32_t active;
    uint32_t pad;
};
StreamProf g_prof;
FORCE_INLINE uint32_t rdcyc() {
    uint32_t c;
    asm volatile("rdcycle %0" : "=r"(c));
    return c;
}

// Cold-path shift-add multiply so drisc_service ELF emits 0 hardware `mul` instructions.
__attribute__((noinline)) uint32_t soft_mul(uint32_t a, uint32_t b) {
    uint32_t res = 0u;
    while (a != 0u) {
        uint32_t bit = a & 1u;
        asm volatile("" : "+r"(bit));
        if (bit) {
            res += b;
        }
        a >>= 1;
        b <<= 1;
    }
    return res;
}

// Cold-path shift-subtract divmod so drisc_service ELF emits 0 hardware `mul`/`div` instructions.
__attribute__((noinline)) uint32_t soft_divmod(uint32_t num, uint32_t den, uint32_t& rem_out) {
    uint32_t q = 0u;
    uint32_t rem = num;
    uint32_t d = den;
    uint32_t bit = 1u;
    while ((d << 1) <= rem && (d << 1) > d) {
        d <<= 1;
        bit <<= 1;
    }
    while (bit != 0u) {
        if (rem >= d) {
            rem -= d;
            q |= bit;
        }
        d >>= 1;
        bit >>= 1;
    }
    rem_out = rem;
    return q;
}

__attribute__((noinline)) void load_stream_desc(StreamState& st, uint32_t slot, uint32_t desc_addr, uint32_t init_seq) {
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
        uint32_t gap_bytes = 0u;
        const uint32_t usable_blocks = soft_divmod(ring_bytes, blk, gap_bytes);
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
            st.pipe.dram_pos[r] = (cb != 0u) ? (dslab + soft_mul(cb, blk)) : dslab;
            dslab += rstep;
        }

        uint32_t mc = 1u;
        if (!is_krow && blk <= abi::CHUNK_SIZE) {
            mc = 0u;
            for (uint32_t rem = abi::CHUNK_SIZE; rem >= blk; rem -= blk) {
                ++mc;
            }
            if (st.desc.max_coalesce != 0u && mc > st.desc.max_coalesce) {
                mc = st.desc.max_coalesce;
            }
            if (usable_blocks >= 2u && usable_blocks <= 8u && mc > (usable_blocks >> 1)) {
                mc = usable_blocks >> 1;
            }
            if (mc == 0u) {
                mc = 1u;
            }
        }
        st.desc.max_coalesce = static_cast<uint16_t>(mc);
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

    if (st.desc.n_load != 0u) {
        st.stream_mode = 1u;
        uint32_t fan = st.desc.scatter_fan;
        if (fan == 0u) {
            fan = 1u;
        }
        if (fan > 4u) {
            fan = 4u;
        }
        if (fan > st.desc.num_receivers) {
            fan = st.desc.num_receivers;
        }
        st.moe.fan = static_cast<uint8_t>(fan);
        st.moe.loads_addr = st.desc.dram_layer_blocks != 0u ? st.desc.dram_layer_blocks : l1::stream_loads_addr(slot);
        st.moe.expert_stride = soft_mul(st.desc.per_e, st.desc.dram_recv_stride);
        st.moe.region_stride = soft_mul(st.desc.per_e, st.desc.block_bytes);
        st.moe.l = 0u;
        st.moe.ce = 0u;
        st.moe.first = 0u;
        st.moe.first_off = 0u;
        st.moe.c = init_seq;
        const uint32_t lw = *reinterpret_cast<const volatile uint32_t*>(st.moe.loads_addr);
        st.moe.cur_src = soft_mul(lw & 0xFFu, st.moe.expert_stride);
        st.moe.cur_dst = st.desc.recv_l1_base + soft_mul((lw >> 8) & 0xFFu, st.moe.region_stride);
    } else {
        st.stream_mode = 0u;
        st.tp.ring_end = st.desc.recv_l1_base + soft_mul(st.desc.window_blocks, st.desc.block_bytes);
        st.tp.dram_layer_bytes = soft_mul(st.desc.dram_layer_blocks, st.desc.block_bytes);
        st.tp.window_mask = st.desc.window_blocks - 1u;
        st.tp.layer_mask = st.desc.dram_layer_blocks ? (st.desc.dram_layer_blocks - 1u) : 0u;
        const uint32_t init_ring_addr =
            st.desc.recv_l1_base + soft_mul(init_seq & st.tp.window_mask, st.desc.block_bytes);
        uint32_t dstart = 0u;
        for (uint32_t r = 0; r < st.desc.num_receivers; ++r) {
            st.tp.issued[r] = init_seq;
            st.tp.dram_off[r] = dstart;
            st.tp.dram_end[r] = dstart + st.tp.dram_layer_bytes;
            st.tp.ring_addr[r] = init_ring_addr;
            dstart += st.desc.dram_recv_stride;
        }
        uint32_t mc = st.desc.max_coalesce;
        if (mc == 0u) {
            const uint32_t blk = st.desc.block_bytes;
            for (uint32_t rem = abi::CHUNK_SIZE; rem >= blk; rem -= blk) {
                ++mc;
            }
        }
        if (mc == 0u) {
            mc = 1u;
        }
        st.tp.max_coalesce = mc;
        st.tp.next_r = 0;
        st.tp.done_recv = 0;
    }
    if constexpr (kProfileStream) {
        g_prof = {};
        g_prof.t_start = rdcyc();
        g_prof.active = 1;
    }
}

__attribute__((noinline)) bool pipe_carve_ready(uint32_t slot) {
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
FORCE_INLINE bool carve_ready(uint32_t slot) {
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
        if (st.stream_mode == 2u) {
            return pipe_carve_ready(slot);
        }
        const uint32_t nrecv = st.desc.num_receivers;
        const uint32_t ack_base = st.ack_base;
        const uint32_t window = st.desc.window_blocks;
        if (st.stream_mode == 1u) {
            const uint32_t first = st.moe.first;
            const uint32_t fan = st.moe.fan;
            const uint32_t count = (nrecv - first < fan) ? (nrecv - first) : fan;
            const uint32_t c = st.moe.c;
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
                if (c - acked >= window) {
                    return false;
                }
            }
            return true;
        }
        const uint32_t total = st.target_seq;
        uint32_t r = st.tp.next_r;
        for (uint32_t tries = 0; tries < nrecv; ++tries) {
            const uint32_t iss = st.tp.issued[r];
            if (iss < total) {
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
                if (iss - acked < window) {
                    st.tp.next_r = static_cast<uint8_t>(r);
                    return true;
                }
            }
            r = (r + 1u == nrecv) ? 0u : (r + 1u);
        }
        return false;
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
__attribute__((noinline)) void accept_moe_stream(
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
    while (!txn_ring.full()) {
        if (dma.reads >= 4) {
            turn_bytes = turn;
            return;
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
            if constexpr (kProfileStream) {
                if (g_prof.active) {
                    ++g_prof.blk_arena;
                }
            }
            turn_bytes = turn;
            return;
        }
        const uint32_t c = st.moe.c;
        bool ok = true;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + ((first + k) << 4));
            if (c - acked >= window) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return;
        }
        if (shared && turn > 0 && bytes > abi::CHUNK_SIZE - turn) {
            turn_bytes = abi::CHUNK_SIZE;
            return;
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            if constexpr (kProfileStream) {
                if (g_prof.active) {
                    ++g_prof.blk_arena;
                }
            }
            turn_bytes = turn;
            return;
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
            st.moe.c = c + 1u;
            const uint32_t next_ce = st.moe.ce + 1u;
            if (next_ce < st.desc.per_e) {
                st.moe.ce = static_cast<uint16_t>(next_ce);
                st.moe.cur_src += st.desc.dram_recv_stride;
                st.moe.cur_dst += blk_bytes;
            } else {
                st.moe.ce = 0u;
                const uint32_t next_l = st.moe.l + 1u;
                if (next_l < st.desc.n_load) {
                    st.moe.l = static_cast<uint16_t>(next_l);
                    const uint32_t lw = *reinterpret_cast<const volatile uint32_t*>(st.moe.loads_addr + (next_l << 2));
                    st.moe.cur_src = soft_mul(lw & 0xFFu, st.moe.expert_stride);
                    st.moe.cur_dst = st.desc.recv_l1_base + soft_mul((lw >> 8) & 0xFFu, st.moe.region_stride);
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
        t.stream_noc = st.stream_noc;
        t.scatter_blk_bytes = blk_bytes;
        if (count > 1u) {
            for (uint32_t k = 0; k < count; ++k) {
                t.scatter_xy[k] = st.desc.recv_noc_xy[first + k];
            }
        }

        experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;
        turn += bytes;
        if (last) {
            turn_bytes = abi::CHUNK_SIZE;
            return;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            turn_bytes = turn;
            return;
        }
    }
    turn_bytes = shared ? turn : 0u;
}

// Scatter posted-write + pipelined SENT atomic emitter (out-of-line so TP single-recv issue_writes stays
// register-lean).
__attribute__((noinline)) bool issue_scatter_write(Transaction& t, TransactionRing& txn_ring) {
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

// Real PrefetcherPipe protocol accept loop (out-of-line so main()'s hot path has zero extra spills).
// Supports: RecvContig (batched + streaming rotation, block_bytes <= 24 KB coalescing & > 24 KB sub-block
// chunking), KRowMajor, fractional-ring trailing gaps, mid-flight page_size_switch, DRAIN, and WAIT_SIGNAL.
__attribute__((noinline)) uint32_t accept_pipe_stream(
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
    const uint32_t ack_base = st.ack_base;

    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.desc.recv_sent_l1_addr);
        if (static_cast<int32_t>(cur - st.desc.block_bytes) < 0) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        if (st.desc.window_blocks != 0u) {
            const uint32_t s_noc = (noc_index == 0) ? 0u : st.stream_noc;
            const abi::NocEndpoint fdst{st.desc.recv_sent_l1_addr, static_cast<uint16_t>(st.desc.window_blocks)};
            if (noc_try_posted_write_packet(st.desc.recv_sent_l1_addr, fdst, sizeof(uint32_t), s_noc) == 0u) {
                turn_bytes = turn;
                return 0u;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        turn_bytes = abi::CHUNK_SIZE;
        return 1u << slot;
    }

    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        for (uint32_t r = 0; r < nrecv; ++r) {
            const uint32_t sent = *reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << 4));
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
            if (acked != sent) {
                turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
                return 0u;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        turn_bytes = abi::CHUNK_SIZE;
        return 1u << slot;
    }

    const uint32_t blk = st.desc.block_bytes;
    const uint32_t ring_base = st.desc.recv_l1_base;
    const uint32_t ring_bytes = st.desc.window_blocks;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t usable = st.pipe.usable_bytes;

    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        if (client.inflight != 0u) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        for (uint32_t r = st.pipe.next_r; r < nrecv; ++r) {
            const uint32_t cur = st.pipe.wr_off[r];
            uint32_t rem = 0u;
            soft_divmod(cur, blk, rem);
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
                    turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
                    return 0u;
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

    const uint32_t total = st.desc.total_blocks;
    if (total == 0u) {
        if (client.inflight != 0u) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        while (!ncrisc_noc_nonposted_atomics_flushed((noc_index == 0) ? 0u : st.stream_noc));
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        turn_bytes = abi::CHUNK_SIZE;
        return 1u << slot;
    }

    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t max_coal = st.desc.max_coalesce;
    const bool is_krow = (st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u;
    const bool sub_block = is_krow || (blk > abi::CHUNK_SIZE);
    uint32_t r = st.pipe.next_r;

    while (!txn_ring.full()) {
        if (dma.reads >= 4u) {
            turn_bytes = turn;
            return 0u;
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
                        uint32_t cbytes;
                        if (cand == 1u) {
                            cbytes = blk;
                        } else if (cand == 2u) {
                            cbytes = blk << 1;
                        } else if (cand == 3u) {
                            cbytes = (blk << 1) + blk;
                        } else if (cand == 4u) {
                            cbytes = blk << 2;
                        } else {
                            cbytes = soft_mul(cand, blk);
                        }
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
                                uint32_t in_row = 0u;
                                soft_divmod(boff, rbytes, in_row);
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
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return 0u;
        }
        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            turn_bytes = abi::CHUNK_SIZE;
            return 0u;
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            turn_bytes = turn;
            return 0u;
        }

        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        const uint64_t src_addr = st.pipe.dram_pos[r];
        const uint32_t dst_addr = ring_base + wr + boff;
        const uint16_t recv_xy = st.desc.recv_noc_xy[r];
        const uint8_t cur_r = static_cast<uint8_t>(r);

        if (is_krow) {
            if (krow_row_end) {
                st.pipe.dram_pos[r] += st.desc.dram_recv_stride - st.pipe.krow_row_bytes + bytes;
            } else {
                st.pipe.dram_pos[r] += bytes;
            }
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
                    st.pipe.dram_pos[r] =
                        static_cast<uint32_t>(st.desc.dram_src_base) + soft_mul(r, st.desc.dram_recv_stride);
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
                    volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.desc.dram_layer_blocks);
                    cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = ring_base + st.pipe.wr_off[0];
                    st.all_issued = true;
                    last = true;
                    carve.state = CARVE_IDLE;
                    ++client.accepted;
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
        t.stream_blocks = static_cast<uint16_t>(credit_u);
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_r << 4);
        t.stream_fan = 1u;
        if constexpr (noc_index != 0) {
            t.stream_noc = st.stream_noc;
        }

        experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;
        turn += bytes;
        if (last) {
            turn_bytes = abi::CHUNK_SIZE;
            return 0u;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            turn_bytes = turn;
            return 0u;
        }
    }
    turn_bytes = shared ? turn : 0u;
    return 0u;
}

// Accept: carve client commands into transactions and start their read legs,
// until the transaction ring or the arena says stop. Never waits on
// completion — a full pipe just means the next tick retries.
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
        if (carve.state == CARVE_STREAM_NEXT) {
            StreamState& st = streams[slot];
            if (st.stream_mode == 2u) {
                done_changed |= accept_pipe_stream(slot, shared, turn, txn_ring, bounce_arena, dma);
                if (!shared || turn_bytes < abi::CHUNK_SIZE) {
                    return done_changed;
                }
                continue;
            }
            if (st.stream_mode == 1u) {
                accept_moe_stream(slot, shared, turn, txn_ring, bounce_arena, dma);
                if (!shared || turn_bytes < abi::CHUNK_SIZE) {
                    return done_changed;
                }
                continue;
            }
            const uint32_t nrecv = st.desc.num_receivers;
            const uint32_t window = st.desc.window_blocks;
            const uint32_t blk_bytes = st.desc.block_bytes;
            const uint32_t ack_base = st.ack_base;
            const uint32_t total = st.target_seq;
            const uint32_t max_coal = st.tp.max_coalesce;
            uint32_t r = st.tp.next_r;
            while (!txn_ring.full()) {
                if (dma.reads >= 4) {
                    turn_bytes = turn;
                    return done_changed;
                }
                if (max_coal == 1u && !bounce_arena.can_fit(blk_bytes)) {
                    if constexpr (kProfileStream) {
                        if (g_prof.active) {
                            ++g_prof.blk_arena;
                        }
                    }
                    turn_bytes = turn;
                    return done_changed;
                }
                uint32_t tc0 = 0;
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        tc0 = rdcyc();
                    }
                }
                bool found = false;
                uint32_t run = 1u;
                uint32_t bytes = blk_bytes;
                for (uint32_t tries = 0; tries < nrecv; ++tries) {
                    const uint32_t iss = st.tp.issued[r];
                    if (iss < total) {
                        const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << 4));
                        const uint32_t in_ring = iss - acked;
                        if (in_ring < window) {
                            if (max_coal > 1u) {
                                run = window - in_ring;
                                const uint32_t rem = total - iss;
                                if (rem < run) {
                                    run = rem;
                                }
                                const uint32_t rpos = iss & st.tp.window_mask;
                                const uint32_t cring = window - rpos;
                                if (cring < run) {
                                    run = cring;
                                }
                                if (st.desc.dram_layer_blocks != 0u) {
                                    const uint32_t dpos = iss & st.tp.layer_mask;
                                    const uint32_t clayer = st.desc.dram_layer_blocks - dpos;
                                    if (clayer < run) {
                                        run = clayer;
                                    }
                                }
                                if (max_coal < run) {
                                    run = max_coal;
                                }
                                if (run == 1u) {
                                    bytes = blk_bytes;
                                } else if (run == 2u) {
                                    bytes = blk_bytes << 1;
                                } else if (run == 3u) {
                                    bytes = (blk_bytes << 1) + blk_bytes;
                                } else if (run == 4u) {
                                    bytes = blk_bytes << 2;
                                } else if (run == 5u) {
                                    bytes = (blk_bytes << 2) + blk_bytes;
                                } else {
                                    bytes = soft_mul(run, blk_bytes);
                                }
                            }
                            found = true;
                            break;
                        }
                    }
                    r = (r + 1u == nrecv) ? 0u : (r + 1u);
                }
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        g_prof.c_carve += rdcyc() - tc0;
                    }
                }
                if (!found) {
                    turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
                    if (!shared) {
                        return done_changed;
                    }
                    break;
                }
                if (shared && turn > 0 && bytes > abi::CHUNK_SIZE - turn) {
                    turn_bytes = abi::CHUNK_SIZE;
                    break;
                }
                BounceArena::Allocation extent;
                if (!bounce_arena.try_alloc(bytes, extent)) {
                    if constexpr (kProfileStream) {
                        if (g_prof.active) {
                            ++g_prof.blk_arena;
                        }
                    }
                    turn_bytes = turn;
                    return done_changed;
                }
                const uint32_t trid = txn_ring.claim_trid();
                Transaction& t = transactions[trid];
                const uint64_t src_addr = st.desc.dram_src_base + st.tp.dram_off[r];
                const uint32_t dst_addr = st.tp.ring_addr[r];
                const uint16_t recv_xy = st.desc.recv_noc_xy[r];
                const uint8_t cur_r = static_cast<uint8_t>(r);

                uint32_t raddr = dst_addr + bytes;
                if (raddr == st.tp.ring_end) {
                    raddr = st.desc.recv_l1_base;
                }
                st.tp.ring_addr[r] = raddr;
                uint32_t doff = st.tp.dram_off[r] + bytes;
                if (st.tp.dram_layer_bytes != 0u && doff == st.tp.dram_end[r]) {
                    doff -= st.tp.dram_layer_bytes;
                }
                st.tp.dram_off[r] = doff;

                const uint32_t new_iss = st.tp.issued[r] + run;
                st.tp.issued[r] = new_iss;
                bool last = false;
                if (new_iss == total) {
                    ++st.tp.done_recv;
                    if (st.tp.done_recv == nrecv) {
                        st.all_issued = true;
                        last = true;
                        carve.state = CARVE_IDLE;
                        ++client.accepted;
                    }
                }
                r = (r + 1u == nrecv) ? 0u : (r + 1u);
                st.tp.next_r = static_cast<uint8_t>(r);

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
                t.stream_blocks = static_cast<uint16_t>(run);
                t.stream_sent_l1_addr = st.desc.recv_sent_l1_addr;
                t.stream_fan = 1u;
                t.stream_noc = st.stream_noc;

                uint32_t td0 = 0;
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        td0 = rdcyc();
                    }
                }
                experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        g_prof.c_dma_issue += rdcyc() - td0;
                    }
                }
                dma.read_started = true;
                ++dma.reads;
                ++client.inflight;
                turn += bytes;
                if (last) {
                    turn_bytes = abi::CHUNK_SIZE;
                    return done_changed;
                }
                if (shared && turn >= abi::CHUNK_SIZE) {
                    turn_bytes = turn;
                    break;
                }
            }
            if (!shared) {
                turn_bytes = 0;
                return done_changed;
            }
            continue;
        }
        bool ready;
        while ((ready = carve_ready(slot))) {
            const uint32_t remaining = carve.cmd.size - carve.off;
            // Don't fragment a <= CHUNK_SIZE command across a turn boundary: yield the turn and emit it whole.
            if (shared && turn > 0 && remaining <= abi::CHUNK_SIZE && remaining > abi::CHUNK_SIZE - turn) {
                turn = abi::CHUNK_SIZE;
                break;
            }
            const uint32_t limit = shared ? (abi::CHUNK_SIZE - turn) & ~(DRAM_ALIGNMENT - 1) : abi::CHUNK_SIZE;
            if (limit == 0) {
                turn = abi::CHUNK_SIZE;
                break;
            }
            const uint32_t payload_bytes = remaining > limit ? limit : remaining;
            BounceArena::Allocation extent;
            if (!bounce_arena.try_alloc(payload_bytes, extent)) {
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        ++g_prof.blk_arena;
                    }
                }
                turn_bytes = turn;
                return done_changed;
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
            if (turn >= abi::CHUNK_SIZE || txn_ring.full()) {
                break;
            }
        }
        // A client with nothing to carve ends its turn and owes nothing.
        if (!ready) {
            turn_bytes = abi::CHUNK_SIZE;
            continue;
        }
        turn_bytes = turn;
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
        uint32_t tr0 = 0;
        if constexpr (kProfileStream) {
            if (g_prof.active) {
                tr0 = rdcyc();
            }
        }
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
        if constexpr (kProfileStream) {
            if (g_prof.active) {
                g_prof.c_ret_poll += rdcyc() - tr0;
            }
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
            if constexpr (kProfileStream) {
                if (g_prof.active && t.stream_recv != 0xFFu) {
                    g_prof.total_cyc = rdcyc() - g_prof.t_start;
                    g_prof.active = 0;
                    volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(l1::PROF_BLOCK_ADDR);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(&g_prof);
                    for (uint32_t i = 0; i < 16; ++i) {
                        dst[i] = src[i];
                    }
                }
            }
        }
        txn_ring.retire();
    }
    return done_changed;
}

// Helper for NOC1 single-receiver CMD_STREAM writes on drisc_service_noc1.elf (kept out-of-line so main()'s
// NIU0 stream path stays identical in register pressure and codegen to drisc_service_noc0.elf).
__attribute__((noinline)) static bool issue_stream_write_noc1(Transaction& t, TransactionRing& txn_ring) {
    if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
        if (noc_try_posted_write_packet_niu<1>(t.l1_addr, t.dst, t.payload_bytes) == 0) {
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
FORCE_INLINE void issue_writes(TransactionRing& txn_ring, DmaInFlight& dma, uint32_t done_changed) {
    uint32_t hw_dma_reads = ~0u;
    while (txn_ring.has_reading()) {
        const uint32_t trid = txn_ring.oldest_reading_trid();
        Transaction& t = transactions[trid];
        if (t.dma_read_pending) {
            if (hw_dma_reads == ~0u) {
                uint32_t tp0 = 0;
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        tp0 = rdcyc();
                    }
                }
                if (dma.read_started) {
                    (void)READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_TRANSFER_ATTRIBUTES_REG_OFFSET);
                    dma.read_started = false;
                }
                DmaTxqStatus_u st;
                st.val = READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_STATUS_REG_OFFSET);
                hw_dma_reads = st.f.num_reads_outstanding;
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        g_prof.c_dma_poll += rdcyc() - tp0;
                    }
                }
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
        if (txn_ring.write_issued_bytes() == 0 && clients[t.client_slot].state == SLOT_DETACHING) {
            t.stream_recv = 0xFFu;
            t.stream_fan = 0u;
            txn_ring.mark_write_issued();
            continue;
        }
        uint32_t tw0 = 0;
        if constexpr (kProfileStream) {
            if (g_prof.active) {
                tw0 = rdcyc();
            }
        }
        if (t.stream_recv != 0xFFu) {
            if (t.stream_fan > 1u) {
                if (!issue_scatter_write(t, txn_ring)) {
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
                const uint32_t n = noc_try_posted_write_packet_niu<0>(t.l1_addr, t.dst, t.payload_bytes);
                if constexpr (kProfileStream) {
                    if (g_prof.active) {
                        g_prof.c_noc_wr += rdcyc() - tw0;
                    }
                }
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
            if constexpr (kProfileStream) {
                if (g_prof.active) {
                    g_prof.c_noc_wr += rdcyc() - tw0;
                }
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
            if constexpr (kProfileStream) {
                if (g_prof.active) {
                    g_prof.c_noc_wr += rdcyc() - tw0;
                }
            }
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
        if constexpr (kProfileStream) {
            if (g_prof.active) {
                g_prof.c_noc_wr += rdcyc() - tw0;
            }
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

// Attach slot s if its request is an ATTACH the kernel has not answered yet, from a client that has not left.
// The host zeroed the doorbell and filled the control page before writing the
// request.
bool try_attach(uint32_t s) {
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
    client.state = SLOT_ATTACHED;
    attached_mask |= 1u << s;
    active_mask |= 1u << s;
    slot.ack = request;
    return true;
}

// One pass over the client slots: attach, notice exits, free drained slots.
// False once no client is left and none is attaching: the kernel stops.
bool scan_slots() {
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

int main() {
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
    command_block->header.build.magic = build_block.magic;
    command_block->header.build.abi_version = build_block.abi_version;
    command_block->header.state = abi::SERVICE_RUNNING;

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
        if constexpr (kProfileStream) {
            if (g_prof.active) {
                ++g_prof.passes;
                const uint32_t t0 = rdcyc();
                uint32_t done_changed = retire_transactions(txn_ring, bounce_arena, dma);
                const uint32_t t1 = rdcyc();
                done_changed |= accept_transactions(txn_ring, bounce_arena, dma);
                const uint32_t t2 = rdcyc();
                issue_writes(txn_ring, dma, done_changed);
                const uint32_t t3 = rdcyc();
                g_prof.c_retire += t1 - t0;
                g_prof.c_accept += t2 - t1;
                g_prof.c_issue += t3 - t2;
                continue;
            }
        }
        uint32_t done_changed = retire_transactions(txn_ring, bounce_arena, dma);
        done_changed |= accept_transactions(txn_ring, bounce_arena, dma);
        issue_writes(txn_ring, dma, done_changed);
    }

    // No client is left, so every transaction retired and every carve is idle.
    // The last done_count publish must land before STOPPED tells the host it may reset the core.
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
    command_block->header.state = abi::SERVICE_STOPPED;
    return 0;
}
