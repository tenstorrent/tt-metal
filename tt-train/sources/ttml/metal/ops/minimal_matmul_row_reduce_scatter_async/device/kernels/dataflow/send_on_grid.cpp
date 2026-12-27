// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include <array>
#include <type_traits>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "dataflow_common.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"

namespace {
namespace fabric_api = tt::tt_fabric::linear::experimental;

// A word of a producer's record in the ready table (mmrs::ProducerRecord).
volatile tt_l1_ptr uint32_t* record_word(uint32_t ready_base, uint32_t producer, uint32_t offset) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        ready_base + (producer * sizeof(mmrs::ProducerRecord)) + offset);
}

volatile tt_l1_ptr uint32_t* ready_counter(uint32_t ready_base, uint32_t producer) {
    return record_word(ready_base, producer, offsetof(mmrs::ProducerRecord, ready));
}

volatile tt_l1_ptr uint32_t* out_base(uint32_t ready_base, uint32_t producer) {
    return record_word(ready_base, producer, offsetof(mmrs::ProducerRecord, out_base));
}

volatile tt_l1_ptr uint32_t* taken_count(uint32_t ready_base, uint32_t producer) {
    return record_word(ready_base, producer, offsetof(mmrs::ProducerRecord, taken));
}

// A producer as the factory writes it into the runtime args: a matmul core that hands its running sums to this sender,
// and its piece of every stripe.
struct ProducerArgs {
    uint32_t noc_x;
    uint32_t noc_y;
    CorePiece piece;
};

// Walks the sender's work unit by unit. A unit is one block of one producer: the tiles whose arrival the same core on
// the next device is told about at once. The outer loop follows the producers' own block order (ring step, M block, N
// block of this direction) and the inner one goes round the producers, so every producer's block j is sent before
// anyone's block j + 1. Empty blocks are skipped, and the last ring step is not sent: it is each device's own stripe.
template <
    uint32_t ring_size,
    uint32_t stripe_tiles,
    uint32_t m_piece_tiles,
    uint32_t M_blocks,
    uint32_t N_blocks,
    uint32_t num_dirs,
    uint32_t dir>
class UnitCursor {
public:
    UnitCursor(const tt_l1_ptr ProducerArgs* producers, uint32_t num_producers, uint32_t ring_index) :
        producers_(producers), num_producers_(num_producers), ring_index_(ring_index) {
        if (num_producers_ == 0 || kUnitsPerProducer == 0) {
            done_ = true;
            return;
        }
        load_block();
        if (!load_unit()) {
            next_unit();
        }
    }

    bool done() const {
        return done_;
    }
    uint32_t producer() const {
        return p_;
    }
    const tt_l1_ptr ProducerArgs& producer_args() const {
        return producers_[p_];
    }
    uint32_t ready_target() const {  // the producer's ready count once it has staged this unit's block
        return j_ + 1;
    }
    const BlockRegion& region() const {
        return region_;
    }
    uint32_t block() const {  // the block's number among all of the producer's blocks, both directions counted
        return block_;
    }
    // Next producer, then next block.
    void next_unit() {
        do {
            if (++p_ == num_producers_) {
                p_ = 0;
                if (++j_ == kUnitsPerProducer) {
                    done_ = true;
                    return;
                }
                load_block();
            }
        } while (!load_unit());
    }

private:
    static constexpr uint32_t kNBlocksInDir = mmrs::blocks_in_direction(N_blocks, num_dirs, dir);
    static constexpr uint32_t kBlocksPerStep = kNBlocksInDir * M_blocks;
    static constexpr uint32_t kUnitsPerProducer = (ring_size - 1) * kBlocksPerStep;

    // Where block j_ of this direction sits in a producer's loops.
    void load_block() {
        if constexpr (kBlocksPerStep != 0) {  // a direction without blocks has none to load
            const uint32_t step = j_ / kBlocksPerStep;
            const uint32_t within = j_ % kBlocksPerStep;
            stripe_ = mmrs::step_stripe(step, ring_index_, ring_size, dir);
            mb_ = within / kNBlocksInDir;
            nb_ = mmrs::nth_block_in_direction(within % kNBlocksInDir, num_dirs, dir);
            block_ = (step * N_blocks * M_blocks) + (mb_ * N_blocks) + nb_;
        }
    }

    // The current producer's region of the block; false if it is empty.
    bool load_unit() {
        region_ =
            block_region<stripe_tiles, m_piece_tiles, M_blocks, N_blocks>(stripe_, mb_, nb_, producers_[p_].piece);
        return !region_.empty();
    }

    const tt_l1_ptr ProducerArgs* producers_;
    uint32_t num_producers_;
    uint32_t ring_index_;
    uint32_t p_ = 0;  // producer
    uint32_t j_ = 0;  // block of this direction, counted over the ring steps
    uint32_t stripe_ = 0;
    uint32_t nb_ = 0;
    uint32_t mb_ = 0;
    uint32_t block_ = 0;
    BlockRegion region_;
    bool done_ = false;
};

using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

// One router packet per L1 slot, with the slot's own header right in front of its payload: a packet leaves as a
// single NOC write and a header is only rewritten once the packet that used it has left.
template <uint32_t tile_size, uint32_t tiles_per_packet, uint32_t header_bytes>
struct SendSlots {
    static constexpr uint32_t kSlotBytes = header_bytes + (tiles_per_packet * tile_size);
    static_assert(sizeof(PACKET_HEADER_TYPE) <= header_bytes);

    uint32_t base;

    uint32_t payload(uint32_t slot) const {
        return base + (slot * kSlotBytes) + header_bytes;
    }
    Header header(uint32_t slot) const {
        return reinterpret_cast<Header>(payload(slot) - sizeof(PACKET_HEADER_TYPE));
    }
    uint32_t packet_bytes(uint32_t slot) const {
        return sizeof(PACKET_HEADER_TYPE) + header(slot)->payload_size_bytes;
    }
};

// A unit's landed increment rides behind at most this many tiles as a flushed semaphore chunk: the neighbour's router
// bumps the counter only after the unit's writes have landed.
constexpr uint32_t kFusedIncMaxTiles = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;

// Points a slot's scatter header at `count` tiles whose addresses are already in it. A nonzero `landed` is a semaphore
// address bumped by 1 in a flushed chunk behind the writes.
template <uint32_t tile_size>
void set_scatter(Header header, uint32_t count, uint64_t landed) {
    using tt::tt_fabric::NocScatterWriteChunkEncoding;
    auto& scatter = header->command_fields.unicast_scatter_write;
    for (uint32_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
        scatter.chunk_size[i] = tile_size;
    }
    uint32_t encoding =
        tt::tt_fabric::expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
    if (landed != 0) {
        // The increment is chunk `count`, and its value travels in the chunk size.
        scatter.noc_address[count] = landed;
        scatter.chunk_size[count] = 1;
        const uint32_t shift = tt::tt_fabric::NOC_SCATTER_CHUNK_ENCODING_BITS * count;
        encoding = (encoding & ~(static_cast<uint32_t>(tt::tt_fabric::NOC_SCATTER_CHUNK_ENCODING_MASK) << shift)) |
                   (NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH << shift);
    }
    scatter.chunk_encoding = static_cast<uint8_t>(encoding);
    scatter.chunk_count = static_cast<uint8_t>(count + (landed != 0 ? 1 : 0));
    header->payload_size_bytes = static_cast<uint16_t>(count * tile_size);
}

// Where the pages of an interleaved DRAM tensor are: they go round the banks, so page p lies p / kBanks pages into its
// bank and the bank starts where page p % kBanks does.
template <uint32_t page_bytes>
struct BankedPages {
    static constexpr uint32_t kBanks = NUM_DRAM_BANKS;
    uint64_t bank_start[kBanks] = {};

    template <typename AddressOf>
    void fill(const AddressOf& address_of) {
        for (uint32_t b = 0; b < kBanks; b++) {
            bank_start[b] = address_of(b);
        }
    }
    uint64_t operator()(uint32_t page) const {
        return bank_start[page % kBanks] + ((page / kBanks) * page_bytes);
    }
};
}  // namespace

// Fabric sender of one link and ring direction, on the sink row's free data mover. It takes the running sums of its
// producers (the matmul cores dealt to its link) and writes them to the same pages of the next device's persistent
// buffer. It reads a batch of packets into L1 slots (headers and destination addresses are filled in as it reads),
// then sends the batch that landed last round while the next one is read. Packets go out through the router
// connection's stateful command buffers, one NOC write per packet.
void kernel_main() {
    constexpr uint32_t tile_size = get_compile_time_arg_val(0);
    constexpr uint32_t tiles_per_packet = get_compile_time_arg_val(1);
    constexpr uint32_t slot_packets = get_compile_time_arg_val(2);
    constexpr uint32_t slot_header_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t N_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t stripe_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t m_piece_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t M_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t N_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t num_dirs = get_compile_time_arg_val(9);
    constexpr uint32_t dir = get_compile_time_arg_val(10);
    constexpr uint32_t ring_size = get_compile_time_arg_val(11);
    constexpr uint32_t go_semaphore_id = get_compile_time_arg_val(12);
    constexpr uint32_t M_block_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t N_block_tiles = get_compile_time_arg_val(14);
    constexpr uint32_t out_cb_blocks = get_compile_time_arg_val(15);
    constexpr uint32_t taken_semaphore_id = get_compile_time_arg_val(16);
    // Blocks are read from the producers' output CBs (otherwise from this device's persistent buffer).
    constexpr bool stage_in_l1 = get_compile_time_arg_val(17) == 1;
    // The buffer may be fresh memory: nobody writes into a device's buffer before it has entered the call.
    constexpr bool start_barrier = get_compile_time_arg_val(18) == 1;
    constexpr uint32_t block_bytes = M_block_tiles * N_block_tiles * tile_size;
    // The slots are split into a filling and a sending half.
    static_assert(slot_packets >= 2 && slot_packets % 2 == 0 && slot_packets <= 32);
    constexpr uint32_t packets_per_batch = slot_packets / 2;  // one half fills while the other half is sent
    constexpr ccl_routing_utils::line_unicast_route_info_t route =
        ccl_routing_utils::get_line_unicast_route_info_from_args<mmrs::kSendScalarCtArgs>();
    constexpr auto buffer_args =
        TensorAccessorArgs<mmrs::kSendScalarCtArgs + ccl_routing_utils::num_line_unicast_args>();
    // A full packet is no more tiles than a landed increment rides behind, so a unit's last packet always takes it.
    static_assert(tiles_per_packet == NOC_SCATTER_WRITE_MIN_CHUNKS && tiles_per_packet == kFusedIncMaxTiles);
    auto next_slot = [](uint32_t slot) { return slot + 1 == slot_packets ? 0 : slot + 1; };

    size_t argidx = 0;
    const uint32_t buffer_addr = get_arg_val<uint32_t>(argidx++);
    // This direction's global semaphore, at the same L1 address on every core of every device.
    const uint32_t landed_sem_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t ring_index = get_arg_val<uint32_t>(argidx++);
    // With start_barrier: its global semaphore, and the sender on the neighbour that writes into this device's
    // buffer over this link.
    const uint32_t barrier_sem_addr = start_barrier ? get_arg_val<uint32_t>(argidx++) : 0;
    const uint32_t barrier_peer_noc_x = start_barrier ? get_arg_val<uint32_t>(argidx++) : 0;
    const uint32_t barrier_peer_noc_y = start_barrier ? get_arg_val<uint32_t>(argidx++) : 0;
    tt::tt_fabric::RoutingPlaneConnectionManager connection;
    tt::tt_fabric::common::experimental::open_connections(connection, 1, argidx);
    const uint32_t num_producers = get_arg_val<uint32_t>(argidx++);
    const auto* producers = reinterpret_cast<const tt_l1_ptr ProducerArgs*>(get_arg_addr(argidx));

    const auto buffer = TensorAccessor(buffer_args, buffer_addr, tile_size);
    // A tile's address by its page of the persistent buffer: read from ours (DRAM staging), written to the same page
    // on the neighbour.
    auto local_address = [&](uint32_t page) { return buffer.get_noc_addr(page); };
    auto neighbour_address = [&](uint32_t page) { return buffer.get_noc_addr(page, 0, edm_to_local_chip_noc); };
    static_assert(!buffer_args.is_sharded && buffer_args.is_dram && buffer_args.get_aligned_page_size() == tile_size);
    BankedPages<tile_size> local_pages;
    BankedPages<tile_size> neighbour_pages;
    local_pages.fill(local_address);
    neighbour_pages.fill(neighbour_address);
    const uint32_t ready_base = CircularBuffer(mmrs::kReadyTableCb).get_write_ptr();
    using Slots = SendSlots<tile_size, tiles_per_packet, slot_header_bytes>;
    constexpr uint32_t kAlign = NOC_DRAM_READ_ALIGNMENT_BYTES;
    // The factory lays the slots out in alignment units of its own: they have to be the DRAM read's.
    static_assert(slot_header_bytes % kAlign == 0 && Slots::kSlotBytes % kAlign == 0);
    const Slots slots{.base = (CircularBuffer(mmrs::kSendSlotsCb).get_write_ptr() + kAlign - 1) & ~(kAlign - 1)};

    // Every producer's record starts from zero and is then published through the producer's go semaphore: from then on
    // the producer bumps `ready` in it for every block it stages.
    for (uint32_t p = 0; p < num_producers; p++) {
        *ready_counter(ready_base, p) = 0;
        *out_base(ready_base, p) = 0;
        *taken_count(ready_base, p) = 0;
    }
    const uint32_t go_sem_addr = get_semaphore(go_semaphore_id);
    const uint32_t taken_sem_addr = get_semaphore(taken_semaphore_id);
    for (uint32_t p = 0; p < num_producers; p++) {
        noc_inline_dw_write(
            get_noc_addr(producers[p].noc_x, producers[p].noc_y, go_sem_addr),
            ready_base + (p * sizeof(mmrs::ProducerRecord)));
    }

    auto route_header = [&](Header header) {
        if constexpr (std::is_base_of_v<tt::tt_fabric::HybridMeshPacketHeader, PACKET_HEADER_TYPE>) {
            fabric_set_unicast_route(
                reinterpret_cast<volatile tt::tt_fabric::HybridMeshPacketHeader*>(header),
                route.dst_chip_id,
                route.dst_mesh_id);
        }
    };
    // A slot's header stands as a full packet: only its tile addresses change from packet to packet. The few packets
    // that differ rewrite the rest, and the next packet in that slot puts it back.
    for (uint32_t s = 0; s < slot_packets; s++) {
        fabric_api::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::None>(
            slots.header(s), 1, nullptr, 0);
        route_header(slots.header(s));
        set_scatter<tile_size>(slots.header(s), tiles_per_packet, 0);
    }

    auto& router = connection.get(0).sender;
    // The plain NOC writes below (the taken counts) leave the router's stateful write alone only on dedicated NOCs.
    static_assert(noc_mode == DM_DEDICATED_NOC);
    router.setup_stateful_send_cmd_bufs();
    uint32_t free_router_slots = 0;
    auto send_packet = [&](uint32_t header_addr, uint32_t bytes) __attribute__((always_inline)) {
        while (free_router_slots == 0) {
            free_router_slots = router.get_num_free_write_slots();
        }
        router.send_current_slot_stateful_non_blocking_from_address(header_addr, bytes);
        --free_router_slots;
    };

    if constexpr (start_barrier) {
        // Tell the sender that writes into this device's buffer over this link that the device is in the call,
        // and wait for the same word from it before writing into its device's buffer.
        Header barrier_header = PacketHeaderPool::allocate_header(1);
        fabric_api::fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            barrier_header, 1, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0u, 1u});
        route_header(barrier_header);
        barrier_header->command_fields.unicast_seminc.noc_address =
            safe_get_noc_addr(barrier_peer_noc_x, barrier_peer_noc_y, barrier_sem_addr, edm_to_local_chip_noc);
        send_packet(reinterpret_cast<uint32_t>(barrier_header), sizeof(PACKET_HEADER_TYPE));
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem_addr), 1);
    }

    using Cursor = UnitCursor<ring_size, stripe_tiles, m_piece_tiles, M_blocks, N_blocks, num_dirs, dir>;
    Cursor cursor(producers, num_producers, ring_index);
    // Only units ending in this batch need a producer acknowledgement after the read barrier.
    std::array<uint32_t, stage_in_l1 ? packets_per_batch : 1> completed_producers;
    uint32_t num_completed = 0;
    uint32_t odd_slots = 0;  // slots whose header is not the standing one
    uint32_t read_slot = 0;
    uint32_t send_slot = 0;

    // The unit being read. Its tiles go row after row of the block's region and a tile's page steps with it.
    uint32_t tiles_left = 0;  // 0: the cursor's unit has not been started
    uint32_t row_left = 0;    // tiles left in the row
    uint32_t cols = 0;
    uint32_t page = 0;
    uint32_t row_step = 0;  // from a row's last tile to the next row's first
    uint32_t source = 0;    // L1 staging: where the next tile is in the producer's output CB
    uint32_t source_x = 0;
    uint32_t source_y = 0;

    // Reads up to a batch of packets into the free slots and fills in their headers, stopping at a unit whose block
    // its producer has not staged yet.
    auto read_batch = [&]() __attribute__((always_inline)) -> uint32_t {
        uint32_t issued = 0;
        while (issued < packets_per_batch) {
            if (tiles_left == 0) {
                if (cursor.done()) {
                    break;
                }
                invalidate_l1_cache();
                if (*ready_counter(ready_base, cursor.producer()) < cursor.ready_target()) {
                    break;
                }
                const BlockRegion& region = cursor.region();
                cols = region.cols;
                tiles_left = region.rows * cols;
                row_left = cols;
                page = (region.row0 * N_tiles) + region.col0;
                row_step = N_tiles + 1 - cols;
                if constexpr (stage_in_l1) {
                    // The producer writes its output CB's address next to its first ready: wait until that has landed
                    // too. Compute fills the CB's blocks in turn, so the block's number gives its place.
                    volatile tt_l1_ptr uint32_t* base = out_base(ready_base, cursor.producer());
                    while (*base == 0) {
                        invalidate_l1_cache();
                    }
                    source = *base + ((cursor.block() % out_cb_blocks) * block_bytes);
                    source_x = cursor.producer_args().noc_x;
                    source_y = cursor.producer_args().noc_y;
                }
            }
            const Header header = slots.header(read_slot);
            auto& scatter = header->command_fields.unicast_scatter_write;
            const uint32_t count = tiles_left < tiles_per_packet ? tiles_left : tiles_per_packet;
            uint32_t l1 = slots.payload(read_slot);
            if constexpr (stage_in_l1) {
                // A row of the region is contiguous in the producer's CB, so it is read in runs; the CB's rows are a
                // full block wide.
                static_assert(tiles_per_packet == 2);
                scatter.noc_address[0] = neighbour_pages(page);
                if (count == 2 && row_left >= 2) {
                    noc_async_read(get_noc_addr(source_x, source_y, source), l1, 2 * tile_size);
                    scatter.noc_address[1] = neighbour_pages(page + 1);
                    page += 2;
                    source += 2 * tile_size;
                    row_left -= 2;
                } else {
                    // A single tile ends the unit. A second tile, if present, starts a new row.
                    noc_async_read(get_noc_addr(source_x, source_y, source), l1, tile_size);
                    page += row_step;
                    source += (N_block_tiles + 1 - cols) * tile_size;
                    row_left = cols;
                    if (count == 2) {
                        noc_async_read(get_noc_addr(source_x, source_y, source), l1 + tile_size, tile_size);
                        scatter.noc_address[1] = neighbour_pages(page);
                        ++page;
                        source += tile_size;
                        --row_left;
                    }
                }
                if (row_left == 0) {
                    row_left = cols;
                    page += row_step - 1;
                    source += (N_block_tiles - cols) * tile_size;
                }
            } else {  // tile by tile from our persistent buffer
                for (uint32_t i = 0; i < count; ++i, l1 += tile_size) {
                    scatter.noc_address[i] = neighbour_pages(page);
                    noc_async_read_one_packet(local_pages(page), l1, tile_size);
                    if (--row_left == 0) {
                        row_left = cols;
                        page += row_step;
                    } else {
                        ++page;
                    }
                }
            }
            tiles_left -= count;
            const uint32_t slot_bit = 1U << read_slot;
            uint64_t landed_inc = 0;
            if (tiles_left == 0) {
                // The unit's last packet tells the same core on the next device that its running sum has landed.
                const auto& producer = cursor.producer_args();
                landed_inc = safe_get_noc_addr(producer.noc_x, producer.noc_y, landed_sem_addr, edm_to_local_chip_noc);
                if constexpr (stage_in_l1) {  // and the producer is told once the block is out of its CB
                    completed_producers[num_completed++] = cursor.producer();
                }
                cursor.next_unit();
            }
            if (count != tiles_per_packet || landed_inc != 0) {
                set_scatter<tile_size>(header, count, landed_inc);
                odd_slots |= slot_bit;
            } else if ((odd_slots & slot_bit) != 0) {
                set_scatter<tile_size>(header, tiles_per_packet, 0);
                odd_slots &= ~slot_bit;
            }
            read_slot = next_slot(read_slot);
            ++issued;
        }
        return issued;
    };

    // Each round sends the batch that landed last round while the next one is read into the slots sent before.
    uint32_t landed = 0;
    while (true) {
        // The slots read next were sent last round: their packets must have left L1.
        noc_async_writes_flushed();
        if (landed == 0) {
            if (cursor.done()) {
                break;
            }
            // Nothing to send and nothing to read: wait for the next unit's block to be staged.
            noc_semaphore_wait_min(ready_counter(ready_base, cursor.producer()), cursor.ready_target());
        }
        const uint32_t in_flight = read_batch();
        for (uint32_t n = landed; n > 0; --n) {
            send_packet(reinterpret_cast<uint32_t>(slots.header(send_slot)), slots.packet_bytes(send_slot));
            send_slot = next_slot(send_slot);
        }
        noc_async_read_barrier();
        if constexpr (stage_in_l1) {
            // This round's reads are in, so a block whose last packet was among them is out of its producer's CB: the
            // producer is told by copying its taken count into its `taken` semaphore.
            for (uint32_t i = 0; i < num_completed; ++i) {
                const uint32_t p = completed_producers[i];
                volatile tt_l1_ptr uint32_t* taken = taken_count(ready_base, p);
                *taken = *taken + 1;
                noc_async_write(
                    reinterpret_cast<uint32_t>(taken),
                    get_noc_addr(producers[p].noc_x, producers[p].noc_y, taken_sem_addr),
                    sizeof(uint32_t));
            }
            num_completed = 0;
        }
        landed = in_flight;
    }

    if constexpr (start_barrier) {
        // Only this call's count: the neighbour may already have sent the next call's.
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(barrier_sem_addr), -1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    tt::tt_fabric::common::experimental::close_connections(connection);
    noc_async_write_barrier();
}
