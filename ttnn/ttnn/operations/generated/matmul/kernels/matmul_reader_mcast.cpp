// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul strip reader of the multicast regime: block operation `load_operand_blocks` for ONE operand, its strips
// multicast across the clusters that share them.
//
// The multicast regime gives each cluster one block of the output (block_m_groups x block_n_groups rounds of the
// shared regime's round_m x round_n units); clusters on one cluster-grid column share a's rows (the same M block),
// clusters on one row share b's columns (the same N block). Two instances of this kernel run per cluster, one thread
// each: one fills `strip` with a's union chunks (operand 0: (round_m * sub_block_m) x k_block_tiles tiles,
// row-major), the other with b's (operand 1: k_block_tiles x (round_n * sub_block_n)). The ring is the shared
// regime's STRIDED -> ALL ring with one producer, so every NEO sees every chunk and indexes its own rows / columns;
// the compute kernel and the writer are the shared regime's.
//
// Every cluster of a group walks the same chunk sequence (the same number of rounds and K-chunks), so chunk c sits
// at the same ring address on every member. Chunk c is injected by member c % group of the multicast channel
// (rotating senders, `ttnn.Mcast`): the injector reads it from DRAM into its own slot and multicasts it into the
// members' identical slots; the others signal that their slot is free and wait for it. A strip the host does not
// share (a strip of a few tiles costs less to re-read than a handshake; an absent channel, `strip.active == false`)
// is read by every cluster itself.
//
// Stationary strip (`stationary`): the block's whole strip of this operand (a: block_m_groups * round_m * sub_block_m
// rows x Kt; b: Kt x block_n_groups * round_n * sub_block_n columns) is read and multicast once, as num_k_blocks
// chunks back to back in a ring that holds them all, and never again: the NEOs index it on every round of the block
// and pop it at the end.
//
// Read-ahead: the injector of chunk c + 1 issues its DRAM reads before it waits for chunk c. A member that does not
// inject c acks c's slot (as receive() does), then, if it injects c + 1, reserves c + 1's slot too (the ring holds
// IN_BUFFER_DEPTH = 2 chunks: that waits until its NEOs popped chunk c - 1), issues c + 1's reads into it, and only
// then waits for c's flag; when c lands it pushes c, barriers and sends c + 1. The chain's period per chunk drops
// from (read + handshake + multicast) toward (handshake + multicast). Not for c + 1 = 1: every group reads its chunk
// 0 at once, which saturates DRAM, and chunk 1's reads would only delay chunk 0.
//
// Helper bypass: ReceiverPipe::receive(round) acks the slot and waits for the flag in one call; the read-ahead
// needs work between the two (issue reads after the ack, before the wait), and the pipe has no split API. The
// SplitReceiver below rebuilds the same two halves from the channel's own bindings and coordinates (the same
// semaphores, the same sender selection), so the wire protocol is unchanged.
//
// Ring protocol: explicit sync (the host lists `strip` in disable_dfb_implicit_sync_for): reserve a whole chunk, fill
// it (DRAM reads on this reader's read id, then a barrier; or the multicast), push. A multicast cannot carry a
// transaction id; it reuses the sticky tag, which this kernel sets to its write id before its first transfer and
// hands back as 0 at exit, so no transfer here is ever counted for a ring. Both ids are user ids (a: 4 / 5,
// b: 3 / 6).

// Two flights: two chunks of a shared strip in flight at once. With one multicast channel a strip has one Flag
// data-ready cell per member, so a member can ack chunk c + 1 only after c's flag has landed and been cleared, and the
// injector of c + 1 multicasts only after every ack: the chain runs ack -> multicast -> flag -> ack, one chunk at a
// time, and the injector's read of c + 1 has one chunk's window. The host attaches a second channel to the strip
// (`<STRIP>_odd`, its own data-ready and consumer-ready semaphores) where the strip has at least TWO_FLIGHT_MIN_CHUNKS
// chunks a cluster: chunk c travels on channel c % 2. At chunk c a member launches c + 1 as soon as c + 1's ring slot
// is free (its NEOs popped the chunk that last used it), BEFORE it completes c: it acks c + 1 to c + 1's injector or,
// if it injects c + 1, issues c + 1's DRAM reads (the read-ahead above). Then it completes c (multicast c if it injects
// c, else wait for c's flag on channel c % 2) and pushes c. The ring push stays in order (c before c + 1); the NEOs
// consume in order. Two flights need a third slot beside the one the NEOs are on: a streamed ring of STREAM_DEPTH (3)
// chunks (the host), or a stationary ring (it holds the whole strip).
// Why two flags suffice: a member acks c + 2 (channel c % 2 again) only at chunk c + 1, after it cleared c's flag, so a
// flag cell never holds two chunks; a sender's consumer-ready cell sees c + group's acks only after c's flag landed
// everywhere, i.e. after the sender reset the cell for c. Injectors stay member c % group (each channel rotates over
// the whole group and is driven with the absolute chunk index), so consecutive chunks still come from different
// members.
// Two flights on a ring of 2 chunks lose (the injector of c waits for c + 1's slot before it sends c, stalling every
// NEO for a multicast), and on a strip of two chunks a cluster they lose (chunk 1 is not read ahead, so there is
// nothing to overlap): there the host attaches no odd channel and the one-flight loop below runs.
// Helper bypass: as for the read-ahead, SplitReceiver rebuilds ReceiverPipe::receive's two halves (ack, wait) for each
// channel; the sender is the helper's own send().

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "matmul_mcast_args.hpp"

namespace inject_ahead {
namespace mk = dataflow_kernel_lib;

template <typename Pipe>
struct ReceiverTraits;
template <
    typename D,
    bool PRE,
    typename Cr,
    mk::DataReadySignal SIG,
    uint32_t N,
    typename Coords>
struct ReceiverTraits<mk::detail::ReceiverPipeImpl<D, PRE, Cr, SIG, N, Coords>> {
    using DataReady = D;
    using ConsumerReady = Cr;
    using Coordinates = Coords;
    static constexpr bool pre_handshake = PRE;
    static constexpr mk::DataReadySignal signal = SIG;
    static constexpr uint32_t num_senders = N;
};

// ReceiverPipe::receive(round), cut in two: ack(round) (this member's slot is free, to the round's sender), then
// wait(round) (the round's data-ready signal). ack(c); wait(c) is receive(c).
template <typename Channel, typename Runtime>
class SplitReceiver {
    using T = ReceiverTraits<typename Channel::ReceiverPipeType>;

public:
    explicit SplitReceiver(const Noc& noc) :
        noc_(noc),
        data_ready_(mk::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(mk::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()),
        coords_(Runtime::coordinates(Channel::runtime_layout.sender_coordinates)) {}

    void ack(uint32_t round) {
        if constexpr (T::pre_handshake) {
            const uint32_t i = round % T::num_senders;
            consumer_ready_.up(
                noc_,
                coords_[mk::mcast_wire::SENDER_COORD_WORDS * i + mk::mcast_wire::SENDER_X],
                coords_[mk::mcast_wire::SENDER_COORD_WORDS * i + mk::mcast_wire::SENDER_Y],
                1);
        }
    }
    void wait(uint32_t round) {
        if constexpr (T::signal == mk::DataReadySignal::Counter) {
            data_ready_.wait_min(round + 1);
        } else {
            data_ready_.wait(VALID);
            data_ready_.set(INVALID);
        }
    }

private:
    Noc noc_;
    decltype(mk::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(mk::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
    typename T::Coordinates coords_;
};

// SenderPipe::send() on a transaction id of the caller's.
// Helper bypass: SenderPipe::send() fences its source with wait_write_sources_read(), which is async_writes_flushed
// on trid 0 (pipe_common.hpp). On Quasar a transaction id's outstanding counters are the cluster's, not the hart's (a
// hart that issued nothing sees another hart's count on an id), so a reader whose multicasts carry its own sticky tag
// TRID must fence on TRID: trid 0 would neither cover its own multicast nor stay clear of the other reader's. Same
// wire protocol as send() for a rotating Flag channel with the pre-handshake (the only kind this op attaches): wait
// for the acks, multicast the payload (linked), publish VALID and multicast the flag, wait until the NoC has read
// every source of this reader's tag, reset the flag cell.
template <typename Pipe>
struct SenderTraits;
template <
    uint8_t NOC_ID,
    typename D,
    bool PRE,
    typename Cr,
    mk::DataReadySignal SIG,
    bool ROT,
    mk::SenderMcastMode MODE,
    uint32_t MAXR>
struct SenderTraits<mk::detail::SenderPipeImpl<NOC_ID, D, PRE, Cr, SIG, ROT, MODE, MAXR>> {
    using DataReady = D;
    using ConsumerReady = Cr;
};

template <typename Channel, typename Runtime, uint32_t TRID>
class TridSender {
    static_assert(Channel::pre_handshake && Channel::rotating && Channel::signal == mk::DataReadySignal::Flag,
                  "TridSender rebuilds the rotating Flag send with the pre-handshake only");
    using T = SenderTraits<typename Channel::SenderPipeType>;
    static constexpr uint32_t CAP = Channel::rectangle_capacity ? Channel::rectangle_capacity : 1;

public:
    explicit TridSender(const Noc& noc) :
        noc_(noc),
        data_ready_(mk::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(mk::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) {
        constexpr auto L = Channel::runtime_layout;
        num_ = CAP == 1 ? 1u : Runtime::read(L.rectangle_count);
        ack_ = Channel::ack_count != mk::ACK_EQUALS_FANOUT ? Channel::ack_count : Runtime::read(L.ack);
        for (uint32_t i = 0; i < num_; ++i) {
            const uint32_t base = L.rectangles + i * L.rectangle_stride;
            auto& r = rects_[i];
            r.sx = Runtime::read(base + L.rectangle_bounds + mk::mcast_wire::SX);
            r.sy = Runtime::read(base + L.rectangle_bounds + mk::mcast_wire::SY);
            r.ex = Runtime::read(base + L.rectangle_bounds + mk::mcast_wire::EX);
            r.ey = Runtime::read(base + L.rectangle_bounds + mk::mcast_wire::EY);
            if constexpr (L.rectangle_remote == mk::mcast_wire::OMITTED) {
                r.remote = Channel::remote_count;
            } else {
                r.remote = Runtime::read(base + L.rectangle_remote);
            }
            if constexpr (mk::mcast_wire::concrete(Channel::sender_mcast_mode)) {
                r.local = Channel::sender_mcast_mode == mk::SenderMcastMode::LocalCopy;
            } else {
                r.local = static_cast<mk::SenderMcastMode>(Runtime::read(base + L.rectangle_mode)) ==
                          mk::SenderMcastMode::LocalCopy;
            }
        }
    }
    // src == dst always (a chunk sits at the same slot address on every member): no loopback, no local copy.
    void send(uint32_t slot, uint32_t size) {
        consumer_ready_.wait(ack_);
        consumer_ready_.set(0);
        for (uint32_t i = 0; i < num_; ++i) {
            const auto& r = rects_[i];
            if (r.local) {
                continue;
            }
            const typename noc_traits_t<UnicastEndpoint>::src_args_type src_args{.addr = slot};
            const typename noc_traits_t<MulticastEndpoint>::dst_args_mcast_type dst_args{r.sx, r.sy, r.ex, r.ey, slot};
            noc_.async_write_multicast<NocOptions::DEFAULT>(
                UnicastEndpoint{}, MulticastEndpoint{}, size, r.remote, src_args, dst_args, /*linked=*/true);
            data_ready_.set(VALID);
            data_ready_.template set_multicast<NocOptions::DEFAULT>(noc_, r.sx, r.sy, r.ex, r.ey, r.remote, false);
        }
        noc_.template async_writes_flushed<NocOptions::TXN_ID>({.trid = TRID});
        data_ready_.set(INVALID);
    }

private:
    struct Rect {
        uint32_t sx, sy, ex, ey, remote;
        bool local;
    };
    Noc noc_;
    decltype(mk::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(mk::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
    Rect rects_[CAP];
    uint32_t num_ = 0;
    uint32_t ack_ = 0;
};
}  // namespace inject_ahead

#define TF_PASTE_(a, b) a##b
#define TF_PASTE(a, b) TF_PASTE_(a, b)
#define STRIP_ODD TF_PASTE(STRIP, _odd)  // the strip's second channel: odd chunks

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    const uint32_t first_unit = get_arg(args::first_unit);
    constexpr uint32_t operand = get_arg(args::operand);  // 0: a's rows (in0), 1: b's columns (in1)
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t sm = get_arg(args::sub_block_m);
    constexpr uint32_t sn = get_arg(args::sub_block_n);
    constexpr uint32_t kb = get_arg(args::k_block_tiles);
    constexpr uint32_t num_k_blocks = get_arg(args::num_k_blocks);
    constexpr uint32_t rm = get_arg(args::round_m);
    constexpr uint32_t rn = get_arg(args::round_n);
    constexpr uint32_t m_blocks = get_arg(args::m_blocks);
    constexpr uint32_t n_blocks = get_arg(args::n_blocks);
    constexpr uint32_t bmg = get_arg(args::block_m_groups);  // rounds of a cluster's block along M
    constexpr uint32_t bng = get_arg(args::block_n_groups);  // rounds of a cluster's block along N
    constexpr uint32_t Mt = get_arg(args::Mt);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Nt = get_arg(args::Nt);
    constexpr uint32_t b_image_tiles = get_arg(args::b_image_tiles);
    constexpr bool transpose_a = get_arg(args::transpose_a) != 0;  // a stored [..., K, M]
    constexpr uint32_t a_mt = get_arg(args::a_mt);                // M tiles of one matrix of a
    constexpr bool transpose_b = get_arg(args::transpose_b) != 0;  // b stored [..., N, K]
    // b's pages: the product's tile (k, n) of a matrix of b is at k * b_row_stride + n * b_col_stride from it (with
    // transpose_b the stored tile (n, k), which the matmul unpacker transposes).
    constexpr uint32_t b_row_stride = transpose_b ? 1 : Nt;
    constexpr uint32_t b_col_stride = transpose_b ? Kt : 1;
    static_assert(rm * rn == C, "a round is C units");
    constexpr bool stationary = get_arg(args::stationary) != 0;  // this strip is read once for the block
    static_assert(operand <= 1, "operand 0 (a) or 1 (b)");

    // A chunk: rows x cols tiles, row-major in the ring. b: page (r, c) = base + r * b_row_stride + c * b_col_stride.
    // a: the product's tile (tile row base + r of M, K tile c), at `a_page` (as matmul_reader.cpp: a's own tile, or
    // with transpose_a the stored tile (c, row) of the row's matrix, which the compute kernel transposes).
    // A stationary chunk spans the block's rows of a (bmg rounds along M) or columns of b (bng along N).
    constexpr uint32_t rows = operand == 0 ? (stationary ? bmg : 1) * rm * sm : kb;
    constexpr uint32_t cols = operand == 0 ? kb : (stationary ? bng : 1) * rn * sn;
    constexpr uint32_t chunk = rows * cols;
    auto page_of = [](uint32_t base, uint32_t r, uint32_t c) __attribute__((always_inline)) {
        if constexpr (operand == 1) {
            return base + r * b_row_stride + c * b_col_stride;
        } else if constexpr (transpose_a) {
            const uint32_t row = base + r;
            return (row / a_mt) * a_mt * Kt + c * a_mt + row % a_mt;
        } else {
            return (base + r) * Kt + c;
        }
    };

    constexpr auto strip = MCAST_ARRAY_ARGS(STRIP);  // the host's define: this reader's channel (strip_a / strip_b)
    constexpr auto strip_odd = MCAST_ARRAY_ARGS(STRIP_ODD);  // the second channel: odd chunks (absent: one flight)
    DataflowBuffer ring(dfb::strip);
#if defined(STRIP_HI)
    // A stationary strip over two rings (one ring caps at 1 MiB - 16 B): chunks [0, STRIP_HI) in `strip`, chunks
    // [STRIP_HI, num_k_blocks) in `strip_hi`. Both rings are reserved whole up front (fresh, nothing to wait for) and
    // pushed chunk by chunk in order; a chunk's slot is at the same address on every member.
    static_assert(stationary, "two rings hold a stationary strip");
    constexpr uint32_t lo_chunks = STRIP_HI;
    static_assert(lo_chunks > 0 && lo_chunks < num_k_blocks, "both rings hold chunks");
    DataflowBuffer ring_hi(dfb::strip_hi);
#define IS_HI(c) ((c) >= lo_chunks)
#else
#define IS_HI(c) false
#endif
    Noc noc;
    const auto src = TensorAccessor(tensor::src);
    // Each reader's DRAM reads (and their barrier) on an id of their own, and its multicasts and handshake writes
    // (the sticky write tag, and the send fence) on another. A transaction id's counters are the cluster's: on one
    // shared id (0) a reader's read barrier would also wait for the acks of its own and the other reader's
    // multicasts, and each send fence for the other reader's. The writer stores on 1 + w_id (W <= 2: ids 1, 2); 0 is
    // left to the handshake atomics. (Reads alone on ids of their own, with the multicasts on 0, are slower.)
    constexpr uint32_t rd_trid = operand == 0 ? 4 : 3;
    constexpr uint32_t wr_trid = operand == 0 ? 5 : 6;
    static_assert(rd_trid <= USER_TXN_ID_MAX && wr_trid <= USER_TXN_ID_MAX, "user transaction ids");
    constexpr NocOptVals user_txn = {.trid = rd_trid};
    // Untagged transfers (the multicast, the handshake's semaphore writes) take the sticky tag: make it the user id.
    noc_async_read_set_trid(rd_trid, noc.get_noc_id());
    noc_async_write_set_trid(wr_trid, noc.get_noc_id());

    // Origin of the union strip of the round that starts at `unit` (a: its first tile row of M; b: its first tile):
    // units are numbered in groups of rm x rn (rounds), rounds in blocks of bmg x bng (a cluster's block), both
    // M-fastest; blocks M-fastest, then N, then the image (matmul_program_artifacts.unit_origin).
    auto base_of = [&](uint32_t unit) __attribute__((always_inline)) {
        constexpr uint32_t gm_blocks = m_blocks / rm;
        constexpr uint32_t gn_blocks = n_blocks / rn;
        const uint32_t g = unit / (rm * rn);
        const uint32_t block = g / (bmg * bng);
        const uint32_t local = g % (bmg * bng);
        const uint32_t gm = (block % (gm_blocks / bmg)) * bmg + local % bmg;
        const uint32_t gn = ((block / (gm_blocks / bmg)) % (gn_blocks / bng)) * bng + local / bmg;
        const uint32_t image = block / ((gm_blocks / bmg) * (gn_blocks / bng));
        if constexpr (operand == 0) {
            return image * Mt + gm * rm * sm;  // a tile row of the product's M
        } else {
            return image * b_image_tiles + gn * rn * sn * b_col_stride;
        }
    };

    // Issue the reads of chunk `k_block` of the strip at `base` into the slot `delta` bytes past the write pointer
    // (0: the reserved slot; the next slot, wrapping, for a read-ahead). The caller barriers.
    auto issue_chunk_to = [&](auto& dst, uint32_t base, uint32_t k_block, uint32_t delta) __attribute__((always_inline)) {
        const uint32_t stride = ring.get_stride_size();
        const uint32_t tile_bytes = ring.get_entry_size();
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t page = operand == 0 ? page_of(base, r, k_block * kb + c) : page_of(base, k_block * kb + r, c);
                noc.async_read<NocOptions::TXN_ID>(
                    src, dst, tile_bytes, {.page_id = page},
                    {.offset_bytes = delta + (r * cols + c) * stride}, user_txn);
            }
        }
    };
    auto issue_chunk = [&](uint32_t base, uint32_t k_block, uint32_t delta) __attribute__((always_inline)) {
        issue_chunk_to(ring, base, k_block, delta);
    };
    auto read_chunk = [&](uint32_t base, uint32_t k_block) __attribute__((always_inline)) {
        issue_chunk(base, k_block, 0);
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
    };

    // A stationary strip is walked once, from the block's first round (its first row / column).
    const uint32_t rounds = stationary ? 1 : (num_units + C - 1) / C;
    // Generic in the channel, so an absent channel's pipes are never instantiated.
    auto run = [&](const auto& channel, const auto& odd) __attribute__((always_inline)) {
        using Channel = std::decay_t<decltype(channel)>;
        using Odd = std::decay_t<decltype(odd)>;
        constexpr bool two_flights = [] {
            if constexpr (Channel::active && Odd::active) {
                return inject_ahead::ReceiverTraits<typename Channel::ReceiverPipeType>::num_senders >= 2;
            } else {
                return false;
            }
        }();
#if defined(STRIP_HI)
        static_assert(!Channel::active || two_flights, "a two-ring strip runs the two-flight loop");
#endif
        if constexpr (Channel::active) {
            // Two chunks in flight need a third slot (the one the NEOs are on): a streamed ring of 3 chunks, or a
            // stationary ring (it holds the whole strip and frees nothing before the end). Otherwise one flight.
            bool flights = false;
            if constexpr (two_flights) {
                flights = stationary || ring.get_local_size_bytes() >= 3 * chunk * ring.get_stride_size();
            }
            if (flights) {
                if constexpr (two_flights) {
                    using RuntimeE = MCAST_ARRAY_RUNTIME(STRIP);
                    using RuntimeO = MCAST_ARRAY_RUNTIME(STRIP_ODD);
                    const uint32_t total = rounds * num_k_blocks;
                    const uint32_t chunk_bytes = chunk * ring.get_stride_size();
                    const uint32_t ring_base = ring.get_write_ptr();
                    const uint32_t ring_end = ring_base + ring.get_local_size_bytes();
                    const bool two_slots = ring.get_local_size_bytes() >= 2 * chunk_bytes;
                    auto base_of_chunk = [&](uint32_t c) __attribute__((always_inline)) {
                        return base_of(first_unit + (c / num_k_blocks) * C);
                    };
                    inject_ahead::SplitReceiver<Channel, RuntimeE> rx_even(noc);
                    inject_ahead::SplitReceiver<Odd, RuntimeO> rx_odd(noc);
                    // Chunk c's multicast on channel c % 2, fenced on this reader's write id (TridSender).
                    auto send_c = [&](uint32_t c, uint32_t slot, uint32_t bytes) __attribute__((always_inline)) {
                        if (c & 1u) {
                            inject_ahead::TridSender<Odd, RuntimeO, wr_trid>(noc).send(slot, bytes);
                        } else {
                            inject_ahead::TridSender<Channel, RuntimeE, wr_trid>(noc).send(slot, bytes);
                        }
                    };
                    auto injects = [&](uint32_t c) __attribute__((always_inline)) {
                        return (c & 1u) ? odd.should_send(c) : channel.should_send(c);
                    };
                    auto ack = [&](uint32_t c) __attribute__((always_inline)) {
                        if (c & 1u) {
                            rx_odd.ack(c);
                        } else {
                            rx_even.ack(c);
                        }
                    };
#if defined(STRIP_HI)
                    // Chunk c's ring and its offset past that ring's write pointer: every chunk before c in the same
                    // ring has been pushed when c is completed; c + 1 is read ahead one slot past c, or at the start
                    // of `strip_hi` when c is the last chunk of `strip`.
                    (void)two_slots;
                    (void)ring_end;
                    ring.reserve_back(lo_chunks * chunk);
                    ring_hi.reserve_back((num_k_blocks - lo_chunks) * chunk);
                    auto issue_at = [&](uint32_t c, uint32_t delta) __attribute__((always_inline)) {
                        if (IS_HI(c)) {
                            issue_chunk_to(ring_hi, base_of_chunk(c), c % num_k_blocks, delta);
                        } else {
                            issue_chunk_to(ring, base_of_chunk(c), c % num_k_blocks, delta);
                        }
                    };
                    auto write_ptr_of = [&](uint32_t c) __attribute__((always_inline)) {
                        return IS_HI(c) ? ring_hi.get_write_ptr() : ring.get_write_ptr();
                    };
                    auto push_of = [&](uint32_t c) __attribute__((always_inline)) {
                        if (IS_HI(c)) {
                            ring_hi.push_back(chunk);
                        } else {
                            ring.push_back(chunk);
                        }
                    };
                    bool ahead = false;
                    for (uint32_t c = 0; c < total; ++c) {
                        const bool inj = injects(c);
                        if (!ahead) {
                            if (inj) {
                                issue_at(c, 0);
                            } else {
                                ack(c);
                            }
                        }
                        ahead = false;
                        if (c + 1 < total) {
                            const bool inj1 = injects(c + 1);
                            if (!inj1 || c > 0) {
                                if (inj1) {
                                    issue_at(c + 1, IS_HI(c + 1) == IS_HI(c) ? chunk_bytes : 0);
                                } else {
                                    ack(c + 1);
                                }
                                ahead = true;
                            }
                        }
                        if (inj) {
                            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                            send_c(c, write_ptr_of(c), chunk_bytes);
                        } else if (c & 1u) {
                            rx_odd.wait(c);
                        } else {
                            rx_even.wait(c);
                        }
                        push_of(c);
                    }
#elif defined(TAIL_SPLIT)
                    // TAIL_SPLIT (the host's `tail_split`, set on the streamed b strip's reader only): the block's
                    // last round is walked as two half-width rounds (chunks of kb x cols/2 tiles, the left half's
                    // num_k_blocks chunks first), the compute kernel's half-width units, so half as much multicast,
                    // product and store work follows the call's last DRAM read. Chunk sizes vary, so a chunk's slot,
                    // read-ahead offset and multicast follow its own size; a ring of whole chunks holds twice as many
                    // half chunks, so no chunk is ever split at the ring's end.
                    constexpr bool tail = operand == 1 && !stationary;
                    constexpr uint32_t tcols = tail ? cols / 2 : cols;
                    constexpr uint32_t tchunk = rows * tcols;
                    static_assert(!tail || cols % 2 == 0, "TAIL_SPLIT halves b's chunk columns");
                    const uint32_t stride = ring.get_stride_size();
                    const uint32_t head = tail ? (rounds - 1) * num_k_blocks : total;
                    const uint32_t all = tail ? head + 2 * num_k_blocks : total;
                    auto tiles_of = [&](uint32_t c) __attribute__((always_inline)) { return c < head ? chunk : tchunk; };
                    auto issue_c = [&](uint32_t c, uint32_t delta) __attribute__((always_inline)) {
                        if (c < head) {
                            issue_chunk(base_of_chunk(c), c % num_k_blocks, delta);
                            return;
                        }
                        const uint32_t t = c - head;
                        const uint32_t base =
                            base_of(first_unit + (rounds - 1) * C) + (t / num_k_blocks) * tcols * b_col_stride;
                        const uint32_t k_block = t % num_k_blocks;
                        const uint32_t tile_bytes = ring.get_entry_size();
                        for (uint32_t r = 0; r < rows; ++r) {
                            for (uint32_t cc = 0; cc < tcols; ++cc) {
                                noc.async_read<NocOptions::TXN_ID>(
                                    src, ring, tile_bytes, {.page_id = page_of(base, k_block * kb + r, cc)},
                                    {.offset_bytes = delta + (r * tcols + cc) * stride}, user_txn);
                            }
                        }
                    };
                    bool ahead = false;
                    for (uint32_t c = 0; c < all; ++c) {
                        const bool inj = injects(c);
                        const uint32_t n_c = tiles_of(c);
                        if (!ahead) {
                            ring.reserve_back(n_c);
                            if (inj) {
                                issue_c(c, 0);
                            } else {
                                ack(c);
                            }
                        }
                        ahead = false;
                        if (two_slots && c + 1 < all) {
                            const bool inj1 = injects(c + 1);
                            if (!inj1 || c > 0) {
                                ring.reserve_back(n_c + tiles_of(c + 1));
                                if (inj1) {
                                    const uint32_t wp = ring.get_write_ptr();
                                    const uint32_t cb = n_c * stride;
                                    const uint32_t delta = wp + cb >= ring_end ? cb - (ring_end - ring_base)
                                                                               : cb;  // wraps modulo 2^32
                                    issue_c(c + 1, delta);
                                } else {
                                    ack(c + 1);
                                }
                                ahead = true;
                            }
                        }
                        if (inj) {
                            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                            send_c(c, ring.get_write_ptr(), n_c * stride);
                        } else if (c & 1u) {
                            rx_odd.wait(c);
                        } else {
                            rx_even.wait(c);
                        }
                        ring.push_back(n_c);
                    }
#else
                    bool ahead = false;  // chunk c was launched (acked, or its reads issued) during chunk c - 1
                    for (uint32_t c = 0; c < total; ++c) {
                        const bool inj = injects(c);
                        if (!ahead) {
                            ring.reserve_back(chunk);
                            if (inj) {
                                issue_chunk(base_of_chunk(c), c % num_k_blocks, 0);
                            } else {
                                ack(c);
                            }
                        }
                        ahead = false;
                        // Launch c + 1 now, into the next slot (waits until this cluster's NEOs popped the chunk that
                        // last used it). The injector of chunk 1 does not read it ahead: every group reads chunk 0 at
                        // once.
                        if (two_slots && c + 1 < total) {
                            const bool inj1 = injects(c + 1);
                            if (!inj1 || c > 0) {
                                ring.reserve_back(2 * chunk);
                                if (inj1) {
                                    const uint32_t wp = ring.get_write_ptr();
                                    const uint32_t delta = wp + chunk_bytes >= ring_end
                                                               ? chunk_bytes - (ring_end - ring_base)
                                                               : chunk_bytes;  // wraps modulo 2^32
                                    issue_chunk(base_of_chunk(c + 1), (c + 1) % num_k_blocks, delta);
                                } else {
                                    ack(c + 1);
                                }
                                ahead = true;
                            }
                        }
                        if (inj) {
                            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                            send_c(c, ring.get_write_ptr(), chunk_bytes);
                        } else if (c & 1u) {
                            rx_odd.wait(c);
                        } else {
                            rx_even.wait(c);
                        }
                        ring.push_back(chunk);
                    }
#endif
                }
            } else {
                // The one-flight loop. Shared strip: chunk c's injector (member c % group) reads it ahead, while it
                // waits for chunk c - 1.
                using Runtime = MCAST_ARRAY_RUNTIME(STRIP);
                const uint32_t total = rounds * num_k_blocks;
                const uint32_t chunk_bytes = chunk * ring.get_stride_size();
                const uint32_t ring_base = ring.get_write_ptr();  // a fresh ring: the write pointer starts at its base
                const uint32_t ring_end = ring_base + ring.get_local_size_bytes();
                const bool can_read_ahead = ring.get_local_size_bytes() >= 2 * chunk_bytes;
                auto base_of_chunk = [&](uint32_t c) __attribute__((always_inline)) {
                    return base_of(first_unit + (c / num_k_blocks) * C);
                };
                inject_ahead::SplitReceiver<Channel, Runtime> receiver(noc);
                bool ahead = false;  // chunk c's reads were issued into its slot during chunk c - 1
                for (uint32_t c = 0; c < total; ++c) {
                    if (channel.should_send(c)) {
                        if (!ahead) {
                            ring.reserve_back(chunk);
                            issue_chunk(base_of_chunk(c), c % num_k_blocks, 0);
                        }
                        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                        const uint32_t slot = ring.get_write_ptr();
                        inject_ahead::TridSender<Channel, Runtime, wr_trid>(noc).send(slot, chunk_bytes);
                        ahead = false;
                    } else {
                        ring.reserve_back(chunk);
                        receiver.ack(c);
                        if (can_read_ahead && c > 0 && c + 1 < total && channel.should_send(c + 1)) {
                            ring.reserve_back(2 * chunk);  // the next slot: this cluster's NEOs have popped chunk c - 1
                            const uint32_t wp = ring.get_write_ptr();
                            const uint32_t delta = wp + chunk_bytes >= ring_end ? chunk_bytes - (ring_end - ring_base)
                                                                                : chunk_bytes;  // wraps modulo 2^32
                            issue_chunk(base_of_chunk(c + 1), (c + 1) % num_k_blocks, delta);
                            ahead = true;
                        }
                        receiver.wait(c);
                    }
                    ring.push_back(chunk);
                }
            }
        } else {
            // No channel: every cluster reads its own strip.
            for (uint32_t round = 0; round < rounds; ++round) {
                const uint32_t base = base_of(first_unit + round * C);
                for (uint32_t k_block = 0; k_block < num_k_blocks; ++k_block) {
#if defined(STRIP_HI)
                    if (IS_HI(k_block)) {
                        ring_hi.reserve_back(chunk);
                        issue_chunk_to(ring_hi, base, k_block, 0);
                        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                        ring_hi.push_back(chunk);
                        continue;
                    }
#endif
                    ring.reserve_back(chunk);
                    read_chunk(base, k_block);
                    ring.push_back(chunk);
                }
            }
        }
    };
    run(strip, strip_odd);
    // Every multicast has left this core before the kernel ends; hand the hart back with the user id as its tag.
    noc.async_write_barrier();
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
