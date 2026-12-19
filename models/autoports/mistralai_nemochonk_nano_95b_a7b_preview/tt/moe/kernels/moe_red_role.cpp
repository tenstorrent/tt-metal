// SPDX-License-Identifier: Apache-2.0
// MoE decode, RED role (tt/moe/role.py): one core per chip; fabric sends (BRISC forward = ranks above, NCRISC
// backward = ranks below), relays of the gathered data to the local consumers, and the routed-expert RMSNorm.
//
// DM cores run an op list from their per-core args (built by role.py, which fixes the order):
//   WAIT  sem count            wait a program semaphore (id) or L1 semaphore >= count
//   GWAIT addr count           wait a global semaphore >= count, then reset it to 0 (this program is its consumer)
//   SEND  n [src bytes dst sem hops range] x n   fabric fused write + atomic inc to the red core (same x, y) of other
//                              chips: hops > 0 unicast that many hops, else line multicast over `range` chips
//   DEST  src rows row_bytes n [Dest] x n        NoC write of `rows` rows (row r at src + r*row_bytes, to Dest offset
//                              r*row_stride, rows filtered by the Dest's rt mask), then the Dest's semaphore
//   PUSH  cb n / WAITCB cb n   CB push (tensor-backed landings) / wait front
//   ANNOUNCE range entry_sem   entry handshake (tt/fused/README.md): one line-multicast atomic increment into the
//                              entry semaphore of the RED core of the `range` chips of this RISC's direction
//   ENTRY entry_sem npeers     wait for the peers' announcements (>= npeers), then consume them (atomic decrement)
//   SIGNAL sem                 + 1 on a program semaphore of this core (releases the other RISC after ENTRY)
//   CONST dram off             (NCRISC) gamma tiles (S x [R,32] fp32, host-expanded) at consts+off -> cb_gamma;
//                              J (ones) -> cb_j
// Per-core arg header: index of the fabric connection args (0 = none), red x, red y.
//
// TRISC (named CBs): s = sum over source chips of the acc landing [TP][RT][S] (fp32); sq = round(s^2) (1+6 bits:
// exact in the LoFi row-sum matmul); stats[rank][rt] = sq @ J (row sums, every column) -> stats landing (sent by the
// DMs); after cb_go (all chips' stats landed): rs = rsqrt(sum_q stats[q] / 768 + eps); rn = round(s * rs * gamma)
// -> cb_rn bf16 (this chip's 24/TP latent tiles, the J_up input).
// moe_AG (all-gather tail, B = 1): the acc landing holds every chip's whole 24-tile partial, read as TP x 3 [8,32]
// tiles; s, sq for all 24 tiles in 3 passes (packed through the [8,32] views cb_s8 / cb_sq8 of cb_s / cb_sq), stats =
// sum over the 24 [1,32] sq tiles @ J on this core (no stats exchange), rn of this chip's slice (s tiles rank*S..).
#include "../../fused/kernels/fused_common.hpp"
#include "../../fused/kernels/ccl.hpp"

#if NC_DM
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/custom_mm.h"
#ifdef TRISC_MATH
#include "moe_sfpu.h"
#endif
#endif

namespace {
constexpr uint32_t R = get_named_compile_time_arg_val("moe_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("moe_RT");
constexpr uint32_t TP = get_named_compile_time_arg_val("moe_TP");
constexpr uint32_t S = get_named_compile_time_arg_val("moe_S");
constexpr bool AG = get_named_compile_time_arg_val("moe_AG") != 0;
constexpr uint32_t cb_s8 = get_named_compile_time_arg_val("moe_cb_s8");
constexpr uint32_t cb_sq8 = get_named_compile_time_arg_val("moe_cb_sq8");
static_assert(!AG || (R == 1 && RT == 1), "all-gather tail: B = 1 only");
constexpr uint32_t cb_acc = get_named_compile_time_arg_val("moe_cb_acc");
constexpr uint32_t cb_stats = get_named_compile_time_arg_val("moe_cb_stats");
constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("moe_cb_gamma");
constexpr uint32_t cb_j = get_named_compile_time_arg_val("moe_cb_j");
constexpr uint32_t cb_s = get_named_compile_time_arg_val("moe_cb_s");
constexpr uint32_t cb_sq = get_named_compile_time_arg_val("moe_cb_sq");
constexpr uint32_t cb_rs = get_named_compile_time_arg_val("moe_cb_rs");
constexpr uint32_t cb_rn = get_named_compile_time_arg_val("moe_cb_rn");
constexpr uint32_t cb_go = get_named_compile_time_arg_val("moe_cb_go");
constexpr uint32_t cb_scr = get_named_compile_time_arg_val("moe_cb_scr");
constexpr uint32_t NJ = get_named_compile_time_arg_val("moe_NJ");  // J tiles in cb_j (MOE_RED2: 24)
constexpr uint32_t OP_END = 0, OP_WAIT = 1, OP_GWAIT = 2, OP_SEND = 3, OP_DEST = 4, OP_PUSH = 5, OP_WAITCB = 6,
                   OP_CONST = 7, OP_ANNOUNCE = 8, OP_ENTRY = 9, OP_SIGNAL = 10;
}  // namespace

#if NC_DM
// the op interpreter (see the header comment); conn / hdr are null when this RISC has no fabric connection
FORCE_INLINE void run_ops(ncf::ArgCursor& a, ncf::Tracer& tr, uint32_t rx, uint32_t ry,
                          tt::tt_fabric::WorkerToFabricEdmSender* conn, volatile PACKET_HEADER_TYPE* hdr) {
    using namespace tt::tt_fabric::linear::experimental;
    uint32_t ev = 0;
    while (true) {
        const uint32_t op = a.next();
        if (op == OP_END) {
            break;
        }
        tr.mark(0x400 + (op << 4) + (ev++ & 15));
        if (op == OP_WAIT) {
            const uint32_t sem = a.next();
            const uint32_t cnt = a.next();
            noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(sem)), cnt);
        } else if (op == OP_GWAIT) {
            const uint32_t addr = a.next();
            const uint32_t cnt = a.next();
            volatile tt_l1_ptr uint32_t* p = ncf::sem_ptr(addr);
            noc_semaphore_wait_min(p, cnt);
            noc_semaphore_set(p, 0);
        } else if (op == OP_SEND) {
            const uint32_t n = a.next();
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t src = ncf::resolve_addr(a.next());
                const uint32_t bytes = a.next();
                const uint32_t dst = a.next();
                const uint32_t sem = a.next();
                const uint32_t hops = a.next();
                const uint32_t range = a.next();
                noc_async_writes_flushed();
                const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader cmd{
                    safe_get_noc_addr(rx, ry, dst, 0), safe_get_noc_addr(rx, ry, sem, 0), 1, true};
                if (hops != 0) {
                    fabric_unicast_noc_fused_unicast_with_atomic_inc(conn, hdr, src, bytes, cmd,
                                                                    static_cast<uint8_t>(hops));
                } else {
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(conn, hdr, src, bytes, cmd, 1,
                                                                      static_cast<uint8_t>(range));
                }
            }
        } else if (op == OP_DEST) {
            const uint32_t src = ncf::resolve_addr(a.next());
            const uint32_t rows = a.next();
            const uint32_t row_bytes = a.next();
            const uint32_t n = a.next();
            for (uint32_t k = 0; k < n; ++k) {
                ncf::Dest d;
                d.load(a);
                for (uint32_t r = 0; r < rows; ++r) {
                    if (d.takes_rt(r)) {
                        d.write(src + r * row_bytes, r * d.row_stride, row_bytes);
                    }
                }
                d.signal();
            }
        } else if (op == OP_ANNOUNCE) {
            const uint32_t range = a.next();
            const uint32_t esem = a.next();
            ncf::ccl::entry_announce(*conn, hdr, range, rx, ry, esem);
        } else if (op == OP_ENTRY) {
            const uint32_t esem = a.next();
            const uint32_t npeers = a.next();
            ncf::ccl::entry_wait(esem, npeers);
        } else if (op == OP_SIGNAL) {
            const uint32_t sem = a.next();
            noc_semaphore_inc(get_noc_addr(ncf::resolve_sem(sem)), 1);
            noc_async_atomic_barrier();
        } else if (op == OP_PUSH) {
            const uint32_t cb = a.next();
            const uint32_t n = a.next();
            cb_reserve_back(cb, n);
            cb_push_back(cb, n);
        } else if (op == OP_WAITCB) {
            const uint32_t cb = a.next();
            const uint32_t n = a.next();
            cb_wait_front(cb, n);
        } else if (op == OP_CONST) {
            const uint32_t dram = a.next();
            const uint32_t off = a.next();
            // gamma: S [R,32] fp32 tiles, pre-expanded on the host (consts page at + off)
            cb_reserve_back(cb_gamma, S);
            noc_async_read(get_noc_addr_from_bank_id<true>(0, dram) + off, get_write_ptr(cb_gamma), S * R * 128);
            cb_reserve_back(cb_j, NJ);
            volatile tt_l1_ptr uint32_t* j = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_j));
            for (uint32_t i = 0; i < 512; ++i) {
                j[i] = 0x3F803F80u;  // bf16 1.0 pairs
            }
            if constexpr (NJ > 1) {  // copies of tile 0 by local NoC reads, doubling (2 KB bf16 tiles)
                const uint32_t j0 = get_write_ptr(cb_j);
                for (uint32_t have = 1; have < NJ;) {
                    const uint32_t n = have < NJ - have ? have : NJ - have;
                    noc_async_read(get_noc_addr(j0), j0 + have * 2048, n * 2048);
                    noc_async_read_barrier();
                    have += n;
                }
            }
            cb_push_back(cb_j, NJ);
            noc_async_read_barrier();
            cb_push_back(cb_gamma, S);
        }
    }
}
#endif

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if NC_DM
    using namespace tt::tt_fabric::linear::experimental;
    ncf::ArgCursor a{0, false};
    const uint32_t conn_idx = a.next();
    const uint32_t rx = a.next();
    const uint32_t ry = a.next();
    if (conn_idx != 0) {
        size_t ci = conn_idx;
        auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(ci);
        conn.open();
        PacketHeaderPool::reset();
        volatile PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
        run_ops(a, tr, rx, ry, &conn, hdr);
        noc_async_writes_flushed();
        conn.close();
    } else {
        run_ops(a, tr, rx, ry, nullptr, nullptr);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#elif defined(COMPILE_FOR_TRISC)
    constexpr auto DEF = CustomMmDestLayout::Default;
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t inv_n = get_arg_val<uint32_t>(1);
    const uint32_t eps = get_arg_val<uint32_t>(2);
    constexpr uint32_t NS = RT * S;
    constexpr uint32_t NQ = AG ? 1 : TP;      // stats tiles summed per row tile (AG: this core's own total)
    constexpr uint32_t NSA = AG ? 24 : NS;    // [R,32] tiles of s (AG: all 24 latent tiles)
    const uint32_t s0 = AG ? rank * S : 0;    // this chip's slice in s
    if constexpr (AG) {
        constexpr uint32_t NG = 3;  // [8,32] views of the 24 [1,32] tiles
        compute_kernel_hw_startup(cb_acc, cb_acc, cb_s8);
        cb_wait_front(cb_acc, TP * NG);
        tr.mark(0x301);
        cb_reserve_back(cb_s8, NG);
        cb_reserve_back(cb_sq8, NG);
        copy_init(cb_acc);
        MATH(moe_sfpu::init());
        pack_reconfig_data_format(cb_s8);
        for (uint32_t i = 0; i < NG; ++i) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < TP; ++q) {
                copy_tile(cb_acc, q * NG + i, q);
            }
            MATH(moe_sfpu::sum_sq<moe_sfpu::it_for<8>>(0, TP, 7));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_s8, i);
            pack_tile<true>(7, cb_sq8, i);
            tile_regs_release();
        }
        cb_push_back(cb_s8, NG);
        cb_push_back(cb_sq8, NG);
        // the same bytes, as 24 [1,32] tiles (alias ids of the same allocation)
        cb_reserve_back(cb_s, NSA);
        cb_push_back(cb_s, NSA);
        cb_reserve_back(cb_sq, NSA);
        cb_push_back(cb_sq, NSA);
        cb_wait_front(cb_sq, NSA);
        tr.mark(0x305);
        cb_wait_front(cb_j, NJ);
        cb_reserve_back(cb_stats, 1);
        reconfig_full_operand(cb_j, cb_sq);
        custom_mm_block_init<false, DEF>(cb_sq, cb_j, cb_stats, 1);
        tile_regs_acquire();
#ifdef MOE_RED2
        static_assert(NJ == NSA, "one J tile per K tile");
        custom_mm_block<DEF>(cb_sq, cb_j, 0, 0, 0, NSA, 1);
#else
        for (uint32_t j = 0; j < NSA; ++j) {
            custom_mm_block<DEF>(cb_sq, cb_j, j, 0, 0, 1, 1);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_stats, 0);
        tile_regs_release();
        custom_mm_block_uninit<DEF>(cb_stats);
        cb_push_back(cb_stats, 1);
        tr.mark(0x302);
        cb_wait_front(cb_stats, 1);
        tr.mark(0x303);
    } else {
        compute_kernel_hw_startup(cb_acc, cb_acc, cb_s);
        cb_wait_front(cb_acc, TP * NS);
        tr.mark(0x301);
        cb_reserve_back(cb_s, NS);
        cb_reserve_back(cb_sq, NS);
        // full-sync DEST: tile i of the TP sources in 0..TP-1 -> s in 0, round(s^2) in 7 (one SFPU pass). s and sq are
        // both fp32 CBs (sq has 1+6 mantissa bits: exact as the row-sum matmul's srcB), so the packer keeps one format
        // and the unpack / SFPU inits are done once.
        copy_init(cb_acc);
        MATH(moe_sfpu::init());
        pack_reconfig_data_format(cb_s);
        for (uint32_t i = 0; i < NS; ++i) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < TP; ++q) {
                copy_tile(cb_acc, q * NS + i, q);
            }
            MATH(moe_sfpu::sum_sq<moe_sfpu::it_for<R>>(0, TP, 7));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_s, i);
            pack_tile<true>(7, cb_sq, i);
            tile_regs_release();
        }
        cb_push_back(cb_s, NS);
        cb_push_back(cb_sq, NS);
        // row sums of this chip's slice: stats[rank][rt] = sum_j sq[rt][j] @ J
        cb_wait_front(cb_sq, NS);
        cb_wait_front(cb_j, 1);
        cb_reserve_back(cb_stats, TP * RT);
        reconfig_full_operand(cb_j, cb_sq);
        custom_mm_block_init<false, DEF>(cb_sq, cb_j, cb_stats, 1);
        for (uint32_t rt = 0; rt < RT; ++rt) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < S; ++j) {
                custom_mm_block<DEF>(cb_sq, cb_j, rt * S + j, 0, 0, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_stats, rank * RT + rt);
            tile_regs_release();
        }
        custom_mm_block_uninit<DEF>(cb_stats);
        cb_push_back(cb_stats, TP * RT);
        tr.mark(0x302);
        // all chips' stats landed
        cb_wait_front(cb_go, 1);
        cb_wait_front(cb_stats, TP * RT);
        tr.mark(0x303);
    }
#ifdef MOE_RED2
    // AG (NQ = 1, RT = 1): rs = rsqrt(stats * inv_n + eps) in DEST slot 3 of each norm pass (the same SFPU arithmetic
    // as the rs pass below, whose fp32 pack / unpack round trip is exact), then rn = round(s * rs * gamma)
    static_assert(AG && NQ == 1 && RT == 1, "RED2: all-gather tail only");
    reconfig_full_operand(cb_stats, cb_stats);
    cb_wait_front(cb_gamma, S);
    cb_wait_front(cb_s, NSA);
    cb_reserve_back(cb_rn, NS);
    pack_reconfig_data_format(cb_rn);
    copy_init(cb_s);
    for (uint32_t j0 = 0; j0 < S; j0 += 3) {
        tile_regs_acquire();
        for (uint32_t q = 0; q < 3; ++q) {
            copy_tile(cb_s, s0 + j0 + q, q);
        }
        copy_tile(cb_stats, 0, 3);
        for (uint32_t q = 0; q < 3; ++q) {
            copy_tile(cb_gamma, j0 + q, 4 + q);
        }
        MATH(moe_sfpu::rms_init());
        MATH(moe_sfpu::sum_rms<moe_sfpu::it_for<R>>(3, 1, inv_n, eps));
        MATH(moe_sfpu::init());
        MATH(moe_sfpu::norm3<moe_sfpu::it_for<R>>(0));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < 3; ++q) {
            pack_tile<true>(q, cb_rn, j0 + q);
        }
        tile_regs_release();
    }
#else
    reconfig_full_operand(cb_stats, cb_stats);
    cb_reserve_back(cb_rs, RT);
    pack_reconfig_data_format(cb_rs);
    for (uint32_t rt = 0; rt < RT; ++rt) {
        tile_regs_acquire();
        copy_init(cb_stats);
        for (uint32_t q = 0; q < NQ; ++q) {
            copy_tile(cb_stats, q * RT + rt, q);
        }
        MATH(moe_sfpu::rms_init());
        MATH(moe_sfpu::sum_rms<moe_sfpu::it_for<R>>(0, NQ, inv_n, eps));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_rs, rt);
        tile_regs_release();
    }
    cb_push_back(cb_rs, RT);
    tr.mark(0x306);
    cb_wait_front(cb_rs, RT);
    cb_wait_front(cb_gamma, S);
    cb_wait_front(cb_s, NSA);
    cb_reserve_back(cb_rn, NS);
    pack_reconfig_data_format(cb_rn);
    // 3 tiles per pass (full-sync DEST): s in 0..2, rs in 3, gamma in 4..6 -> rn in 0..2 (s, rs, gamma: fp32 CBs
    // of one tile shape, unpacked to DEST as fp32: one copy init serves all three)
    copy_init(cb_s);
    MATH(moe_sfpu::init());
    for (uint32_t rt = 0; rt < RT; ++rt) {
        for (uint32_t j0 = 0; j0 < S; j0 += 3) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < 3; ++q) {
                copy_tile(cb_s, s0 + rt * S + j0 + q, q);
            }
            copy_tile(cb_rs, rt, 3);
            for (uint32_t q = 0; q < 3; ++q) {
                copy_tile(cb_gamma, j0 + q, 4 + q);
            }
            MATH(moe_sfpu::norm3<moe_sfpu::it_for<R>>(0));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t q = 0; q < 3; ++q) {
                pack_tile<true>(q, cb_rn, rt * S + j0 + q);
            }
            tile_regs_release();
        }
    }
#endif
    cb_push_back(cb_rn, NS);
    tr.mark(0x304);
#endif
}
