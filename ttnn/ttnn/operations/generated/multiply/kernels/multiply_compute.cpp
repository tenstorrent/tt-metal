// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// multiply compute. Without an activation (CT `a_activation` = 0): FPU multiply through the kernel library's
// chain (srcA = a, srcB = b), product in DEST (fp32 when fp32_dest_acc_en), rounded once at pack into the
// output ring's format.
//
// With the SiLU on a (`a_activation` = 1): silu(a) * b in the same pass over the tile, on the vector unit:
//   CopyTile a -> D0, b -> D1 (CopyTile, or UnaryBcast<Row> for a row-broadcast b), silu_tile(D0),
//   MulBinary(D0, D1) -> D0, pack.
// Why the LLK's SFPU SiLU (silu_tile) and not sigmoid_tile + a multiply: on Quasar silu_tile is one SFPU
// pass that keeps x in a register, computes sigmoid(x) (SFPNONLINEAR exp + recip) and multiplies in
// registers, so it needs neither a second DEST slot for x nor a second unpack of a. The kernel library's
// chain has no SiLU element, so `Silu` below is a chain element written on the library's own UnaryOp base
// (the extension pattern chain.inl documents), not raw LLK around the chain. The product with b is the
// SFPU MulBinary: the FPU's DEST-reuse multiply (DestReuseBinary) takes no srcB broadcast, and it would round
// silu(a) to srcA's 19 bits; the SFPU product stays in 32-bit DEST.
//
// flat_stream (regime 0), and sharded_local (regime 2) with b of a's shape: one call over this NEO's share of
//   the core's run, a and b streamed one front tile at a time. NEO t of C takes tiles t, t+C, ... With the SiLU
//   under a 32-bit DEST the call is multiply_raw::silu_product (below: silu(a) * b in one fused SFPU pass, the
//   halving of a on the FPU, every init once; why it does not go through the chain is said there); otherwise the
//   chain (product<>). In sharded_local the STRIDED rings deal the shard over the C NEOs: NEO t's entries of a, b
//   and out are the shard's tiles t, t+C, ...
//
// row_bcast_strips (regime 1): NEO t of C walks its contiguous sub-run of the cluster's units (multiply::neo_share,
//   the same sub-run reader hart t and its writer hart walk); per block of the shared walker, chain calls over the
//   block's rows: a streamed `bcast_k` tiles at a time (one wait / pop of a, one reserve / push of out and one DEST
//   section per K tiles: the library's PerBlockSize lifecycle), b indexed by column in the resident window and
//   row-broadcast (srcB row 0 to all 32 rows). Why K tiles a handshake: a per-tile wait / pop / reserve / push /
//   DEST hand-over costs a NEO several times the product itself. K is a host knob (BCAST_HANDSHAKE_TILES), with the
//   a / out ring depth (ROW_STREAM_DEPTH, a multiple of K and >= 2K, so the reader fills one section while the NEO
//   works on the other). The a and out rings are read / written by index from their cursor and an indexed access
//   does not wrap, so no section may straddle a ring's end: both rings hold a multiple of K entries and move
//   together, and a row that does not start on a multiple of K of the run takes a head section up to it first.
//   The window's lifecycle is the caller's: the reader pushes nominal `block_cols` windows, so wait / pop exactly
//   `block_cols` around the calls (the helper's Row mapping would wait `cols`, which differs on a short block).
//   Real unpacks of the window happen between the wait and the pop, so the wait->pop TDMA hazard
//   (tt_metal/impl/dataflow_buffer/DataflowBuffer.md, C8) does not arise.
//
// sharded_local (regime 2) with b of size 1 along H: the shard is the per-core block. b's whole resident
//   shard (one tile row of `block_cols` tiles per b image) is waited once and popped at the end; one chain
//   call per output image over grid(Ht, block_cols), b's row indexed at the tile offset of that image's b row.
//   The product takes a DEST section (DEST_AUTO_LIMIT tiles) a handshake: the rings are the resident shards,
//   consumed once, so a section never straddles. The SiLU chain keeps a tile a handshake: blocks of 2 measured
//   slower there.
//
// bank_local (regime 3): every operand interleaved in L1 and its page p the output's page p (broadcast none, or b
//   of size 1 along H with one output tile row and b's leading dims the output's), so the cluster of L1 bank k
//   computes the pages that lie in its own bank (k, k + banks, ...). a, b and out are rings borrowed from the three
//   tensors' slices of that bank (local page i = ring entry i); the bank's pages are dealt over C NEOs by the
//   STRIDED rings (NEO t: local pages t, t+C, ...), read by index from the counter's first entry and packed in
//   place by index (pack_tile<true>), so the NEO takes no credit and builds no ring object (no wait for the
//   reader's set-up, as sharded_local's resident path); the reader and writer return at their first statement: no
//   transfer. The ring holds C * (bank pages / C, rounded down) entries (tt-metal refuses a ring whose entries its
//   threads do not divide); an indexed access does not wrap, so NEO t's last page may lie past the ring's end,
//   inside the bank's allocation (checked bit-exact, and with LLK asserts on). The product is the compute API's,
//   every init once: mul_tiles (b of a's shape) or mul_tiles_bcast_rows (b of size 1 along H); with the SiLU (b of
//   a's shape, 32-bit DEST) multiply_raw::silu_product<true>, unchanged. On a call of a few pages a bank the NEOs
//   finish while the data-movement cores are still setting up, so the call lasts no longer than the bare program.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "multiply_block_walker.hpp"

namespace ckl = compute_kernel_lib;

namespace multiply {

// SiLU on a DEST slot: the LLK's silu_tile as a chain element (see the file comment).
template <ckl::Dst Slot = ckl::Dst::D0>
struct Silu : ckl::UnaryOp<Silu<Slot>, Slot> {
    static ALWI void init() { silu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { silu_tile(ckl::to_u32(Slot) + slot_offset); }
};

// A chain element bound to its buffer, with the runtime tile base only when the spec addresses by offset.
template <class Element, ckl::InputSpec Spec, class Buffer>
ALWI Element bind(Buffer& buffer, uint32_t base) {
    if constexpr (Spec.addressing == ckl::TileAddressing::Direct) {
        return Element{buffer};
    } else {
        return Element{buffer, base};
    }
}

// The block operation of every regime: out = act(a) * b over `shape`, b's tiles from `b_base` when its spec
// addresses by offset.
template <
    uint32_t act,
    ckl::InputSpec A,
    ckl::BroadcastInputSpec B,
    ckl::OutputSpec Out,
    class BufferA,
    class BufferB,
    class BufferOut>
ALWI void product(ckl::IterationShape shape, BufferA& a, BufferB& b, BufferOut& out, uint32_t b_base = 0) {
    using ckl::Dst;
    if constexpr (act == 0) {
        using Mul = ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, A, B, Dst::D0, Out.dest_accumulation>;
        if constexpr (B.input_spec.addressing == ckl::TileAddressing::Direct) {
            ckl::eltwise_chain(shape, Mul{a, b}, ckl::PackTile<Out>{out});
        } else {
            ckl::eltwise_chain(shape, Mul{a, b, 0u, b_base}, ckl::PackTile<Out>{out});
        }
    } else {
        static_assert(act == 1, "a_activation: 0 (none) or 1 (silu)");
        using LoadB = std::conditional_t<
            B.broadcast == ckl::BroadcastDim::None,
            ckl::CopyTile<B.input_spec, Dst::D1>,
            ckl::UnaryBcast<B.broadcast, B.input_spec, Dst::D1>>;
        ckl::eltwise_chain(
            shape,
            ckl::CopyTile<A, Dst::D0>{a},
            bind<LoadB, B.input_spec>(b, b_base),
            Silu<Dst::D0>{},
            ckl::MulBinary<Dst::D0, Dst::D1, Dst::D0>{},
            ckl::PackTile<Out>{out});
    }
}

// --- multiply_raw::silu_product: silu(a) * b on raw LLK -----
// FlatStream, and ShardedLocal with b of a's shape, under a 32-bit DEST (the op's only supported DEST width); every
// other path keeps the chain. This path does not go through the kernel library: the chain would be
// ckl::eltwise_chain(CopyTile<a,D0>, CopyTile<b,D1>, Silu, MulBinary, PackTile), i.e. multiply::product<1> above. Why:
//   - capability: the chain hoists an element's init out of the tile loop only when every element that programs a
//     source side reads the same ring (chain_hoist_math_mop), and SFPU inits only when the math cohort is hoisted
//     too. CopyTile a and CopyTile b read srcA from two rings, so every tile re-runs the unpacker init (buffer
//     descriptor, config RMWs, MOP), the datacopy init (address modifiers, MOP, ALU format) and both SFPU inits, and
//     every element's exec rewrites the DEST base. On Quasar each of those RISC config writes waits for the queued
//     Tensix work, so the per-tile chain runs in series. The chain has no way to hold two input rings' unpack state
//     at once, nor a source register across tiles.
//   - the same fused SFPU pass as a chain element on the library's BinaryOp base (inits still per tile) recovers
//     only a small part of the difference.
//   - its SFPU pass computes silu by the tanh identity below, which does not round as silu_tile + MulBinary do
//     (closer to float64 on the simulator, see there).
// This path:
//   - every init once, before the loop: unpack, one buffer descriptor per ring (both kept; the UNPACR names its
//     descriptor, so no reprogramming between a and b); math, address modifiers 2..6 and the SFPU (7);
//   - srcB filled once per call and held: the unpacker's one UNPACR_NOP clears a bank to 0 and hands it to the
//     math side; row 0 is set to 0.5 (SFPLOADI / SFPSTORE into an unused DEST tile, one-row MOVD2B). Every FPU
//     instruction of the loop releases srcA only, so srcB stays valid; CLEARDVALID gives it back after the loop;
//   - per DEST section (one (a, b) pair: measured faster than 2 pairs): the FPU writes h = a * 0.5 (ELWMUL, srcB
//     row 0 broadcast; exact, a is bf16 and 0.5 a power of two) into tile 0 in place of the A2D copy of a, and
//     b + 0 (ELWADD against held zero rows: the same exact copy the datacopy MOP of a 32-bit DEST makes) into
//     tile 1; the UNPACR of a and of b into srcA as the unary unpack MOP issues them, without its srcB NOP;
//   - one SFPU pass a tile: silu(x) * b = q + q * tanh(h), q = h * b (exact), h = x / 2 (sigmoid(x) is
//     (1 + tanh(h)) / 2): SFPLOAD h, SFPLOAD b, SFPNONLINEAR tanh, SFPMUL, SFPMAD, SFPSTORE, 6 SFPU instructions a
//     row (7 with the halving on the SFPU; 9 in silu_tile's exp / recip form then MulBinary), two rows interleaved,
//     stored over h's slot: silu_tile's and MulBinary's instructions, fused. The pass is what bounds the
//     width-sharded decode calls of the language models, so its instruction count is what matters;
//   - the DEST section's base written and the counter reset each tile, tile_regs_commit as the library has it.
//   Precision on the simulator against float64 (normal / x0.001 / x1000 / uniform [0,1) inputs): relative RMS
//   0.0017 / 0.0017 / 0.0017 / 0.0025, the same as with the halving on the SFPU (2 of 311,296 outputs differ from
//   that pass by one bf16 step).
//   Not taken: picking the DEST half by the counter (SETRWC to row 0 or 256) with a commit that posts MATH_PACK only,
//   so the math thread writes no section base (a RISC config write that waits for the queued Tensix work): faster
//   at 8 and 16 tiles a NEO, equal at 2 and slower at 4, which is what the models' decode calls have.
//   Not taken: q = h * b on the FPU as well (h moved face by face into srcB by MOVD2B, then ELWMUL; exact, 5 SFPU
//   instructions a row) is no faster: the moves and the second product cost what the SFPU instruction saves.
//   SFPLOADMACRO, which would issue a row's load, MAD and simple ops in parallel, is unsupported on ttsim.
namespace multiply_raw {

constexpr uint32_t SECTION_TILES = ckl::DEST_AUTO_LIMIT;  // fp32 DEST tiles in one section

#ifdef TRISC_MATH
constexpr uint32_t AM_FIXED = ckernel::ADDR_MOD_5;         // all increments 0: the MOVD2B addresses explicitly
constexpr uint32_t AM_STEP = ckernel::ADDR_MOD_4;          // srcA +8, srcB held, DEST +8
constexpr uint32_t AM_TO_ZERO_ROWS = ckernel::ADDR_MOD_3;  // srcA cleared, srcB +32 (a zero block), DEST +8
constexpr uint32_t AM_RESET = ckernel::ADDR_MOD_2;         // srcA, srcB and DEST counters cleared

// One face (16 rows) of silu(a) * b = q * tanh(h) + q, q = h * b: h at the DEST counter, b one fp32 tile (64 rows)
// after it, two SFPU rows an iteration interleaved instruction by instruction; the second store advances the counter
// by the two rows (ADDR_MOD_6, dest += 4), so four calls walk the tile. Not inlined: the loop below calls one copy
// (unrolled copies of the pass measured slower on a call of a few tiles a NEO).
__attribute__((noinline)) void silu_mul_face() {
    using namespace ckernel;
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);  // h
        TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 2);
        TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 64);  // b
        TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 66);
        TTI_SFPNONLINEAR(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpnonlinear::TANH_MODE);  // t = tanh(h)
        TTI_SFPNONLINEAR(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpnonlinear::TANH_MODE);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);  // q = h * b (exact)
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG1, 0);  // q * t + q
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG5, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_6, 0, 2);
    }
}

// Once, in the first DEST section: 0.5 into rows 192.. (DEST tile 3, unused by the loop), then DEST row 192 into
// srcB row 0. srcB's bank was cleared to 0 and given to the math side by the unpacker's one UNPACR_NOP. FP32 store
// mode: a DEFAULT-mode SFPSTORE before the first FPU instruction aborts ttsim (sfpu_dest_mode: fmt=255).
inline void load_half_into_srcb() {
    using namespace ckernel;
    TTI_SFPLOADI(p_sfpu::LREG7, 0 /* FLOATB */, 0x3F00);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0, 192);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0, 194);
    TTI_STALLWAIT(p_stall::STALL_MATH, 0, 0, p_stall::WAIT_SFPU);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
    TTI_MOVD2B(0, 0, AM_FIXED, 0 /* one row */, 0, 192);
}

// DEST tile 0 (at the counter) = srcA (a) * 0.5 (srcB row 0 broadcast); tile 1 = srcA (b) + 0 (srcB rows 32..39,
// the srcB counter held there). Each releases srcA only. The counter-stepping forms: ttsim implements no srcB
// broadcast on the direct-indexed ELWMULDI / ELWADDDI (UnimplementedFunctionality: tensix_elwmuldi: ins_mod=2).
#define FPU_H TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, AM_STEP, 0)
#define FPU_B TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, AM_STEP, 0)
inline void fpu_half_a_copy_b() {
    using namespace ckernel;
    FPU_H; FPU_H; FPU_H; FPU_H; FPU_H; FPU_H; FPU_H;
    TTI_ELWMUL(p_elwise::CLR_SRCA_VLD, 0, p_elwise::SRCB_BCAST_ROW, AM_TO_ZERO_ROWS, 0);
    FPU_B; FPU_B; FPU_B; FPU_B; FPU_B; FPU_B; FPU_B;
    TTI_ELWADD(p_elwise::CLR_SRCA_VLD, 0, p_elwise::SRCB_NO_BCAST, AM_RESET, 0);
}
#undef FPU_H
#undef FPU_B
#endif

// `resident` (sharded_local; bank_local's SiLU takes the same path): a, b and out are the borrowed rings of memory
// that lies in L1, so the loop takes no credits on any of them. a and b are read by index from the counter's first
// entry (the reader posts none and returns at once; it runs on the cluster's last DM core to start, and waiting for
// its credits would hold every NEO's first tile). out is packed in place without reserve / push: the in-order pack
// walks the NEO's slots (wr_entry_ptr steps a stride a tile) and each NEO's counter holds exactly its tiles, so it
// never wraps; with nothing posted the writer has nothing to retire and returns at once, so the program ends on the
// pack instead of on the writer's wait / pop after it.
// The packed tiles are in L1 when the program completes: the TRISC firmware runs tensix_sync() after the kernel. A
// posted entry nobody retires would hang the pack thread at kernel exit (dataflow_buffer_finish.h drains every ring).
//
// No ring object at all on the resident path: a DataflowBuffer's constructor polls until every producer of its ring
// has published it ready (dfb_ensure_ready, on the unpack and pack threads), and the producer of a and b is the
// reader, whose DM core publishes them only at the end of its own ring set-up, the last of the program's set-up.
// The loop never touches a's or b's counters (it reads by index from the cursor the TRISC firmware set) nor out's
// (packed in place), so it waits for nobody. `Unbound` stands in for the three rings there.
struct Unbound {};

template <bool resident, class BufferA, class BufferB, class BufferOut>
ALWI void silu_product(
    uint32_t tiles, [[maybe_unused]] BufferA& dfb_a, [[maybe_unused]] BufferB& dfb_b, [[maybe_unused]] BufferOut& dfb_out) {
    // Both operands are unpacked by UNPACR0 into srcA, each through its own buffer descriptor: b's is the unpack
    // thread's UNP0 entry (programmed by copy_init), a's its UNP1 entry, free here as nothing unpacks to srcB.
    copy_init(dfb::in_a);
    copy_init(dfb::in_b);
    UNPACK((llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(get_operand_id(dfb::in_a))));
    silu_tile_init();
    MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ckernel::ADDR_MOD_6)));
    MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_5)));
    MATH((ckernel::addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0}, .dest = {.incr = 8}}.set(ckernel::ADDR_MOD_4)));
    MATH((ckernel::addr_mod_t{.srca = {.clr = 1}, .srcb = {.incr = 32}, .dest = {.incr = 8}}.set(ckernel::ADDR_MOD_3)));
    MATH((ckernel::addr_mod_t{.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}}.set(ckernel::ADDR_MOD_2)));
    if (tiles == 0) {
        return;
    }
    // srcB: one bank cleared to 0 and handed to the math side, held for the whole call.
    UNPACK((TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 1, 0, 0, 0, 0)));

    for (uint32_t done = 0; done < tiles; ++done) {
        if constexpr (!resident) {
            dfb_a.wait_front(1);
            dfb_b.wait_front(1);
        }
#ifdef TRISC_UNPACK
        {
            using namespace ckernel;
            const LocalDFBInterface& ia = get_local_dfb_interface(get_operand_id(dfb::in_a));
            const LocalDFBInterface& ib = get_local_dfb_interface(get_operand_id(dfb::in_b));
            const uint32_t a0 = ia.tc_slots[ia.tc_idx].rd_entry_idx + (resident ? done * ia.stride_size_tiles : 0);
            const uint32_t b0 = ib.tc_slots[ib.tc_idx].rd_entry_idx + (resident ? done * ib.stride_size_tiles : 0);
            TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, a0);
            TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
            TTI_UNPACR0_TILE_INC(0, 1, trisc::BFD_ID_UNP1, 1);
            TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, b0);
            TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
            TTI_UNPACR0_TILE_INC(0, 1, trisc::BFD_ID_UNP0, 1);
        }
#endif
        tile_regs_acquire();
#ifdef TRISC_MATH
        {
            using namespace ckernel;
            ckernel::math::_set_dst_write_addr_by_rows_(0);
            if (done == 0) {
                load_half_into_srcb();
            }
            fpu_half_a_copy_b();
            TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);
#pragma GCC unroll 1
            for (uint32_t f = 0; f < 4; ++f) {
                silu_mul_face();  // compact: one face of code, the DEST counter steps 16 rows a face (ADDR_MOD_6)
            }
            ckernel::math::_reset_counters_<p_setrwc::SET_D>();
        }
#endif
        tile_regs_commit();
        if constexpr (!resident) {
            dfb_a.pop_front(1);
            dfb_b.pop_front(1);
        }
        tile_regs_wait();
        if constexpr (!resident) {
            dfb_out.reserve_back(1);
        }
        pack_tile(0, dfb::out);
        if constexpr (!resident) {
            dfb_out.push_back(1);
        }
        tile_regs_release();
    }
    // Hand the held srcB bank back (its dvalid would otherwise outlive the program).
    MATH((TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0)));
}

}  // namespace multiply_raw

// bank_local's plain product: out = a * b, or a * row-broadcast(b), on `tiles` of this NEO's bank pages. a, b and out
// are addressed by index from each ring's first entry for this NEO (cursor + i * stride: the unpacker's and, with
// out_of_order_output, the packer's own arithmetic), so nothing waits, nothing is credited and nothing wraps.
// It calls the compute API and not the kernel library's compute_kernel_lib::mul / eltwise_chain(BinaryFpu<Mul>,
// PackTile). Why (capability): every chain element binds a DataflowBuffer handle, and its constructor polls until the
// ring's producer DM core has published it ready, the last of the program's set-up (the wait the resident SiLU loop
// avoids too); and the chain's output has no policy that packs by index without reserve / push, past a ring's end.
template <uint32_t b_bcast_row>
ALWI void bank_product(uint32_t tiles) {
    if constexpr (b_bcast_row) {
        mul_bcast_rows_init(dfb::in_a, dfb::in_b);
    } else {
        mul_init(dfb::in_a, dfb::in_b, false /* acc_to_dest */);
    }
    for (uint32_t i = 0; i < tiles; ++i) {
        tile_regs_acquire();
        if constexpr (b_bcast_row) {
            mul_tiles_bcast_rows(dfb::in_a, dfb::in_b, i, i, 0);
        } else {
            mul_tiles(dfb::in_a, dfb::in_b, i, i, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, dfb::out, i);
        tile_regs_release();
    }
}

}  // namespace multiply

void kernel_main() {
    constexpr uint32_t regime = get_arg(args::regime);
    constexpr uint32_t act = get_arg(args::a_activation);
    constexpr uint32_t b_bcast_row = get_arg(args::b_bcast_row);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t block_cols = get_arg(args::block_cols);
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);

    // BankLocal (regime 3): this cluster's bank pages, no ring object, no credit, no transfer (see the file comment).
    if constexpr (regime == 3) {
        static_assert(
            regime != 3 || act == 0 || (b_bcast_row == 0 && DST_ACCUM_MODE), "BankLocal's SiLU: b of a's shape, 32-bit DEST");
        compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
        const uint32_t t = get_my_thread_id();
        const uint32_t mine = count / C + (t < count % C ? 1u : 0u);
        if constexpr (act == 1) {
            multiply::multiply_raw::Unbound unbound;
            multiply::multiply_raw::silu_product<true>(mine, unbound, unbound, unbound);
        } else {
            multiply::bank_product<b_bcast_row>(mine);
        }
        return;
    }

    // ShardedLocal's fused SiLU loop on resident shards (CT `resident_inputs`, the host's condition): no ring object,
    // so no wait for the reader's set-up (multiply_raw::silu_product, the resident path).
    constexpr bool resident = regime != 3 && get_arg(args::resident_inputs);
    static_assert(
        regime == 3 || resident == (regime == 2 && b_bcast_row == 0 && act == 1 && DST_ACCUM_MODE), "host and kernel agree");
    if constexpr (resident) {
        compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
        const uint32_t t = get_my_thread_id();
        multiply::multiply_raw::Unbound unbound;
        multiply::multiply_raw::silu_product<true>(count / C + (t < count % C ? 1u : 0u), unbound, unbound, unbound);
        return;
    }
    DataflowBuffer dfb_a(dfb::in_a);
    DataflowBuffer dfb_b(dfb::in_b);
    DataflowBuffer dfb_out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);

    constexpr auto a_stream =
        ckl::input(dfb::in_a, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::InputTileMapping::Scalar);
    constexpr auto out_stream = ckl::output(dfb::out);
    // K tiles a handshake (regime 1, and regime 2's product): wait / pop, reserve / push once per DEST section.
    constexpr auto a_block = ckl::input(
        dfb::in_a, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto out_block = ckl::output(dfb::out, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize);

    if constexpr (regime == 0 || (regime == 2 && b_bcast_row == 0)) {
        const uint32_t t = get_my_thread_id();
        const uint32_t my_tiles = count / C + (t < count % C ? 1u : 0u);
        if constexpr (act == 1 && DST_ACCUM_MODE) {  // FlatStream (ShardedLocal's took the resident path above)
            multiply::multiply_raw::silu_product<false>(my_tiles, dfb_a, dfb_b, dfb_out);
        } else {
            multiply::product<
                act,
                a_stream,
                ckl::input(dfb::in_b, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::InputTileMapping::Scalar),
                out_stream>(ckl::IterationShape::tiles(my_tiles), dfb_a, dfb_b, dfb_out);
        }
    } else if constexpr (regime == 1) {
        const uint32_t G = get_arg(args::G);
        const uint32_t Ht = get_arg(args::Ht);
        const uint32_t Wt = get_arg(args::Wt);

        // Tiles a handshake: the host's K, clamped to the sections the chain takes (DEST_AUTO_LIMIT over the chain's
        // lane width: 1 slot for the product, 2 for the SiLU chain). The host sizes the a and out rings to a
        // multiple of `bcast_k`, hence of KE.
        constexpr uint32_t K = get_arg(args::bcast_k);
        constexpr uint32_t KE = K < ckl::DEST_AUTO_LIMIT / (act + 1) ? K : ckl::DEST_AUTO_LIMIT / (act + 1);
        constexpr auto b_window = ckl::input(
            dfb::in_b,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Row,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Offset);

        const multiply::Share share = multiply::neo_share(start, count, C, get_my_thread_id());
        multiply::BlockWalker walker(share.start, share.count, G, Ht, Wt, block_cols);
        multiply::Block blk;
        uint32_t pos = 0;  // a (and out) tiles of the run so far, mod KE
        while (walker.next(blk)) {
            dfb_b.wait_front(block_cols);
            if (pos == 0 && blk.cols % KE == 0) {
                multiply::product<act, a_block, b_window, out_block>(
                    ckl::IterationShape::grid(blk.rows, blk.cols).block_size(KE), dfb_a, dfb_b, dfb_out, 0);
            } else {
                // A row off the K grid of the ring: a head section up to the next multiple of K, then the rest.
                for (uint32_t r = 0; r < blk.rows; ++r) {
                    const uint32_t gap = pos == 0 ? 0 : KE - pos;
                    const uint32_t head = gap < blk.cols ? gap : blk.cols;
                    if (head) {
                        multiply::product<act, a_block, b_window, out_block>(
                            ckl::IterationShape::grid(1, head).block_size(head), dfb_a, dfb_b, dfb_out, 0);
                    }
                    if (head < blk.cols) {
                        multiply::product<act, a_block, b_window, out_block>(
                            ckl::IterationShape::grid(1, blk.cols - head).block_size(KE), dfb_a, dfb_b, dfb_out, head);
                    }
                    pos = (pos + blk.cols) % KE;
                }
            }
            dfb_b.pop_front(block_cols);
        }
    } else {
        static_assert(regime != 2 || b_bcast_row == 0 || C == 1, "sharded_local over_h: one compute thread");
        // a's shard: n_img images x Ht tile rows x block_cols tile columns; b's shard: one tile row per b image.
        const uint32_t Ht = get_arg(args::Ht);
        const uint32_t o1 = get_arg(args::o1);
        const uint32_t sb0 = get_arg(args::sb0);
        const uint32_t sb1 = get_arg(args::sb1);
        const uint32_t b_tiles = get_arg(args::b_tiles);
        const uint32_t n_img = count / (Ht * block_cols);

        // The product a DEST section a handshake, the SiLU chain a tile (see the file comment).
        constexpr auto a_spec = act == 0 ? a_block : a_stream;
        constexpr auto out_spec = act == 0 ? out_block : out_stream;
        constexpr uint32_t section = act == 0 ? ckl::DEST_AUTO_LIMIT : 1;
        dfb_b.wait_front(b_tiles);
        for (uint32_t n = 0; n < n_img; ++n) {
            const uint32_t d0 = n / o1;
            const uint32_t d1 = n - d0 * o1;
            multiply::product<
                act,
                a_spec,
                ckl::input(
                    dfb::in_b,
                    ckl::BroadcastDim::Row,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Row,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Offset),
                out_spec>(
                ckl::IterationShape::grid(Ht, block_cols).block_size(section),
                dfb_a,
                dfb_b,
                dfb_out,
                (d0 * sb0 + d1 * sb1) * block_cols);
        }
        dfb_b.pop_front(b_tiles);
    }
}
