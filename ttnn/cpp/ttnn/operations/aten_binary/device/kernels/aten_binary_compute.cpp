// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_binary compute — block operation `combine_block`.
//
// One `eltwise_chain` call per kernel over IterationShape::tiles(core_flat_tiles).block_size(block_tiles), where the
// host passes the handoff sub-block (HANDOFF_TILES_CAP) as this kernel's block: compute consumes each sub-block as
// soon as the reader pushes it. Both inputs and the output use PerBlockSize lifecycles with Block mapping. The chain
// clamps the block to its DEST capacity (chain_max_block_v: 2 for the 2-slot chains, 1 for the 3-slot alpha chains,
// at fp32 DEST, half sync), so CB wait/pop and reserve/push run once per DEST group; the per-block totals match the
// reader's and the writer's. The host sizes CB rings against its own per-variant COMPUTE_SYNC_QUANTUM (CT arg 5);
// a static_assert below ties it to the helper's chain_max_block_v of the exact chain this variant runs, so a chain
// change that alters the DEST group fails to compile instead of hanging.
//
// Chain variants (op_design.md "Block Operation Realization"). The dtype comes from the CB format (the single
// source of truth, set on the host from a.dtype); `has_alpha` (CT arg 6) selects the fused-alpha chain:
//   alpha == 1, float:  CopyTile a->D0, CopyTile b->D1, OpElem(D0,D1->D0), [Typecast fp32->bf16 RNE], PackTile D0
//   alpha == 1, bf16 add/sub/mul with fused_rne (CT arg 9; host BF16_FUSED_RNE, on):
//                       CopyTile a->D0, CopyTile b->D1, BinaryRneBf16<op>(D0,D1->D0), PackTile D0
//                       (the op and the RNE in one SFPU pass, bit-identical to OpElem + Typecast; SFPLOADMACRO-
//                       pipelined since Perf 2, aten_binary_sfpu.h)
//   div, float:         CopyTile a->D0, CopyTile b->D1, DivFast<bf16>(D0,D1->D0), PackTile D0   (Perf 2: the
//                       quotient and, for bf16, its rounding in one SFPU pass; aten_binary_sfpu.h. DivBinary +
//                       Typecast only where ATEN_BINARY_FAST_DIV == 0, i.e. not Blackhole)
//   alpha == 1, int32:  CopyTile a->D0, CopyTile b->D1, Add/Sub/MulIntBinary<Int32>(D0,D1->D0),        PackTile D0
//   alpha != 1, float:  CopyTile a->D0, CopyTile b->D1, FillBitcast(1.0f)->D2,
//                       Addcmul<Float32>(D0 + alpha_eff * D2 * D1 -> D0), [Typecast fp32->bf16 RNE], PackTile D0
//                       (alpha_eff * 1.0 is exact, so the result is ONE fused MAD alpha_eff*b + a: torch's fmadd)
//   alpha != 1, int32:  CopyTile a->D0, CopyTile b->D1, FillInt(alpha_eff)->D2, MulIntBinary(D1*D2->D1),
//                       AddIntBinary(D0+D1->D0), PackTile D0   (all mod 2^32: torch's wraparound)
//   use_fpu (CT arg 8; host BF16_FPU_BINARY, parked OFF): bf16 mul, tensor b, alpha == 1:
//                       BinaryFpu<Mul>(a, b)->D0, Typecast fp32->bf16 RNE, PackTile D0. Off by default: the FPU
//                       flushes an fp32-overflowing product to 0 where torch gives inf (Refinement 3 changelog).
// alpha_eff = alpha for add, -alpha for sub (host-folded, compute RT arg 1: float32 bits / int32 two's complement).
//
// b operand (CT arg 7 `b_is_scalar`; op_design.md "Regimes"):
//   tensor b, no intra-tile broadcast (stream_none / stream_bcast_index): `CopyTile b->D1` from cb_b_tiles, one b
//     tile per a tile.
//   tensor b, stream_bcast_expanded (CT arg 10 b_bcast = Col / Row / Scalar): `UnaryBcast<b_bcast> b->D1` — the
//     reader delivers b's RAW page (only the bytes this unpack consumes) and the unpacker broadcasts column 0 / row 0 /
//     element (0,0) into D1. Exact for every dtype on Blackhole (bf16 through srcB; fp32 / int32 by unpack-to-DEST plus
//     an in-DEST broadcast). ROW: one b page per a tile (paged). COL / SCALAR: held b (CT args 11 b_held / 12
//     ring_pages, RT args 3 run_pos0 / 4 run_len) — the reader pushes one b page per run of run_len flat tiles that
//     share it (COL: an a tile row; SCALAR: an image times the innermost lead dims b broadcasts over, a one-element b
//     the whole tensor; ROW under the reader's column walk, Perf 2: a tile column) and combine_with_b's run loop holds
//     it across the run. Refinement 5 (COL) and Perf 1 (ROW,
//     SCALAR); this replaced the reader's RISC-V expansion of b.
//   Python-number b (scalar_arg): `FillBitcast<D1>` (float) / `FillInt<Int32, D1>` (int32) of the host's 32-bit word
//     (compute RT arg 2) replaces the CopyTile; there is no cb_b_tiles. Same op element, so scalar div is true
//     division (DivFast), never a reciprocal multiply. The host folds int32 alpha into the word (alpha*b mod 2^32),
//     so int32 scalar_arg always runs the plain binary chain; float alpha keeps the fused Addcmul with D1 = the fill.
//
// Numerics: fp32_dest_acc_en for every dtype; fp32 / int32 CBs are tagged UnpackToDestFp32 on the host so operands
// reach DEST bit-exact; bf16 operands take the default srcA route, which holds bf16 exactly. The SFPU op runs in
// fp32 (IEEE add/sub/mul, Newton-refined div) or int32. bf16 results are narrowed by an explicit RNE (fused into the
// op's SFPU pass, or a Typecast) that zeroes the low 16 bits, so the packer's own fp32->bf16 narrowing mode cannot
// matter (torch CPU: fp32 compute, round to nearest even).
//
// Device zones (MaybeDeviceZoneScope, permanent; free unless the device profiler is on), recorded per TRISC:
//   compute_wait_first  (profiler builds only) an explicit wait for the first sub-block of a (and b) before the
//                       chain: on UNPACK it is the first-tile arrival latency, split out of the chain's occupancy
//                       (the chain's own wait for that group then returns at once); ~0 on MATH / PACK, where
//                       cb_wait_front compiles away.
//   compute_chain       the whole chain (every eltwise_chain call, held b's run loop included): occupancy — the
//                       chain's internal per-group CB waits / reserves sit inside it.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/int.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#include "aten_binary_sfpu.h"  // BinaryRneBf16 / DivFast microcode (math thread) + feature switches
#include "ttnn/cpp/ttnn/operations/aten_binary/device/kernels/aten_binary_args.hpp"

namespace ckl = compute_kernel_lib;
namespace args = ::aten_binary;

namespace {

constexpr uint32_t FLOAT32_ONE_BITS = 0x3F800000u;  // 1.0f: Addcmul's In1, so alpha_eff * 1.0 is exact

// op_code: 0 add, 1 sub, 2 mul, 3 div (host OP_CODES). Float ops run in fp32 DEST; int32 ops in Int32 DEST.
template <uint32_t op_code, bool is_int>
struct OpElemFor;
template <>
struct OpElemFor<args::op_code::ADD, false> {
    using type = ckl::AddBinary<>;
};
template <>
struct OpElemFor<args::op_code::SUB, false> {
    using type = ckl::SubBinary<>;
};
template <>
struct OpElemFor<args::op_code::MUL, false> {
    using type = ckl::MulBinary<>;
};
template <>
struct OpElemFor<args::op_code::DIV, false> {
    using type = ckl::DivBinary<>;
};
template <>
struct OpElemFor<args::op_code::ADD, true> {
    using type = ckl::AddIntBinary<DataFormat::Int32>;
};
template <>
struct OpElemFor<args::op_code::SUB, true> {
    using type = ckl::SubIntBinary<DataFormat::Int32>;
};
template <>
struct OpElemFor<args::op_code::MUL, true> {
    using type = ckl::MulIntBinary<DataFormat::Int32>;
};
// No <3, true>: int32 div is INVALID (true division has a float result); validate() raises ValueError.

// fp32 DEST -> bf16 with round-to-nearest-even (low 16 bits zeroed, so the packer only drops zeros).
using RneToBf16 = ckl::Typecast<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b, ckl::Dst::D0>;

// op_code -> the SFPU binary op of the fused bf16 element (add / sub / mul only).
template <uint32_t op_code>
constexpr ckernel::BinaryOp sfpu_binop_for() {
    static_assert(op_code <= args::op_code::MUL, "aten_binary: the fused bf16 RNE element covers add / sub / mul only");
    return op_code == args::op_code::ADD
               ? ckernel::BinaryOp::ADD
               : (op_code == args::op_code::SUB ? ckernel::BinaryOp::SUB : ckernel::BinaryOp::MUL);
}

// BinaryRneBf16<op>: D0 = RNE_bf16(D0 op D1) in ONE SFPU pass (CT arg 9; host BF16_FUSED_RNE). Bit-identical to
// AddBinary / SubBinary / MulBinary followed by RneToBf16 — the same fp32 SFPU op (in0 + in1, in0 - in1, in0 * in1)
// and the same integer RNE ((bits + 0x7FFF + bit16) & 0xFFFF0000, float32_to_bf16_rne) — but the result stays in an
// LREG between the two, so the tile pays one SFPU pass, one init and one DEST load/store round instead of two. On
// the 1-tile-per-core decode shape the separate Typecast pass was ~290 ns of the ~2.4 us critical path (Refinement 4).
// Helper gap (kernel-lib): MulBinary / AddBinary / SubBinary apply their bf16 RNE only at bf16 DEST
// (`!is_fp32_dest_acc_en`), and bf16 DEST is not torch-exact (MulBinary forces 0 * x = 0); no element fuses the
// RNE at fp32 DEST, so this one does, as a DEST-only chain element on the chain's documented CRTP base.
// Perf 2: the microcode is SFPLOADMACRO-pipelined (aten_binary_sfpu.h; 5 issued instructions per row instead of 10,
// bit-identical), one software pipeline per whole tile instead of SFPU_BINARY_CALL's 4 per-face calls. Raw LLK, kept on
// purpose (measured: golden COL bf16 mul 2659 -> 2544 ns, bf16 mul (1,128,3072) 7326 -> 6956 ns; see the header of
// aten_binary_sfpu.h). The sfpi form remains only where SFPLOADMACRO cannot run (ATEN_BINARY_SFPU_MACRO == 0).
template <ckernel::BinaryOp BINOP>
struct BinaryRneBf16 : ckl::BinaryOp<BinaryRneBf16<BINOP>, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0> {
#if ATEN_BINARY_SFPU_MACRO
    static ALWI void init() {
        MATH((SFPU_BINARY_INIT_FN(unused, ckernel::sfpu::aten_binary_rne_bf16_macro_init, (BINOP))));
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((ckernel::sfpu::aten_binary_rne_bf16_macro_call<BINOP>(
            ckl::to_u32(ckl::Dst::D0) + slot_offset, ckl::to_u32(ckl::Dst::D1) + slot_offset)));
    }
#else
    static ALWI void init() {
        MATH((SFPU_BINARY_INIT_FN(unused, ckernel::sfpu::aten_binary_rne_bf16_init, (APPROX, BINOP))));
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            aten_binary_rne_bf16,
            (BINOP, 8 /* ITERATIONS: rows of one face */),
            ckl::to_u32(ckl::Dst::D0) + slot_offset,
            ckl::to_u32(ckl::Dst::D1) + slot_offset,
            ckl::to_u32(ckl::Dst::D0) + slot_offset,
            VectorMode::RC)));
    }
#endif
};

// DivFast<bf16>: D0 = D0 / D1 at fp32 DEST, narrowed to bf16 (round to nearest) in the same SFPU pass when bf16
// (Perf 2; microcode in aten_binary_sfpu.h). Replaces DivBinary + the RneToBf16 Typecast pass for every float div:
// 18 SFPU instructions per row instead of 33 + 7, branchless special values. bf16: 0 ULP vs torch on normal inputs;
// fp32: DivBinary's quotient on every nonzero result (max 1 ULP), IEEE zero signs. Raw SFPU code, kept on purpose
// (helper gap, capability: no kernel-lib element divides in fewer SFPU instructions at fp32 DEST, and none fuses the
// bf16 rounding into the div pass at fp32 DEST). Measured: bf16 div (1,128,3072) 10195 -> 7825 ns.
template <bool bf16>
struct DivFast : ckl::BinaryOp<DivFast<bf16>, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0> {
    static ALWI void init() { MATH((SFPU_BINARY_INIT_FN(unused, ckernel::sfpu::aten_binary_div_init, (bf16)))); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            aten_binary_div,
            (bf16, 8 /* ITERATIONS: rows of one face */),
            ckl::to_u32(ckl::Dst::D0) + slot_offset,
            ckl::to_u32(ckl::Dst::D1) + slot_offset,
            ckl::to_u32(ckl::Dst::D0) + slot_offset,
            VectorMode::RC)));
    }
};

// op_code -> FPU binary op (bf16 add / sub / mul only: the FPU variant, CT arg 8).
template <uint32_t op_code>
constexpr ckl::BinaryFpuOp fpu_op_for() {
    static_assert(op_code <= args::op_code::MUL, "aten_binary: the FPU variant covers add / sub / mul only");
    return op_code == args::op_code::ADD
               ? ckl::BinaryFpuOp::Add
               : (op_code == args::op_code::SUB ? ckl::BinaryFpuOp::Sub : ckl::BinaryFpuOp::Mul);
}

// Run one chain variant. The host sizes CB rings and the block cap against its COMPUTE_SYNC_QUANTUM for this
// variant; the chain's real DEST group is chain_max_block_v of the exact element list. Tie the two so they cannot
// drift (a template, so only the variant actually selected is instantiated and checked).
template <uint32_t compute_sync_quantum, class... Es>
ALWI void run_chain(ckl::IterationShape shape, Es... elts) {
    static_assert(
        ckl::chain_max_block_v<ckl::EltwiseChain<Es...>> == compute_sync_quantum,
        "host COMPUTE_SYNC_QUANTUM disagrees with this chain's DEST group (chain_max_block_v)");
    ckl::eltwise_chain(shape, elts...);
}

// Append the bf16 RNE narrowing (when the CBs are bf16) between the last DEST op and the pack.
template <uint32_t compute_sync_quantum, bool narrow_to_bf16, class Store, class... Es>
ALWI void run_chain_then_store(ckl::IterationShape shape, Store store, Es... elts) {
    if constexpr (narrow_to_bf16) {
        run_chain<compute_sync_quantum>(shape, elts..., RneToBf16{}, store);
    } else {
        run_chain<compute_sync_quantum>(shape, elts..., store);
    }
}

// combine_block: select the chain variant (op_design.md "Block Operation Realization").
template <
    uint32_t op_code,
    uint32_t compute_sync_quantum,
    bool has_alpha,
    bool is_int,
    bool narrow_to_bf16,
    bool fused_rne,
    class LoadA,
    class LoadB,
    class Store>
ALWI void combine_block(ckl::IterationShape shape, LoadA load_a, LoadB load_b, Store store, uint32_t alpha_eff_bits) {
    if constexpr (fused_rne) {
        // bf16 add / sub / mul, alpha == 1: the op and its RNE narrowing in one SFPU pass.
        static_assert(
            narrow_to_bf16 && !has_alpha && !is_int && op_code <= args::op_code::MUL,
            "aten_binary: the fused RNE element is bf16 add / sub / mul with alpha == 1");
        run_chain<compute_sync_quantum>(shape, load_a, load_b, BinaryRneBf16<sfpu_binop_for<op_code>()>{}, store);
    } else if constexpr (op_code == args::op_code::DIV && ATEN_BINARY_FAST_DIV) {
        // float div (alpha is add / sub only; int32 div is INVALID): DivFast, bf16 narrowing in the same pass.
        static_assert(!has_alpha && !is_int, "aten_binary: div is float, without alpha");
        run_chain<compute_sync_quantum>(shape, load_a, load_b, DivFast<narrow_to_bf16>{}, store);
    } else if constexpr (!has_alpha) {
        using OpElem = typename OpElemFor<op_code, is_int>::type;
        run_chain_then_store<compute_sync_quantum, narrow_to_bf16>(shape, store, load_a, load_b, OpElem{});
    } else if constexpr (is_int) {
        // out = a + alpha_eff * b (mod 2^32). alpha_eff carries sub's sign, so add covers both ops.
        static_assert(
            op_code == args::op_code::ADD || op_code == args::op_code::SUB,
            "aten_binary: alpha is only defined for add/sub");
        using FillAlpha = ckl::FillInt<DataFormat::Int32, ckl::Dst::D2>;
        using ScaleB = ckl::MulIntBinary<DataFormat::Int32, ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>;
        using AddScaled = ckl::AddIntBinary<DataFormat::Int32, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>;
        run_chain_then_store<compute_sync_quantum, false>(
            shape, store, load_a, load_b, FillAlpha{alpha_eff_bits}, ScaleB{}, AddScaled{});
    } else {
        // out = a + alpha_eff * b as one fused MAD: Addcmul computes (value * In1) * In2 + In0 with In1 = 1.0.
        static_assert(
            op_code == args::op_code::ADD || op_code == args::op_code::SUB,
            "aten_binary: alpha is only defined for add/sub");
        using FillOne = ckl::FillBitcast<ckl::Dst::D2>;
        using FusedMad = ckl::Addcmul<DataFormat::Float32, ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D1, ckl::Dst::D0>;
        run_chain_then_store<compute_sync_quantum, narrow_to_bf16>(
            shape, store, load_a, load_b, FillOne{FLOAT32_ONE_BITS}, FusedMad{alpha_eff_bits});
    }
}

// The element that puts a Python-number b into D1: a bit-exact fill of the host's 32-bit word.
template <bool is_int>
struct ScalarFillFor {
    using type = ckl::FillBitcast<ckl::Dst::D1>;
};
template <>
struct ScalarFillFor<true> {
    using type = ckl::FillInt<DataFormat::Int32, ckl::Dst::D1>;
};

// Held b's run structure (compute RT args 3, 4; read only when b_held): a run is run_len consecutive flat tiles that
// share one b page, so the core's first run is run_len - run_pos0 tiles long and every later one run_len (the last one
// clipped). COL: run_len = tile_cols, run_pos0 = the first tile's column. SCALAR: run_len = an image's tiles times the
// innermost broadcast lead dims (a one-element b: the whole tensor, one run per core).
struct BRuns {
    uint32_t run_pos0;  // position of the core's first tile inside its run
    uint32_t run_len;   // flat tiles per run
};

// Bind the b operand (tensor CB or scalar fill) and run combine_block. A template, so only the selected b source
// is instantiated (cb_b_tiles does not exist in scalar_arg).
//
// Held b (b_held, CT arg 11; COL / SCALAR): the reader pushes ONE raw b page per run (the flat tiles sharing that b
// page) and compute holds it across the run. The b input waits for it once per chain call (Upfront) and reads slot 0
// for every tile (Scalar mapping) but never pops (PopPolicy::None hands the pop to this caller, the helper's documented
// caller-managed lifecycle); the loop pops it when the run ends. The chain addresses a DEST group's tiles contiguously
// from the CB front, so a group must not straddle the end of the a / out CB ring (ring_pages, CT arg 12): a run that
// starts at a DEST-group-aligned ring position is one chain call (its groups tile the ring), and only a run starting
// misaligned (after an odd-length run) is split where it crosses the ring's end.
template <
    bool b_is_scalar,
    bool use_fpu,
    bool fused_rne,
    ckl::BroadcastDim b_bcast,
    bool b_held,
    uint32_t ring_pages,
    ckl::InputSpec a_input,
    uint32_t cb_b_tiles,
    uint32_t op_code,
    uint32_t compute_sync_quantum,
    bool has_alpha,
    bool is_int,
    bool narrow_to_bf16,
    class Store>
ALWI void combine_with_b(
    ckl::IterationShape shape,
    DataflowBuffer& a_tiles,
    Store store,
    uint32_t b_scalar_bits,
    uint32_t alpha_eff_bits,
    BRuns runs) {
    using LoadA = ckl::CopyTile<a_input>;
    LoadA load_a{a_tiles};
    static_assert(!b_held || (!b_is_scalar && !use_fpu), "aten_binary: held b is a tensor b on the SFPU chains");
    if constexpr (use_fpu) {
        // bf16 add / sub / mul, tensor b, alpha == 1: both operands through srcA / srcB (bf16 is exact there), one
        // FPU op into fp32 DEST, then the same RNE narrowing. One DEST slot per tile instead of two SFPU operands.
        static_assert(
            !b_is_scalar && !has_alpha && !is_int && narrow_to_bf16 && op_code <= args::op_code::MUL,
            "aten_binary: the FPU variant is bf16 add/sub/mul with a tensor b and alpha == 1");
        constexpr auto b_input = ckl::input(
            cb_b_tiles, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
        // srcB carries b, so an intra-tile broadcast of b is the FPU's own srcB broadcast.
        using FpuOp = ckl::BinaryFpu<fpu_op_for<op_code>(), a_input, ckl::input(b_input, b_bcast), ckl::Dst::D0>;
        DataflowBuffer b_tiles(cb_b_tiles);
        run_chain_then_store<compute_sync_quantum, true>(shape, store, FpuOp{a_tiles, b_tiles});
    } else if constexpr (b_is_scalar) {
        using FillB = typename ScalarFillFor<is_int>::type;
        combine_block<op_code, compute_sync_quantum, has_alpha, is_int, narrow_to_bf16, fused_rne>(
            shape, load_a, FillB{b_scalar_bits}, store, alpha_eff_bits);
    } else {
        constexpr auto b_input =
            b_held
                ? ckl::input(cb_b_tiles, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Scalar)
                : ckl::input(
                      cb_b_tiles,
                      ckl::WaitPolicy::PerBlockSize,
                      ckl::PopPolicy::PerBlockSize,
                      ckl::InputTileMapping::Block);
        // b_bcast None: the reader delivered a fully populated b tile, copied to D1. Col / Row / Scalar: the reader
        // delivered b's raw page and the unpacker broadcasts column 0 / row 0 / element (0,0) into D1 (bf16 through
        // srcB, which holds it exactly; fp32 / int32 by unpack-to-DEST plus an in-DEST hi16/lo16 broadcast, also
        // exact).
        using LoadB = std::conditional_t<
            b_bcast == ckl::BroadcastDim::None,
            ckl::CopyTile<b_input, ckl::Dst::D1>,
            ckl::UnaryBcast<b_bcast, b_input, ckl::Dst::D1>>;
        DataflowBuffer b_tiles(cb_b_tiles);
        if constexpr (!b_held) {
            combine_block<op_code, compute_sync_quantum, has_alpha, is_int, narrow_to_bf16, fused_rne>(
                shape, load_a, LoadB{b_tiles}, store, alpha_eff_bits);
        } else {
            uint32_t left = shape.Wt;  // this core's tiles
            uint32_t pos = runs.run_pos0;
            uint32_t ring_pos = 0;  // the core's first tile sits at the a / out rings' base
            while (left > 0) {
                const uint32_t run_tiles = (runs.run_len - pos < left) ? runs.run_len - pos : left;
                const bool aligned = ring_pos % compute_sync_quantum == 0;  // no DEST group can straddle the ring end
                for (uint32_t done = 0; done < run_tiles;) {
                    const uint32_t seg = (aligned || run_tiles - done < ring_pages - ring_pos) ? run_tiles - done
                                                                                               : ring_pages - ring_pos;
                    combine_block<op_code, compute_sync_quantum, has_alpha, is_int, narrow_to_bf16, fused_rne>(
                        ckl::IterationShape::tiles(seg).block_size(shape.block_tiles),
                        load_a,
                        LoadB{b_tiles},
                        store,
                        alpha_eff_bits);
                    done += seg;
                    ring_pos = (ring_pos + seg) % ring_pages;
                }
                b_tiles.pop_front(1);  // the run's b tile (caller-managed pop: PopPolicy::None above)
                left -= run_tiles;
                pos = 0;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(args::compute_ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(args::compute_ct::CB_B);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(args::compute_ct::CB_OUT);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(args::compute_ct::BLOCK_TILES);
    constexpr uint32_t op_code = get_compile_time_arg_val(args::compute_ct::OP_CODE);
    // host COMPUTE_SYNC_QUANTUM[variant]
    constexpr uint32_t compute_sync_quantum = get_compile_time_arg_val(args::compute_ct::SYNC_QUANTUM);
    constexpr bool has_alpha = get_compile_time_arg_val(args::compute_ct::HAS_ALPHA) != 0;
    // scalar_arg: b is a Python number
    constexpr bool b_is_scalar = get_compile_time_arg_val(args::compute_ct::B_IS_SCALAR) != 0;
    constexpr bool use_fpu = get_compile_time_arg_val(args::compute_ct::USE_FPU) != 0;      // FPU binary variant
    constexpr bool fused_rne = get_compile_time_arg_val(args::compute_ct::FUSED_RNE) != 0;  // bf16 op + RNE fused
    // b's intra-tile broadcast, done by the unpacker (host BROADCAST_DIMS): BroadcastDim value, 0 = None.
    constexpr auto b_bcast = static_cast<ckl::BroadcastDim>(get_compile_time_arg_val(args::compute_ct::B_BCAST));
    static_assert(
        b_bcast == ckl::BroadcastDim::None || !b_is_scalar, "aten_binary: compute broadcasts only a tensor b");
    // Held b (COL / SCALAR): one raw b tile per run of flat tiles sharing it (combine_with_b's run loop).
    constexpr bool b_held = get_compile_time_arg_val(args::compute_ct::B_HELD) != 0;
    // a / out CB ring length (host cb_pages)
    constexpr uint32_t ring_pages = get_compile_time_arg_val(args::compute_ct::RING_PAGES);
    static_assert(
        !b_held || b_bcast == ckl::BroadcastDim::Col || b_bcast == ckl::BroadcastDim::Scalar ||
            b_bcast == ckl::BroadcastDim::Row,
        "aten_binary: held b is a raw COL / SCALAR / ROW (column walk) page");

    const uint32_t core_flat_tiles = get_arg_val<uint32_t>(args::compute_rt::CORE_FLAT_TILES);
    // only read by the alpha chains
    const uint32_t alpha_eff_bits = get_common_arg_val<uint32_t>(args::compute_common::ALPHA_BITS);
    // only read in scalar_arg
    const uint32_t b_scalar_bits = get_common_arg_val<uint32_t>(args::compute_common::B_SCALAR_BITS);
    BRuns runs{0, 0};
    if constexpr (b_held) {
        runs =
            BRuns{get_arg_val<uint32_t>(args::compute_rt::RUN_POS0), get_arg_val<uint32_t>(args::compute_rt::RUN_LEN)};
    }

    // dtype from the CB format (host: data_format = a.dtype on every CB).
    constexpr uint32_t data_format = ckl::dfb_l1_format<cb_a_tiles>();
    static_assert(data_format == ckl::dfb_l1_format<cb_out_tiles>(), "aten_binary: out.dtype must equal a.dtype");
    constexpr bool is_int = data_format == (uint32_t)DataFormat::Int32;
    constexpr bool narrow_to_bf16 = data_format == (uint32_t)DataFormat::Float16_b;
    static_assert(
        is_int || narrow_to_bf16 || data_format == (uint32_t)DataFormat::Float32,
        "aten_binary: dtype must be float32, bfloat16 or int32");

    DataflowBuffer a_tiles(cb_a_tiles);
    DataflowBuffer out_tiles(cb_out_tiles);

    // srcB is configured from cb_a_tiles when there is no b CB (scalar_arg): both operands then share a's format.
    compute_kernel_hw_startup(cb_a_tiles, b_is_scalar ? cb_a_tiles : cb_b_tiles, cb_out_tiles);

    constexpr auto a_input = ckl::input(
        cb_a_tiles, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto out_output =
        ckl::output(cb_out_tiles, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize);

    using Store = ckl::PackTile<out_output>;

#if defined(PROFILE_KERNEL) && !defined(PERF_ZONES_OFF)
    {
        // Instrumentation only: the chain's first per-group wait asks for no more than this, so it is a no-op there.
        MaybeDeviceZoneScope("compute_wait_first");
        const uint32_t first = core_flat_tiles < block_tiles ? core_flat_tiles : block_tiles;
        cb_wait_front(cb_a_tiles, first);
        if constexpr (!b_is_scalar) {
            cb_wait_front(cb_b_tiles, b_held ? 1 : first);
        }
    }
#endif
    MaybeDeviceZoneScope("compute_chain");
    combine_with_b<
        b_is_scalar,
        use_fpu,
        fused_rne,
        b_bcast,
        b_held,
        ring_pages,
        a_input,
        cb_b_tiles,
        op_code,
        compute_sync_quantum,
        has_alpha,
        is_int,
        narrow_to_bf16>(
        ckl::IterationShape::tiles(core_flat_tiles).block_size(block_tiles),
        a_tiles,
        Store{out_tiles},
        b_scalar_bits,
        alpha_eff_bits,
        runs);
}
