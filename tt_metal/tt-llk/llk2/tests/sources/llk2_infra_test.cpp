// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Infrastructure ops (CONTRACT.md OP-SYNC, OP-DEST-RING, OP-DATAFLOW, OP-READ-VALUE) driven through copy -> pack
// chains. One kernel body for all three threads. SCENARIO selects the op under test:
//
//   SCENARIO 0  chain    BLOCKS blocks of TILES tiles: copy A -> Dest -> pack Res. Exercises the Dest ring (sections
//                        reused BLOCKS / SECTIONS times, reserve/release order) and the implicit math -> pack /
//                        pack -> math hand-offs; LLK2 adds complete<Thread::Math>(packed) (pack -> math WAR).
//   SCENARIO 1  dataflow A preloaded in buffer 0; each block: wait_front(A) -> copy -> pack into buffer 16 (MID, capacity
//                        TILES pages: real back-pressure and wrap) -> wait_front(MID) -> copy -> pack into buffer 8 (Res).
//   SCENARIO 2  read     word INDEX of buffer 1's front tile (B, UInt32 data) is the tile count N (uint32, or the uint16
//                        half when WORD16); word INDEX+1 (resp. the next uint16) is a flag: odd -> tiles go out reversed.
//                        N and the flag drive loop counts and addresses on all three threads.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only (tile_regs_*, copy_tile, pack_tile, cb-style buffer calls, read_tile_value)
//   LLK2_TEST_IMPL 1  hybrid (dataflow / read: the LLK2 infra piece; its Tensors' addresses feed LLK1 copy/pack)
//   LLK2_TEST_IMPL 2  LLK 2.0 only

#include <cstdint>

#include "llk1_ref.h" // params.h: formats, TILES, BLOCKS, SCENARIO, SECTIONS, INDEX, WORD16, LLK2_TEST_IMPL
#include "llk2_test_dataflow_buffer.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

using llk2_test::DataflowBuffer;

constexpr std::uint32_t l1_word = 16; // buffer pointers count 16-byte words

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#define LLK2_DEST_SECTIONS SECTIONS
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = llk::kernel_dest_format;

inline constexpr auto& blk_in    = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& blk_out   = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& blk_acc   = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr auto& one_in    = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, in_format>;
inline constexpr auto& one_out   = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, out_format>;
inline constexpr auto& one_acc   = llk::dst_spec<llk::default_tile_dim, llk::default_tile_dim, acc_format>;
inline constexpr auto& param_spc = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, DataFormat::UInt32>;
static_assert(llk::kernel_dest_sections == SECTIONS);
static_assert(llk::resolved<llk::pack_op, blk_acc, blk_out, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
using BlkRing = llk::DestRing<blk_acc>;
using OneRing = llk::DestRing<one_acc>;
#endif

#if LLK2_TEST_IMPL != 2
/// LLK1: TILES tiles from L1 byte address src (consecutive tiles of tile_in bytes) through Dest to dst.
inline void llk1_block(std::uint32_t src, std::uint32_t tile_in, std::uint32_t dst, std::uint32_t tile_out, std::uint32_t tiles)
{
    llk1_ref::tile_regs_acquire();
    for (std::uint32_t t = 0; t < tiles; ++t)
    {
        llk1_ref::copy_tile(src + t * tile_in, t);
    }
    llk1_ref::tile_regs_commit();
    llk1_ref::tile_regs_wait();
    for (std::uint32_t t = 0; t < tiles; ++t)
    {
        llk1_ref::pack_tile(t, dst + t * tile_out);
    }
    llk1_ref::tile_regs_release();
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    // The harness's tile sizes count 16-byte words; L1 addresses and page sizes below are bytes.
    const std::uint32_t tile_in  = params.TILE_SIZE_UNPACK_A * l1_word;
    const std::uint32_t tile_out = params.TILE_SIZE_PACK * l1_word;
#if LLK2_TEST_IMPL != 2
    llk1_ref::hw_configure(params.TILE_SIZE_PACK);
    llk1_ref::copy_init<false>();
#endif

#if SCENARIO == 0 // ---------------------------------------------------------------- chain: Dest ring + sync
#if LLK2_TEST_IMPL == 2
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto y   = llk::copy(llk::Tensor<blk_in>(params.buffer_A[b * TILES]), llk::reserve_back<BlkRing>());
        const auto out = llk::pack(y, llk::Tensor<blk_out>(params.buffer_Res[b * TILES]));
        llk::release(y);
        llk::complete<llk::Thread::Math>(out); // pack -> math: math waits until the packer has written out
    }
#else
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_block(params.buffer_A[b * TILES], tile_in, params.buffer_Res[b * TILES], tile_out, TILES);
    }
#endif

#elif SCENARIO == 1 // -------------------------------------------------------------- dataflow buffers
    DataflowBuffer in(0, params.buffer_A[0], tile_in, BLOCKS * TILES);
    DataflowBuffer mid(16, params.buffer_B[0], tile_out, TILES);
    DataflowBuffer out(8, params.buffer_Res[0], tile_out, BLOCKS * TILES);
    in.preload(BLOCKS * TILES);
#if LLK2_TEST_IMPL == 2
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x = llk::wait_front<blk_in>(in);
        const auto y = llk::copy(x, llk::reserve_back<BlkRing>());
        llk::release(x);
        const auto m = llk::reserve_back<blk_out>(mid);
        llk::pack(y, m);
        llk::release(y);
        llk::release(m);
        const auto x2 = llk::wait_front<blk_out>(mid);
        const auto y2 = llk::copy(x2, llk::reserve_back<BlkRing>());
        llk::release(x2);
        const auto o = llk::reserve_back<blk_out>(out);
        llk::pack(y2, o);
        llk::release(y2);
        llk::release(o);
    }
#elif LLK2_TEST_IMPL == 1
    // LLK2 dataflow (Tensors, release), LLK1 copy / pack at the Tensors' addresses (CONTRACT.md hybrid interop).
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x = llk::wait_front<blk_in>(in);
        const auto m = llk::reserve_back<blk_out>(mid);
        llk1_block(x.address, tile_in, m.address, tile_out, TILES);
        llk::release(x);
        llk::release(m);
        const auto x2 = llk::wait_front<blk_out>(mid);
        const auto o  = llk::reserve_back<blk_out>(out);
        llk1_block(x2.address, tile_out, o.address, tile_out, TILES);
        llk::release(x2);
        llk::release(o);
    }
#else
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        in.wait_front(TILES);
        mid.reserve_back(TILES);
        llk1_block(in.get_read_ptr() * l1_word, tile_in, mid.get_write_ptr() * l1_word, tile_out, TILES);
        in.pop_front(TILES);
        mid.push_back(TILES);
        mid.wait_front(TILES);
        out.reserve_back(TILES);
        llk1_block(mid.get_read_ptr() * l1_word, tile_out, out.get_write_ptr() * l1_word, tile_out, TILES);
        mid.pop_front(TILES);
        out.push_back(TILES);
    }
#endif

#elif SCENARIO == 2 // -------------------------------------------------------------- read_value
    DataflowBuffer pb(1, params.buffer_B[0], params.TILE_SIZE_UNPACK_B * l1_word, 1);
    pb.preload(1);
    std::uint32_t n = 0, flag = 0;
#if LLK2_TEST_IMPL == 0
    pb.wait_front(1);
    const std::uint32_t pbase = pb.get_read_ptr() * l1_word;
#if WORD16
    const std::uint32_t w0 = llk1_ref::read_tile_value(pbase, INDEX / 2), w1 = llk1_ref::read_tile_value(pbase, (INDEX + 1) / 2);
    n    = (w0 >> (16 * (INDEX % 2))) & 0xffff;
    flag = (w1 >> (16 * ((INDEX + 1) % 2))) & 0xffff;
#else
    n    = llk1_ref::read_tile_value(pbase, INDEX);
    flag = llk1_ref::read_tile_value(pbase, INDEX + 1);
#endif
#else
    const auto p = llk::wait_front<param_spc>(pb);
#if WORD16
    n    = llk::read_value<std::uint16_t>(p, INDEX);
    flag = llk::read_value<std::uint16_t>(p, INDEX + 1);
#else
    n    = llk::read_value(p, INDEX);
    flag = llk::read_value(p, INDEX + 1);
#endif
#endif
    for (std::uint32_t i = 0; i < n; ++i)
    {
        const std::uint32_t j = (flag & 1) ? n - 1 - i : i;
#if LLK2_TEST_IMPL == 2
        const auto y = llk::copy(llk::Tensor<one_in>(params.buffer_A[i]), llk::reserve_back<OneRing>());
        llk::pack(y, llk::Tensor<one_out>(params.buffer_Res[j]));
        llk::release(y);
#else
        llk1_block(params.buffer_A[i], tile_in, params.buffer_Res[j], tile_out, 1);
#endif
    }
#if LLK2_TEST_IMPL == 0
    pb.pop_front(1);
#else
    llk::release(p);
#endif
#endif
    (void)tile_in;
    (void)tile_out;
}
