// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both RISCs use CB16 as a fixed-address ring after the projection.
// 10 live 6144-byte slots precede the fence, and the first immutable
// latent column begins at offset 65536.
namespace reader_store {
static_assert(NEMO_READER_STORE >= 1 && NEMO_READER_STORE <= 3);
static_assert(get_compile_time_arg_val(0) == 32 && get_compile_time_arg_val(2) == 4096);
static_assert(MOE_GROUP == 32 && MOE_PACK_ROWS && MOE_LANES == 3);
static_assert(!MOE_PAIRS && !MOE_COLUMN_READS && !MOE_STAGES && !MOE_DEFER_SCATTER);
constexpr uint32_t lag = NEMO_READER_STORE == 2 ? 2 : 1;
inline auto signal() { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(16) + 65472); }
#ifdef NEMO_DUAL_EXPERT
template <typename Record>
inline void store(Record entry, uint32_t bank, uint32_t g) {
    // Scores, IDs and products use the same interleaved DRAM mapping.
    constexpr auto a = TensorAccessorArgs<5>();
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(NEMO_STORE_ADDRESS), 2048);
    cb_wait_front(17, 3);
    const uint32_t src = get_read_ptr(17);
    for (uint32_t i = 0; i < entry[1]; ++i) {
        auto addr = out.get_noc_addr(entry[2 + i]) + 192 * bank;
        noc_async_write_one_packet(src + 192 * i, addr, 192);
    }
    noc_async_write_barrier();
    cb_pop_front(17, 3);
    noc_semaphore_set(signal(), g + 1);
}
#endif
}  // namespace reader_store
