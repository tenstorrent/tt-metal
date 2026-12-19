// SPDX-License-Identifier: Apache-2.0
// Included inside pf after the split BF16 gather definitions.
namespace dense_page {
static_assert(values == KV_ROWS);

// The last physical page can contain future rows of this window.
// Match the old zero padding before QK and PV, including partial faces.
inline void trim(uint32_t dst, uint32_t valid) {
    for (uint32_t tile = 0; tile < 4; ++tile) {
        for (uint32_t face = 0; face < 4; ++face) {
            const auto n = rows((face / 2) * 16, 16, valid);
            if (n < 16) {
                zero(dst + tile * 2048 + face * 512 + n * 32, (16 - n) * 32);
            }
        }
    }
}

template <uint32_t Half>
inline void gather(uint32_t count) {
    // The packed 32 x 512 BF16 source is immutable after cache_barrier.
    // Read disjoint groups of four whole tiles on the two NoCs.
    const auto id = get_arg_val<uint32_t>(0);
    const auto pages = index_tiles(count);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const auto queue = pass ? (Half ? value_peer : values) : (Half ? key_peer : K_T);
        for (uint32_t first = 0; first < pages;) {
            // A 64-tile ring holds two K batches or one V batch.
            // Short K tails are issued one page at a time.
            const uint32_t batch = pass ? 8 : first + 4 <= pages ? 4 : 1;
            cb_reserve_back(queue, batch * 8);
            const auto dst = get_write_ptr(queue) + Half * 8192;
            const auto src = get_read_ptr(IK) + pass * 16384 + Half * 8192;
            for (uint32_t j = 0; j < batch; ++j) {
                // Rotate requests to distribute simultaneous reads.
                // Push the entire batch only when every slot has landed.
                const auto offset = (j + id + Half * 2) & (batch - 1);
                const auto page = first + offset;
                const auto target = dst + offset * 16384;
                if (page < pages) {
                    const auto xy = get_arg_val<uint32_t>(9 + owner(page));
                    noc_async_read(get_noc_addr(xy >> 16, xy & 65535, src), target, 8192);
                } else {
                    zero(target, 8192);
                }
            }
            noc_async_read_barrier();
            if (first + batch >= pages && count % 32) {
                trim(dst + (pages - 1 - first) * 16384, count % 32);
                noc_async_read_barrier();
            }
            cb_push_back(queue, batch * 8);
            first += batch;
        }
    }
}
}  // namespace dense_page
