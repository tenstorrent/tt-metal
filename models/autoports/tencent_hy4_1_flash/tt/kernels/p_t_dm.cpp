// Prefill, start: the embeddings of this core's 32 tokens (its BN hidden tiles of them) as rows for the tilize, then the tiles to all
// four streams; the parts and post weights that the first boundary adds are cleared.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), ids = get_common_arg_val<uint32_t>(1), emb = get_common_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(0), k0 = get_arg_val<uint32_t>(1);  // tile row of this chip, first hidden tile
    constexpr uint32_t RM = 0, OUT = 1, W = BN * 64;
    auto zero = [&](uint32_t a, uint32_t n) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
        for (uint32_t i = 0; i < n / 4; ++i) p[i] = 0;
    };
    cb_reserve_back(RM, BN);
    const uint32_t to = get_write_ptr(RM);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, ids + row * 128), to, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t id[32];
    for (uint32_t i = 0; i < 32; ++i) id[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to)[i];
    for (uint32_t i = 0; i < 32; ++i) noc_async_read(get_noc_addr_from_bank_id<true>(id[i] & 7, emb + (id[i] >> 3) * 6144 + k0 * 64), to + i * W, W);
    zero(B + B_PART, 4 * BN * 2048);
    zero(B + B_PP, 8192);
    noc_async_read_barrier();
    cb_push_back(RM, BN);
    cb_wait_front(OUT, BN);
    for (uint32_t s = 1; s < 4; ++s) noc_async_write(B + B_RES, get_noc_addr(my_x[noc_index], my_y[noc_index], B + B_RES + s * BN * 4096), BN * 4096);
    noc_async_write_barrier();
}
