// latent core, data movement: the W cores' partial sums of kv_a in, the token's row to every K core. Args: 16 K cores
#include "dec_dm.hpp"
#include "bnd.hpp"
#include "k_map.h"
using namespace dec;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (entry(B, it, ntab)[T_KIND] != SWA) continue;
        wait_for(B + S_KV, WS * ++cnt[0]);
        stamp(B, DM0, it, 0);
        give(bnd::H_P);
        take(bnd::H_STATS);
        for (uint32_t c = 0; c < kmap::K; ++c) noc_async_write(B + LTOK, at(get_arg_val<uint32_t>(c), B + KTOK), kmap::TOKEN);
        noc_async_writes_flushed();  // a count may overtake data
        for (uint32_t c = 0; c < kmap::K; ++c) noc_semaphore_inc(at(get_arg_val<uint32_t>(c), B + KBLK + kmap::CNT_KV), 1);
        stamp(B, DM0, it, 1);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
