// K core of the layer, data movement B, behind the selection: the new tokens' keys of the users whose group lives on this chip, into
// the slots' lists of unfinished groups; with a group's last token its pooled key, appended to the index (d_b.hpp: keys)
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
void keys(const Job& J) {
    if (get_arg_val<uint32_t>(0) != key_core(J.sub)) return;
    const uint32_t B = arg(A_VK), chip = arg(A_CHIP), key = arg(A_KEY) + J.sub * arg(A_KEYS);
    auto run = [] { cb_reserve_back(VGO, 1); cb_push_back(VGO, 1); cb_wait_front(VSB, 1); cb_pop_front(VSB, 1); invalidate_l1_cache(); };
    for (uint32_t u = 0; u < U; ++u) {
        const uint32_t pos = J.pos[u], own = pos >> 2, r = pos & 3;
        if ((int32_t)pos < 0 || (own & 3) != chip) continue;
        wait_eq(B + KIN + u * KINS + 1024, J.seq);
        const uint32_t pg = J.sub * 16 + J.slot[u];
        const uint64_t part = get_noc_addr_from_bank_id<true>(pg & 7, arg(A_PART) + (pg >> 3) * dsa::PARTPAGE);
        run();
        // Nothing makes a user core wait before it sends the next key here, 10 layers later at the earliest: if one came while this one was in use, it
        // is noted where waits that gave up are
        if (*W(B + KIN + u * KINS + 1024) != J.seq) (void)V_GIVE_UP(clock() + 0x80000000, B + KIN + u * KINS + 1024, J.seq);
        noc_async_write_one_packet(B + KW_OUT, part + r * 256, 256);
        if (r == 3) {
            const uint32_t e = (pos >> 8) * 2;
            noc_async_read(part, B + KW_PART, 768);
            noc_async_read(pt_at(J.slot[u], e & ~63u), B + KW_G, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + KW_G)[(e & 63) / 2];
            for (uint32_t i = 0; i < 4; ++i) {  // token i in row 4 i of four [16 x 32] tiles
                volatile tt_l1_ptr uint32_t* s = W(i == 3 ? B + KW_OUT : B + KW_PART + i * 256);
                for (uint32_t f = 0; f < 8; ++f) {
                    volatile tt_l1_ptr uint32_t* d = W(B + KW_TKS + f * 512 + i * 128);
                    for (uint32_t w = 0; w < 8; ++w) d[w] = s[f * 8 + w];
                }
            }
            (void)*W(B + KW_TKS + 4092);
            run();
            dsa::write_key(B + KW_KEY, own >> 2 & 15, get_noc_addr_from_bank_id<true>(p & 7, key + (p >> 3) * KEYPAGE), B + KW_G);
        }
        noc_async_write_barrier();  // the row's and the page's places are used again
    }
}
// user core, any data-movement RISC: the token's key (128 fp32, before its norm) and cos, sin of its position (64 + 64 fp32) to that core.
// tmp: 16 B
void send_key(const Job& J, uint32_t me, uint32_t tk, uint32_t cs, uint32_t tmp) {
    const uint32_t pos = J.pos[me];
    if ((int32_t)pos < 0 || (pos >> 2 & 3) != arg(A_CHIP)) return;
    const uint32_t to = arg(A_KXY + key_core(J.sub)), d = arg(A_VK) + KIN + me * KINS;
    noc_async_write_one_packet(tk, at(to, d), 512);
    noc_async_write_one_packet(cs, at(to, d + 512), 512);
    noc_async_writes_flushed();
    *W(tmp) = J.seq;
    (void)*W(tmp);
    noc_async_write_one_packet(tmp, at(to, d + 1024), 16);
    noc_async_writes_flushed();
}
}  // namespace vs
