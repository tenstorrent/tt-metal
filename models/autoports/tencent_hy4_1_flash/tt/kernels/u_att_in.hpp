// user core, first RISC: what comes before the attention of a sparse layer (u_dsa.hpp): the token's row and key, the index query and the
// query on the latents of all chips
#pragma once
#include "u_att_dm.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_kb.hpp"
namespace d16 {
struct AttendIn {
    const Attend& a;
    const uint32_t* lanes;
    Attend::Ahead& h;  // units read while this RISC waits
    void reached_ahead(uint32_t sem, uint32_t v) const {  // wait_for, with reads in between
        for (uint32_t i = 0; i < 40 && !reached(sem, v); ++i) {
            a.ahead(h);
            invalidate_l1_cache();
        }
        wait_for(sem, v);
    }
    inline void packet(uint32_t src, uint32_t len, uint32_t lane, uint32_t slot) const {  // its last 16 B: the item's number
        const uint32_t B = a.B;
        L(src + len)[3] = a.item + 1;
        (void)L(src + len)[3];
        noc_async_write_one_packet(src, at(lanes[lane], B + slot), len + TAIL);
    }
    // f(c) for every chip as soon as here(c) holds; the own chip's part is there
    template <class H, class F>
    inline void chips(H here, F f) const {
#ifdef U_BAIL
        const uint32_t t0 = get_timestamp_32b();
#endif
        for (uint32_t todo = 15; todo;) {
            invalidate_l1_cache();
            for (uint32_t c = 0; c < 4; ++c) {
                if (!(todo >> c & 1)) continue;
                const uint32_t w = here(c);
                if (w && *L(w) != a.item + 1
#ifdef U_BAIL
                    && !gave_up(t0, w, a.item + 1)
#endif
                ) continue;
                f(c);
                todo &= ~(1u << c);
            }
            if (todo) a.ahead(h);
        }
    }
    void token(const vs::Job& J) const {  // the compute kernel has made the row
        const uint32_t B = a.B;
        invalidate_l1_cache();
        *L(B + URDY) = a.seq;
        for (uint32_t i = 0; i < 16; ++i) L(B + VUK + vs::UW)[i] = L(B + UHW)[i];
        vs::send_key(J, a.me, B + ULAT + 576 * 4, B + UROT, B + UHW + 1024);
    }
    void index() const {  // [bank][4 rows x 16]: head bank / 2, its values 64 (bank % 2) ..
        const uint32_t B = a.B, me = a.me, to = B + VUK + vs::UQ;
        packet(B + UIT, H16, me & 1, LIQ + (me >> 1) * IPK);
        chips([&](uint32_t c) { return c == a.chip ? 0 : B + UIP + c * IPK + H16 + 12; },
              [&](uint32_t c) {
                  Tx tx;
                  tx.begin(32);
                  const uint32_t self = Tx::core(my_x[noc_index] | my_y[noc_index] << 8);
                  uint32_t s = c == a.chip ? B + UIT : B + UIP + c * IPK;
                  for (uint32_t b = 0; b < 8; ++b)
                      for (uint32_t f = 0; f < 4; ++f, s += 32) tx.send(self, s, to + ((b & 1) * 4 + f) * 512 + c * 128 + (b >> 1) * 32);
                  tx.end();
              });
        noc_async_write_barrier();
        *L(B + VUK + vs::V_IN) = a.seq;
    }
    void query() const {  // 36 pieces [8 heads x 16] a chip: 32 latent, 4 rotary
        const uint32_t B = a.B, me = a.me;
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t q = 3 * me + p;
            packet(B + UQST + a.chip * 3 * QPK + p * QPK, QPK - TAIL, q & 1, LQV + (q >> 1) * QPK);
        }
        for (uint32_t p = 0; p < 3; ++p)
            chips([&](uint32_t c) { return c == a.chip ? 0 : B + UQST + (c * 3 + p) * QPK + QPK - 4; },
                  [&](uint32_t c) {
                      const uint32_t s = B + UQST + (c * 3 + p) * QPK, d = B + UQT + (c >> 1) * 1024 + (c & 1) * 256;
                      for (uint32_t i = 0; i < 12; ++i) {
                          const uint32_t j = p * 12 + i;
                          noc_async_write_one_packet(s + i * 256, get_noc_addr(d + (j >> 1) * 2048 + (j & 1) * 512), 256);
                      }
                  });
        noc_async_write_barrier();
    }
};
}  // namespace d16
