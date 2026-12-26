// K cores, data movement helpers
#pragma once
#include "u_dm.hpp"
#include "u_k.hpp"
namespace d16 {
constexpr uint32_t SIG_A = 3, SIG_B = 4;
// o of heads h0..h0+7, tiles d0.. ([16 users x 32], this user's row) to the heads' first W cores, then a count
inline void send_out(uint32_t B, const uint32_t* wcore, uint32_t user, uint32_t h0, uint32_t d0, bool last) {
    Tx tx;
    tx.begin(32);
    for (uint32_t h = h0; h < h0 + K_HEADS / 2; ++h) {
        uint32_t s = B + KO + d0 * 1024 + h * 32, d = B + OL + d0 * 1024 + user * 32;
        for (uint32_t t = 0; t < K_CT; ++t, s += 1024, d += 1024) {
            tx.send(wcore[h], s, d);
            tx.send(wcore[h], s + 512, d + 512);
        }
    }
    tx.end();
    if (last) {
        noc_async_writes_flushed();
        for (uint32_t h = h0; h < h0 + K_HEADS / 2; ++h) noc_semaphore_inc(at(get_common_arg_val<uint32_t>(KA_W + h), B + S_KO), 1);
    }
}
// a row that is not in use: only the count, and only after this layer's query, else it could complete the count of the layer before
inline void skip_out(uint32_t B, uint32_t h0, uint32_t seq) {
    wait_for(B + S_KQ, seq * WS);
    for (uint32_t h = h0; h < h0 + K_HEADS / 2; ++h) noc_semaphore_inc(at(get_common_arg_val<uint32_t>(KA_W + h), B + S_KO), 1);
}
}  // namespace d16
