// W core, the other data-movement RISC (on the NoC its reader does not use): sends every result of the compute kernel to
// where it is summed or used, in the order the compute kernel produces them. Args: core index, 48 owners, 4 cores of the bank,
// 16 K cores, latent core
#include "dec_dm.hpp"
#include "k_map.h"
using namespace dec;
constexpr uint32_t H = 16;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM1);
    const uint32_t w = get_arg_val<uint32_t>(0), r = w & 3, bank = w >> 2;
    const uint32_t root = get_common_arg_val<uint32_t>(A_ROOT);
    auto owner = [&](uint32_t o, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + o), B + addr); };
    auto peer = [&](uint32_t q, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + OWNERS + q), B + addr); };
    auto kcore = [&](uint32_t c) { return get_arg_val<uint32_t>(1 + OWNERS + 4 + c); };
    auto to_owners = [&](uint32_t n, uint32_t src) {  // this core's row of the partial sums
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t o = (i + w * 3) % n;  // start at different owners
            noc_async_write(B + src + 256 * o, owner(o, IN + 256 * w), 256);
            noc_semaphore_inc(owner(o, S_IN), 1);
        }
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (kind == START) continue;
        if (kind == ENG) {
            take(H);
            for (uint32_t j = 0; j < 15; ++j) {  // tile t of 5 matrices x 96 hidden tiles
                const uint32_t t = 15 * w + j, m = t / 96, h = t % 96;
                noc_async_write(B + OEG + 128 * j, owner(h >> 1, EI + 256 * m + 128 * (h & 1)), 128);
                noc_semaphore_inc(owner(h >> 1, S_EI), 1);
            }
        } else if (kind == HEAD) {
            take(H);
            stamp(B, DM1, it, 0);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* b = L(B + OBEST);
            auto key = [](int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); };
            uint32_t best = 0;
            for (uint32_t i = 2; i < 64; i += 2)
                if (key(b[i]) > key(b[best])) best = i;
            b[65] = chip * 30208 + w * 960 + (uint32_t) reinterpret_cast<volatile tt_l1_ptr float*>(b)[best + 1];
            b[64] = b[best];
            noc_async_write(B + OBEST + 256, at(root, B + BW + 16 * w), 16);
            noc_semaphore_inc(at(root, B + S_BW), 1);
            // the host reads the logits only when it samples itself
            noc_async_write(B + OHD, get_noc_addr_from_bank_id<true>(w & 7, get_common_arg_val<uint32_t>(A_LOGITS) + (w >> 3) * 3840), 3840);
            noc_async_writes_flushed();
            continue;
        } else if (kind == MOE) {
            take(H);
            to_owners(8, OPR);  // latent in (6 owners) and router logits (2)
            stamp(B, DM1, it, 0);
            take(H);
            for (uint32_t q = 0; q < 4; ++q) {  // shared expert: gate and up are split over the bank's readers
                noc_async_write(B + OGU, peer(q, GUIN + 512 * r), 384);
                noc_semaphore_inc(peer(q, S_GU), 1);
            }
            take(H);
            for (uint32_t j = 0; j < 12; ++j) {
                noc_async_write(B + OSD + 256 * j, owner(12 * r + j, IN2 + 256 * bank), 256);
                noc_semaphore_inc(owner(12 * r + j, S_IN2), 1);
            }
            stamp(B, DM1, it, 1);
            take(H);
            stamp(B, DM1, it, 2);
            to_owners(24, OEX);
            take(H);
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t t = 3 * w + j;
                noc_async_write(B + OPO + 128 * j, owner(t >> 1, IN2 + 256 * 8 + 128 * (t & 1)), 128);
                noc_semaphore_inc(owner(t >> 1, S_IN2), 1);
            }
            stamp(B, DM1, it, 3);
        } else if (kind == DENSE) {
            take(H);
            to_owners(OWNERS, OOP);
        } else {
            take(H);
            noc_async_write(B + OQA, at(root, B + QIN + 128 * w), 128);
            noc_semaphore_inc(at(root, B + S_QIN), 1);
            take(H);  // kv_a: to the latent core
            for (uint32_t g = 0; g < 9; ++g) noc_async_write(B + OKV + 256 * g, at(kcore(kmap::K), B + LIN + 8192 * g + 256 * w), 256);
            noc_async_writes_flushed();
            noc_semaphore_inc(at(kcore(kmap::K), B + S_KV), 1);
            take(H);
            stamp(B, DM1, it, 0);
            {
                const uint32_t part = w & 1;  // the head's plain query: 4 tiles from part 0, 2 from part 1
                for (uint32_t q = r & 2; q < (r & 2) + 2; ++q) {
                    noc_async_write(B + AO, peer(q, QP + 256 * part), part ? 128 : 256);
                    noc_semaphore_inc(peer(q, S_PAIR), 1);
                }
                noc_async_writes_flushed();
            }
            // the head's scores input, 32 values to each K core: row w / 2 of its q tile, in two faces
            auto to_k = [&](uint32_t src, uint32_t tile, uint32_t c) {
                const uint32_t d = B + KBLK + kmap::OFF_Q + tile * kmap::SLOT + (w >> 1) * 32;
                noc_async_write_one_packet_set_state(at(kcore(c), 0), 32);
                noc_async_write_one_packet_with_state(B + src, d);
                noc_async_write_one_packet_with_state(B + src + 32, d + 512);  // arrives second: K cores wait for its last word
            };
            if (w & 1) {
                take(H);  // rotary part: high and low halves, 2 x 2 tiles
                for (uint32_t t = 0; t < 4; ++t) to_k(OQR + 64 * t, 16 + t, t);
                noc_async_writes_flushed();
                for (uint32_t t = 0; t < 4; ++t) noc_semaphore_inc(at(kcore(t), B + KBLK + kmap::CNT_ROT), 1);
            }
            take(H);
            for (uint32_t t = 0; t < 8; ++t) to_k(OQV + 64 * t, 8 * (w & 1) + t, 8 * (w & 1) + t);
            stamp(B, DM1, it, 1);
            take(H);
            stamp(B, DM1, it, 2);
            to_owners(OWNERS, OOP);
            stamp(B, DM1, it, 3);
        }
        noc_async_writes_flushed();
        wait_for(B + S_X, it + 2);
        stamp(B, DM1, it, 4);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
