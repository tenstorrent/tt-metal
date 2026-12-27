// W core, the other data-movement RISC (on the NoC its reader does not use): sends every result of the compute kernel to
// where it is summed or used, in the order the compute kernel produces them. Args: core index, 48 owners, 4 cores of the bank,
// 16 K cores, latent core
#include "dec_dm.hpp"
#include "k_map.h"
#include "d_dm.h"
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
        auto o = [&](uint32_t i) { return (i + w * 3) % n; };  // start at different owners
        write_and_count(
            n, [&](uint32_t i) { noc_async_write(B + src + 256 * o(i), owner(o(i), IN + 256 * w), 256); }, [&](uint32_t i) { return owner(o(i), S_IN); });
    };
    // the layer's output, while the matmul makes it: an event per 4 tiles, those of two owners
    auto stream_owners = [&](uint32_t it) {
        for (uint32_t o = 0; o < OWNERS; o += 2) {
            take(H);
            if (o == 0) stamp(B, DM1, it, 2);
            write_and_count(
                2, [&](uint32_t i) { noc_async_write(B + OOP + 256 * (o + i), owner(o + i, IN + 256 * w), 256); }, [&](uint32_t i) { return owner(o + i, S_IN); });
        }
        stamp(B, DM1, it, 3);
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
#ifdef ENG_EARLY  // the next item's results come before its input and go to a buffer of their own (EI)
        const bool eng_next = it + 1 < item0 + items && entry(B, it + 1, ntab)[T_KIND] == ENG;
#else
        constexpr bool eng_next = false;
#endif
#ifdef Q_XCHG
        const uint32_t ex = cnt[0];  // number of the item's first exchange, as the lanes count
        cnt[0] += kind == START ? 0 : kind == ENG ? 5 : kind == MOE ? 3 : kind == SWA || kind == DSA ? 2 : 1;
#endif
        if (kind == START) continue;
        if (kind == ENG) {
            take(H);
            write_and_count(
                15,
                [&](uint32_t j) {  // tile t of 5 matrices x 96 hidden tiles
                    const uint32_t t = 15 * w + j, m = t / 96, h = t % 96;
                    noc_async_write(B + OEG + 128 * j, owner(h >> 1, EI + 256 * m + 128 * (h & 1)), 128);
                },
                [&](uint32_t j) { return owner((15 * w + j) % 96 >> 1, S_EI); });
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
            count_up(at(root, B + S_BW));
            // the host reads the logits only when it samples itself
            noc_async_write(B + OHD, get_noc_addr_from_bank_id<true>(w & 7, get_common_arg_val<uint32_t>(A_LOGITS) + (w >> 3) * 3840), 3840);
            noc_async_writes_flushed();
            continue;
        } else if (kind == MOE) {
            take(H);
            to_owners(8, OPR);  // latent in (6 owners) and router logits (2)
            stamp(B, DM1, it, 0);
            take(H);
            write_and_count(  // shared expert: gate and up are split over the bank's readers
                4, [&](uint32_t q) { noc_async_write(B + OGU, peer(q, GUIN + 512 * r), 384); }, [&](uint32_t q) { return peer(q, S_GU); });
            take(H);
            write_and_count(
                12, [&](uint32_t j) { noc_async_write(B + OSD + 256 * j, owner(12 * r + j, IN2 + 256 * bank), 256); }, [&](uint32_t j) { return owner(12 * r + j, S_IN2); });
            stamp(B, DM1, it, 1);
            take(H);
            stamp(B, DM1, it, 2);
            to_owners(24, OEX);
            take(H);
            write_and_count(
                3, [&](uint32_t j) { noc_async_write(B + OPO + 128 * j, owner(3 * w + j >> 1, IN2 + 256 * 8 + 128 * (3 * w + j & 1)), 128); },
                [&](uint32_t j) { return owner(3 * w + j >> 1, S_IN2); });
            stamp(B, DM1, it, 3);
        } else if (kind == DENSE) {
            stream_owners(it);
        } else {
            take(H);
#ifdef Q_XCHG  // tests: what an exchange of the query between the chips costs. Chip c gives the 32 values of cores 4 i + c
            if (r == chip) {
                const uint32_t lane = dsa::arg(dsa::A_LXY);
                noc_async_write(B + OQA, at(lane, B + LS + (ex % GENS * 4 + chip) * PKT + bank * 128), 128);
                count_up(at(lane, B + S_O));
            }
#else
            noc_async_write(B + OQA, at(root, B + QIN + 128 * w), 128);
            count_up(at(root, B + S_QIN));
#endif
            if (kind == DSA) {  // the K cores of d_map.h: sums on cores 0-19, latent queries by way of the lanes
                const uint32_t K0 = dsa::arg(dsa::A_B), LB = dsa::arg(dsa::A_L);
                take(H);  // kv_a, 12 pieces: latent 8, krot, token key 2, head weights
                auto o = [&](uint32_t i) { return (i + 11 + w) % 12; };
                write_and_count(
                    12, [&](uint32_t i) { noc_async_write(B + OKV + 256 * o(i), dsa::kat(8 + o(i), K0 + dsa::SUMIN + w * 256), 256); },
                    [&](uint32_t i) { return dsa::kat(8 + o(i), K0 + dsa::C_SUM); });
                take(H);  // index query of this bank's 64 values
                noc_async_write(B + OIQ, dsa::kat(bank, K0 + dsa::SUMIN + r * 256), 256);
                count_up(dsa::kat(bank, K0 + dsa::C_SUM));
                stamp(B, DM1, it, 0);
                take(H);  // the head's query: its plain part to the bank, the rotary one (reader 3) to both lanes
                const uint32_t dst = LB + dsa::LX1 + chip * dsa::X1 + bank * 32;
                if (r < 3) {
                    write_and_count(
                        4, [&](uint32_t q) { noc_async_write(B + AO, peer(q, QP + 128 * r), 128); }, [&](uint32_t q) { return peer(q, S_PAIR); });
                } else {
                    for (uint32_t l = 0; l < 2; ++l) {
                        for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(B + OQR + (l * 2 + f) * 32, at(dsa::arg(dsa::A_LXY + l), dst + (16 + f) * 256), 32);
                        count_up(at(dsa::arg(dsa::A_LXY + l), LB + dsa::L_OWN + 16));
                    }
                }
                take(H);  // query on latents 128 r ..
                const uint32_t lane = dsa::arg(dsa::A_LXY + (r >> 1));
                for (uint32_t i = 0; i < 8; ++i) noc_async_write_one_packet(B + OQV + i * 32, at(lane, dst + ((r & 1) * 8 + i) * 256), 32);
                count_up(at(lane, LB + dsa::L_OWN + 16));
                stamp(B, DM1, it, 1);
                stream_owners(it);
                noc_async_writes_flushed();
                wait_for(B + S_X, it + 2);
                stamp(B, DM1, it, 4);
                continue;
            }
            take(H);  // kv_a: to the latent core
            for (uint32_t g = 0; g < 9; ++g) noc_async_write(B + OKV + 256 * g, at(kcore(kmap::K), B + LIN + 8192 * g + 256 * w), 256);
            noc_async_writes_flushed();
            noc_semaphore_inc(at(kcore(kmap::K), B + S_KV), 1);
            take(H);
            stamp(B, DM1, it, 0);
            {
                const uint32_t part = w & 1;  // the head's plain query: 4 tiles from part 0, 2 from part 1
                write_and_count(
                    2, [&](uint32_t q) { noc_async_write(B + AO, peer((r & 2) + q, QP + 256 * part), part ? 128 : 256); },
                    [&](uint32_t q) { return peer((r & 2) + q, S_PAIR); });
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
            stream_owners(it);
        }
        noc_async_writes_flushed();
        if (!eng_next) wait_for(B + S_X, it + 2);
        stamp(B, DM1, it, 4);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
