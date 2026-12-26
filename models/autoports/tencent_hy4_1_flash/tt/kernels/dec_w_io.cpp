// W core, the other data-movement RISC (on the NoC its reader does not use): sends every result of the compute kernel to
// where it is summed or used, in the order the compute kernel produces them. Args: core index, 48 owners, 4 cores of the bank
#include "dec_dm.hpp"
using namespace dec;
constexpr uint32_t H = 16;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM1);
    const uint32_t w = get_arg_val<uint32_t>(0), r = w & 3, bank = w >> 2;
    const uint32_t root = get_common_arg_val<uint32_t>(A_ROOT);
    auto owner = [&](uint32_t o, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + o), B + addr); };
    auto peer = [&](uint32_t q, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + OWNERS + q), B + addr); };
    auto to_owners = [&](uint32_t n, uint32_t src) {  // this core's row of the partial sums
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t o = (i + w * 3) % n;  // start at different owners
            noc_async_write(B + src + 256 * o, owner(o, IN + 256 * w), 256);
            noc_semaphore_inc(owner(o, S_IN), 1);
        }
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (kind == MOE) {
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
        } else {
            take(H);
            noc_async_write(B + OQA, at(root, B + QIN + 128 * w), 128);
            noc_semaphore_inc(at(root, B + S_QIN), 1);
            take(H);  // kv_a: to the latent core (attention block)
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
            take(H);  // the head's scores input: to its K core (attention block)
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
}
