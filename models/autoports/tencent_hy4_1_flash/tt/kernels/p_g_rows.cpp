// Prefill, glue, core of tile row r: G_PULL: the experts' sums of its 32 tokens from the adder cores, for the tilize; else the
// untilized expert inputs to their tokens' home cores.
#include "p_x.hpp"
#ifdef SIDE_ARGS
#include "p_side.hpp"
#endif
void kernel_main() {
    const uint32_t X = get_common_arg_val<uint32_t>(0), from = get_common_arg_val<uint32_t>(1), r = get_arg_val<uint32_t>(0);
    constexpr uint32_t IN = 0, OUT = 1;
#ifdef G_PULL
    cb_reserve_back(IN, 48);
    const uint32_t to = get_write_ptr(IN);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t t = 32 * r + i;
        noc_async_read(at(X, RD + t % NR, X + from + t / NR * ROWB), to + i * ROWB, ROWB);
    }
    noc_async_read_barrier();
    cb_push_back(IN, 48);
#else
    cb_reserve_back(IN, 48);
    cb_push_back(IN, 48);  // the tiles landed here in the shuffle
#ifdef SIDE_ARGS
    side_work(get_common_arg_val<uint32_t>(SIDE_ARGS + 3), get_arg_val<uint32_t>(1));  // while they are untilized
#endif
    cb_wait_front(OUT, 48);
    const uint32_t rows = get_read_ptr(OUT);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t t = 32 * r + i;
        noc_async_write(rows + i * ROWB, at(X, t % NHOME, X + PXH + t / NHOME * ROWB), ROWB);
    }
    noc_async_write_barrier();
#endif
}
