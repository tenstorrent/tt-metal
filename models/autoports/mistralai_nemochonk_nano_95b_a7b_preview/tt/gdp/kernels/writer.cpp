// GDP decode stage, standalone writer (BRISC). Per (user u, head h) item: p (row 3 of the 2 cb_out tiles) to row u of
// the output tiles 2h, 2h+1; the new fp32 state to the user's slot.
// Compile-time args: TensorAccessorArgs of out, state, slots. Runtime args: 3 addresses, items, (u, h) pairs.
#include "api/dataflow/dataflow_api.h"
#include "gdp_dataflow.h"

using namespace gdp;

void kernel_main() {
    constexpr auto a_out = TensorAccessorArgs<0>();
    constexpr auto a_state = TensorAccessorArgs<a_out.next_compile_time_args_offset()>();
    constexpr auto a_slot = TensorAccessorArgs<a_state.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const auto out = TensorAccessor(a_out, get_arg_val<uint32_t>(arg++), BF16_TILE);
    const auto state = TensorAccessor(a_state, get_arg_val<uint32_t>(arg++), FP32_TILE);
    const auto slots = TensorAccessor(a_slot, get_arg_val<uint32_t>(arg++), 128);
    const uint32_t items = get_arg_val<uint32_t>(arg++);

    // slot table into the tail of the scratch CB (reader uses the other half of the same 256 B)
    const uint32_t slot_l1 = get_write_ptr(cb_prj) + PROJ_TILES * BF16_TILE + 128;
    noc_async_read_page(0, slots, slot_l1);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* slot_tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);

    for (uint32_t it = 0; it < items; ++it) {
        const uint32_t u = get_arg_val<uint32_t>(arg++);
        const uint32_t h = get_arg_val<uint32_t>(arg++);
        const uint32_t sh = slot_tab[u] * 6 + h;

        cb_wait_front(cb_out, 2);
        const uint32_t o_l1 = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < 2; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t src = o_l1 + t * BF16_TILE + row_off(3, f);
                noc_async_write(src, out.get_noc_addr(2 * h + t, row_off(u, f)), HALF_ROW);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 2);

        cb_wait_front(cb_sn, state_tiles);
        const uint32_t s_l1 = get_read_ptr(cb_sn);
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_write_page(sh * state_tiles + t, state, s_l1 + t * FP32_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_sn, state_tiles);
    }
}
