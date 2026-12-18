// GDP decode stage, standalone reader (NCRISC). Per (user u, head h) item: prefetches the fp32 state, the conv
// history and the head constants (activation independent), then reads the head's projection tiles, builds the item
// tile / z / gate tiles, and writes the shifted conv history back in place.
// Compile-time args: TensorAccessorArgs of proj, conv, state, hconst_bf16, hconst_f32, const_bf16, const_f32, slots.
// Runtime args: 8 addresses (same order), items, then (u, h) pairs.
#include "api/dataflow/dataflow_api.h"
#include "gdp_dataflow.h"

using namespace gdp;

void kernel_main() {
    constexpr auto a_proj = TensorAccessorArgs<0>();
    constexpr auto a_conv = TensorAccessorArgs<a_proj.next_compile_time_args_offset()>();
    constexpr auto a_state = TensorAccessorArgs<a_conv.next_compile_time_args_offset()>();
    constexpr auto a_hcb = TensorAccessorArgs<a_state.next_compile_time_args_offset()>();
    constexpr auto a_hcf = TensorAccessorArgs<a_hcb.next_compile_time_args_offset()>();
    constexpr auto a_ccb = TensorAccessorArgs<a_hcf.next_compile_time_args_offset()>();
    constexpr auto a_ccf = TensorAccessorArgs<a_ccb.next_compile_time_args_offset()>();
    constexpr auto a_slot = TensorAccessorArgs<a_ccf.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const auto proj = TensorAccessor(a_proj, get_arg_val<uint32_t>(arg++), BF16_TILE);
    const auto conv = TensorAccessor(a_conv, get_arg_val<uint32_t>(arg++), 4224 * 2);
    const auto state = TensorAccessor(a_state, get_arg_val<uint32_t>(arg++), FP32_TILE);
    const auto hcb = TensorAccessor(a_hcb, get_arg_val<uint32_t>(arg++), BF16_TILE);
    const auto hcf = TensorAccessor(a_hcf, get_arg_val<uint32_t>(arg++), FP32_TILE);
    const auto ccb = TensorAccessor(a_ccb, get_arg_val<uint32_t>(arg++), BF16_TILE);
    const auto ccf = TensorAccessor(a_ccf, get_arg_val<uint32_t>(arg++), FP32_TILE);
    const auto slots = TensorAccessor(a_slot, get_arg_val<uint32_t>(arg++), 128);
    const uint32_t items = get_arg_val<uint32_t>(arg++);

    // slot table (one 128 B page: uint32 slot per batch row) into the scratch's tail
    const uint32_t prj = get_write_ptr(cb_prj);
    const uint32_t slot_l1 = prj + PROJ_TILES * BF16_TILE;
    const uint32_t stage = slot_l1 + 256;  // 4 staging rows of 1408 B
    noc_async_read_page(0, slots, slot_l1);

    cb_reserve_back(cb_cb, n_const_bf16);
    for (uint32_t i = 0; i < n_const_bf16; ++i) {
        noc_async_read_page(i, ccb, get_write_ptr(cb_cb) + i * BF16_TILE);
    }
    cb_reserve_back(cb_cf, n_const_fp32);
    for (uint32_t i = 0; i < n_const_fp32; ++i) {
        noc_async_read_page(i, ccf, get_write_ptr(cb_cf) + i * FP32_TILE);
    }
    zero_item_buffers();
    noc_async_read_barrier();
    cb_push_back(cb_cb, n_const_bf16);
    cb_push_back(cb_cf, n_const_fp32);
    volatile tt_l1_ptr uint32_t* slot_tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);

    for (uint32_t it = 0; it < items; ++it) {
        const uint32_t u = get_arg_val<uint32_t>(arg++);
        const uint32_t h = get_arg_val<uint32_t>(arg++);
        const uint32_t slot = slot_tab[u];
        const uint32_t sh = slot * 6 + h;

        // activation-independent inputs first
        cb_reserve_back(cb_s, state_tiles);
        cb_reserve_back(cb_sc, state_tiles);
        const uint32_t s_l1 = get_write_ptr(cb_s);
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_read_page(sh * state_tiles + t, state, s_l1 + t * FP32_TILE);
        }
        cb_reserve_back(cb_h, 3);
        const uint32_t h_l1 = get_write_ptr(cb_h);
        read_conv_history(conv, slot, h, stage);
        cb_reserve_back(cb_hc, 6);
        for (uint32_t t = 0; t < 6; ++t) {
            noc_async_read_page(h * 6 + t, hcb, get_write_ptr(cb_hc) + t * BF16_TILE);
        }
        cb_reserve_back(cb_hf, 2);
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read_page(h * 2 + t, hcf, get_write_ptr(cb_hf) + t * FP32_TILE);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < 3; ++t) {
            stage_to_tile(h_l1 + t * BF16_TILE, stage + t * STAGE_ROW);
        }
        cb_push_back(cb_h, 3);
        cb_push_back(cb_hc, 6);
        cb_push_back(cb_hf, 2);
        cb_push_back(cb_s, state_tiles);
        cb_push_back(cb_sc, state_tiles);
        // the projection tiles of this head (stand-in for the streamers' writes)
        {
            DeviceZoneScopedN("gdp-rd-proj");
            for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
                noc_async_read_page(proj_tile_of_row(h, r), proj, prj + r * BF16_TILE);
            }
            noc_async_read_page(Z_TILE0 + 2 * h, proj, prj + 22 * BF16_TILE);
            noc_async_read_page(Z_TILE0 + 2 * h + 1, proj, prj + 23 * BF16_TILE);
            noc_async_read_page(GATE_TILE, proj, prj + HEAD_PROJ_TILES * BF16_TILE);
            noc_async_read_barrier();
        }
        cb_reserve_back(cb_x, 1);
        cb_reserve_back(cb_z, 2);
        cb_reserve_back(cb_gt, 3);
        const uint32_t x_l1 = get_write_ptr(cb_x);
        {
            DeviceZoneScopedN("gdp-rd-build");
            build_item_from_projection(prj, u, h);
            noc_async_read_barrier();
        }
        cb_push_back(cb_x, 1);
        cb_push_back(cb_z, 2);
        cb_push_back(cb_gt, 3);

        // conv history <- [x_{t-2}, x_{t-1}, x_t]
        tile_to_stage(stage + 3 * STAGE_ROW, x_l1);
        write_conv_history(conv, slot, h, stage);
        noc_async_write_barrier();
    }
}
