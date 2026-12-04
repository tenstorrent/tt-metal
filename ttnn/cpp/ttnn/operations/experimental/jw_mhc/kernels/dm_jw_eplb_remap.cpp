// jw: EPLB expert-id remap (static replicas). Gate top-k ids (uint16, row major, one page per token row) -> the replica-aware
// id space: tbl[parity][e] (row parity of the token; even rows -> the expert's home slot, odd rows -> its replica slot when it
// has one). Ids > E0 (the gate's sentinel E0 maps through the table too) are left as written in the table.
// rt: in_addr, out_addr, tbl_addr, row0, nrows
// ct: CB_ROWS, CB_TBL, K, ROW_BYTES, TBLW, E0, ROWS_PER_BATCH, TILE, then TensorAccessorArgs in, out, tbl
// TILE=1: pages are 32x32 uint16 tiles of a [rows, <=32] tensor (one tile = 32 token rows; k < 16 lives in faces 0 / 2)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_in = get_arg_val<uint32_t>(0);
    const uint32_t a_out = get_arg_val<uint32_t>(1);
    const uint32_t a_tbl = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    constexpr uint32_t CB_ROWS = get_compile_time_arg_val(0);
    constexpr uint32_t CB_TBL = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t TBLW = get_compile_time_arg_val(4);
    constexpr uint32_t E0 = get_compile_time_arg_val(5);
    constexpr uint32_t RB = get_compile_time_arg_val(6);
    constexpr uint32_t TILE = get_compile_time_arg_val(7);
    constexpr auto in_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto tbl_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    if (nrows == 0) {
        return;
    }
    const auto ain = TensorAccessor(in_args, a_in, ROW_BYTES);
    const auto aout = TensorAccessor(out_args, a_out, ROW_BYTES);
    const auto atbl = TensorAccessor(tbl_args, a_tbl, 2 * TBLW * 2);
    const uint32_t tbl_l1 = get_write_ptr(CB_TBL);
    const uint32_t rows_l1 = get_write_ptr(CB_ROWS);
    noc_async_read_page(0, atbl, tbl_l1);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint16_t* tbl = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tbl_l1);
    for (uint32_t b = 0; b < nrows; b += RB) {
        const uint32_t n = (nrows - b) < RB ? (nrows - b) : RB;
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_page(row0 + b + i, ain, rows_l1 + i * ROW_BYTES);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            volatile tt_l1_ptr uint16_t* pg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rows_l1 + i * ROW_BYTES);
            if constexpr (TILE) {
                // page = one tile of 32 token rows (row parity = local row parity: tiles start at even rows)
                for (uint32_t rr = 0; rr < 32; ++rr) {
                    const uint32_t base = (rr >= 16 ? 512u : 0u) + (rr & 15u) * 16u;
                    const uint32_t par = (rr & 1u) * TBLW;
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t e = pg[base + k];
                        if (e <= E0) {
                            pg[base + k] = tbl[par + e];
                        }
                    }
                }
            } else {
                const uint32_t par = ((row0 + b + i) & 1u) * TBLW;
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t e = pg[k];
                    if (e <= E0) {
                        pg[k] = tbl[par + e];
                    }
                }
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(row0 + b + i, aout, rows_l1 + i * ROW_BYTES);
        }
        noc_async_write_barrier();
    }
}
