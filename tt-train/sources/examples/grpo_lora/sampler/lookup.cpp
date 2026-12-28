#include "api/dataflow/dataflow_api.h"

uint16_t unpack_bfp(uint32_t b, uint32_t exp) {
    uint32_t v = b & 127;
    if (!v) return 0;
    while (v<64 && exp>0) { v<<=1; --exp; }
    return uint16_t(((b&128)<<8) | (exp<<7) | ((v&63)<<1));
}

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto tokens = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    const auto result = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096);
    const auto lane = get_arg_val<uint32_t>(2);
    auto scratch = get_write_ptr(0);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + 128);
    const auto base = get_read_ptr(1);
    noc_async_read(tokens.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
    for (uint32_t i=0; i<32; ++i) {
        uint32_t id=ids[i];
        if (id==0xffffffffu || id/544!=lane) continue;
        uint32_t col=id%544;
        for (uint32_t k=0; k<64; ++k) {
            auto tile=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base+(k*17+col/32)*1088);
            for (uint32_t row=0; row<32; ++row) {
                uint32_t line=(row/16)*32+((col/16)%2)*16+row%16;
                dst[k*32+row]=unpack_bfp(tile[64+line*16+col%16],tile[line]);
            }
        }
        noc_async_write(scratch+128,result.get_noc_addr(i),4096);
        noc_async_write_barrier();
    }
}
