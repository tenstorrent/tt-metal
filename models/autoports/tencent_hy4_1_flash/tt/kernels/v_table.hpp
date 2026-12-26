// the test's items: common args behind those of v_map.h: table (128 B an item: 16 positions, 16 slots), number, layer
#pragma once
template <class F>
inline void v_items(F f) {
    const uint32_t t = get_common_arg_val<uint32_t>(vs::A_END), n = get_common_arg_val<uint32_t>(vs::A_END + 1);
    for (uint32_t i = 0; i < n; ++i) {
        const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(t + i * 128);
        f(vs::Job{i + 1, get_common_arg_val<uint32_t>(vs::A_END + 2), p, p + 16});
    }
}
