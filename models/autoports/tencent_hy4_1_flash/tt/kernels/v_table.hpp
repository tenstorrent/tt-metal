// the test's items: common args behind those of v_map.h: table (128 B an item: 16 positions, 16 slots), number, layer,
// number of the item before the first one, and a delay: 1 + K core, 1 data movement B or 2 compute, item
#pragma once
// 100 us of nothing on this K core's RISC before that item: orders of arrival that are rare otherwise. A K core is at an item up to 70 us before
// its query is here (v_standin.cpp leaves room between items), so 30 us did not make a histogram late
template <class Now>
inline void v_slow(uint32_t kind, uint32_t seq, Now now) {
    const uint32_t a = vs::A_END + 4;
    if (get_common_arg_val<uint32_t>(a) != get_arg_val<uint32_t>(0) + 1 || get_common_arg_val<uint32_t>(a + 1) != kind || get_common_arg_val<uint32_t>(a + 2) != seq) return;
    for (const uint32_t t0 = now(); now() - t0 < 135000;) {}
}
template <class F>
inline void v_items(F f) {
    const uint32_t t = get_common_arg_val<uint32_t>(vs::A_END), n = get_common_arg_val<uint32_t>(vs::A_END + 1);
    for (uint32_t i = 0; i < n; ++i) {
        const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(t + i * 128);
        f(vs::Job{get_common_arg_val<uint32_t>(vs::A_END + 3) + i + 1, get_common_arg_val<uint32_t>(vs::A_END + 2), p, p + 16});
    }
}
