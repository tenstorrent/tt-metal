// the items of the test's table, one after the other
void kernel_main() {
    using namespace dsa;
#ifdef D_STARTUP
    D_STARTUP;
#endif
    dsa::start();
    const uint32_t base = dsa::arg(A_B), n = dsa::arg(A_N);
    for (uint32_t i = 0; i < n; ++i) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(base + TABLE + i * 32);
        dsa::item(Job{i + 1, t[T_POS], t[T_SLOT], 0, base + ITD + i * 1024});
    }
    dsa::finish();
#ifndef D_STARTUP
    noc_async_full_barrier();
#endif
}
