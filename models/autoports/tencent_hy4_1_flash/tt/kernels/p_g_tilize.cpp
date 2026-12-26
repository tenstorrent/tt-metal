// Prefill, glue, compute: G_TILIZE: 32 rows of 1536 values into 48 tiles; else 48 tiles into rows. bf16.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
constexpr uint32_t IN = 0, OUT = 1;
void kernel_main() {
    compute_kernel_hw_startup(IN, OUT);
    cb_reserve_back(OUT, 48);
#ifdef G_TILIZE
    fast_tilize_init(IN, 48, OUT);
    cb_wait_front(IN, 48);
    fast_tilize_block(IN, 48, OUT, 0, 0);
#else
    pack_untilize_init<4, 48>(IN, OUT);
    cb_wait_front(IN, 48);
    for (uint32_t c = 0; c < 12; ++c) {
        pack_untilize_block<4, 48>(IN, 1, OUT, c);
        UNPACK((get_local_cb_interface(IN).fifo_rd_ptr += 4 * 2048 >> 4));
    }
#endif
    cb_push_back(OUT, 48);
}
