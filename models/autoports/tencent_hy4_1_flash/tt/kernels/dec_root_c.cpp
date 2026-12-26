// root, compute: norm of the attention query, and the scalars of every layer boundary (bnd.hpp)
#include "bnd_compute.hpp"
#include "dec.hpp"
using namespace bnd;
constexpr uint32_t C_F16 = 12, C_B32 = 13;  // bf16 32x32
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void readback() {
    PACK((ckernel::tensix_sync()));
    cb_reserve_back(H_X, 1);
    cb_push_back(H_X, 1);
    next(H_X);
}
inline void done() { cb_reserve_back(H_STATS, 1); cb_push_back(H_STATS, 1); }
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), items = get_common_arg_val<uint32_t>(dec::A_ITEMS),
                   ntab = get_common_arg_val<uint32_t>(dec::A_TABLE);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + dec::STATE + 32 * dec::TR);
    const uint32_t item0 = state[7];
    compute_kernel_hw_startup(C_DST, C_O32);
    begin_sfpu();
    auto out = [&](uint32_t t, uint32_t cb, uint32_t addr) {
        tile_regs_commit();
        tile_regs_wait();
        wr_at(cb, addr);
        pack_tile<true>(t, cb, 0);
        tile_regs_release();
    };
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + dec::TABLE + item % ntab * 32);
        const uint32_t kind = t[dec::T_KIND];
        if (kind == dec::HEAD) continue;
        if (kind == dec::START) {  // rotary values of this position
            next(H_P);
            begin_sfpu(C_F16);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; ++j) {
                rd_at(C_F16, B + dec::RT + j * 1024);
                copy_tile(C_F16, 0, j);
            }
            BSFPU(rope_step);
            pack_reconfig_data_format<true>(C_F16);
            out(0, C_F16, B + dec::ROPE);
            pack_reconfig_data_format<true>(C_O32);
            begin_sfpu();
            done();
        }
        if (kind == dec::ENG) {  // the engram layer's gates
            next(H_P);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 3; ++t) load(B + dec::GI + t * T32, t);
            BSFPU(root_sum_g);
            out(3, C_O32, B + dec::GS);
            readback();
            tile_regs_acquire();
            for (uint32_t t = 0; t < 3; ++t) load(B + dec::FI + t * T32, t);
            BSFPU(root_sum_g);
            load(B + dec::GS, 0);
            BSFPU(eng_root);
            out(3, C_O32, B + dec::O);
            done();
        }
        if (kind == dec::SWA || kind == dec::DSA) {
            next(H_P);
            tile_regs_acquire();
            load(B + dec::QIN, 0);
            load(B + dec::QWS + t[dec::T_SUB] * T32, 1);
            BSFPU(rms_norm<1024>);
            pack_reconfig_data_format<true>(C_B32);
            out(0, C_B32, B + dec::Q);
            done();
            pack_reconfig_data_format<true>(C_O32);
        }
        next(H_P);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 3; ++t) load(B + dec::GI + t * T32, t);
        BSFPU(root_sum_g);
        out(3, C_O32, B + dec::GS);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 3; ++t) load(B + dec::FI + t * T32, t);
        BSFPU(root_sum_f<true>);
        out(3, C_O32, B + dec::FS);
        readback();
        tile_regs_acquire();
        for (uint32_t t = 0; t < 3; ++t) load(B + dec::FI + (3 + t) * T32, t);
        load(B + dec::FS, 3);
        BSFPU(root_sum_f<false>);
        out(3, C_O32, B + dec::FS);
        done();
        next(H_K);  // the RISC has laid the sums out by planes
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) load(B + dec::T + t * T32, t);
        BSFPU(root_math);
        out(3, C_O32, B + dec::O);
        done();
    }
    PACK((state[7] = item0 + items));
}
