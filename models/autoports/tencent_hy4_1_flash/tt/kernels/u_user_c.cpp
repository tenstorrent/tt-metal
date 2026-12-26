// user core, compute: sums the owners' parts of one user's scalars, the mixing weights of a boundary, the routing weights
#include "u_math.hpp"
#include "att_sfpu.hpp"
#if HAS_DSA == 2
#include "u_att_c.hpp"
#endif
using namespace d16;
using bnd::C_O32; using bnd::H_K; using bnd::H_P; using bnd::H_STATS;
uint32_t B;
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void out(uint32_t t, uint32_t addr) {
    tile_regs_commit();
    tile_regs_wait();
    wr_at(C_O32, addr);
    pack_tile<true>(t, C_O32, 0);
    tile_regs_release();
    cb_reserve_back(H_STATS, 1);
    cb_push_back(H_STATS, 1);
}
inline void sum_owners() {
    next(H_P);
    tile_regs_acquire();
    BSFPU(u_face_zero);
    for (uint32_t t = 0; t < 7; ++t) load(B + GI + t * T32, t);
    BSFPU(u_face_acc<28>);
    load(B + GI + 7 * T32, 0);
    BSFPU(u_face_acc<4>);
}
void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_BASE);
    const uint32_t items = get_common_arg_val<uint32_t>(A_ITEMS), ntab = get_common_arg_val<uint32_t>(A_TABLE);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + STATE + 32 * TR);
    const uint32_t item0 = state[7];
#if HAS_DSA == 2
    uint32_t sparse = state[0];
    const uint32_t me = get_arg_val<uint32_t>(0);
#endif
    compute_kernel_hw_startup(bnd::C_DST, C_O32);
    begin_sfpu();
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* tab = reinterpret_cast<volatile uint32_t*>(B + TABLE + item % ntab * 32);
        const uint32_t kind = tab[T_KIND];
        if (kind == HEAD) continue;
        if (kind == MOE) {
            next(H_P);
            tile_regs_acquire();
            load(B + TB, 0);
            BSFPU(topk_weights);
            out(0, B + TO);
        } else if (kind == SWA) {
            constexpr uint32_t C_B32 = 6;  // bf16 32x32
            next(H_P);
            tile_regs_acquire();
            load(B + UROT, 0);
            load(B + LNW + tab[T_SUB] * 2048, 1);
            load(B + ULAT, 3);
            load(B + UQS, 4);
            BSFPU(lat_norm);
            BSFPU(rope_split_lat);
            BSFPU(u_qscale);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format<true>(C_B32);
            wr_at(C_B32, B + UTOK);
            pack_tile<true>(2, C_B32, 0);
            pack_reconfig_data_format<true>(C_O32);
            wr_at(C_O32, B + UQK);
            pack_tile<true>(5, C_O32, 0);
            tile_regs_release();
            cb_reserve_back(H_STATS, 1);
            cb_push_back(H_STATS, 1);
        } else if (kind == DSA) {
            next(H_P);
            tile_regs_acquire();
            load(B + UQS, 4);
            BSFPU(u_qscale);
            BSFPU(u_qrms);
            out(5, B + UQK);
#if HAS_DSA == 2
            ++sparse;
            invalidate_l1_cache();
            const uint32_t pos = reinterpret_cast<volatile uint32_t*>(B + HDR)[H_POS + me];
            if ((int32_t)pos >= 0) {
                const AttendC a{B, item, sparse};
                next(H_P);  // the token's row (as in a window layer) and its head weights
                tile_regs_acquire();
                load(B + UROT, 0);
                load(B + LNW + tab[T_SUB] * 2048, 1);
                load(B + ULAT, 3);
                BSFPU(lat_norm);
                BSFPU(rope_split_lat);
                BSFPU(a_weights);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format<true>(A_IN1);
                wr_at(A_IN1, B + UTOK);
                pack_tile<true>(2, A_IN1, 0);
                pack_reconfig_data_format<true>(C_O32);
                wr_at(C_O32, B + UHW);
                pack_tile<true>(4, C_O32, 0);
                tile_regs_release();
                PACK((ckernel::tensix_sync()));
                a.tell(H_STATS);
                next(H_P);
                a.index();
                PACK((ckernel::tensix_sync()));
                a.tell(H_STATS);
                if (vs::batches_of(pos, 0)) vs::sums(sparse);
                a.attend();
                a.divide();
            }
#endif
        } else if (kind == ENG) {
            sum_owners();
            BSFPU(u_eng_place);
            BSFPU(eng_root);
            out(3, B + UO);
        }
        sum_owners();
        out(7, B + GS);
        next(H_K);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) load(B + UT + t * T32, t);
        BSFPU(root_math);
        BSFPU(root_message);
        out(2, B + UO);
    }
#if HAS_DSA == 2
    PACK((state[0] = sparse));
#endif
    PACK((state[7] = item0 + items));
}
