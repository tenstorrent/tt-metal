// SPDX-License-Identifier: Apache-2.0
// Exact fp32 top-2048 threshold per query row (NEMOCHONK_MQA_SEL32, sel32.py), BRISC and NCRISC (alternate rows).
// In: sc [R, L] fp32 TILE (the fp32 indexer scores, -inf past the row's position; read as the row's 64 B face rows,
// no untilize); tau [R, 1] bf16 TILE: tau_b, the 2048th largest of bf16(sc) (topk_large_indices on its typecast).
// Any monotone rounding to bf16 with an error below one bf16 step maps the fp32 2048th largest t32 to tau_b, so in
// the 32-bit order key space (bf16 values = keys with the low 16 bits zero) key(t32) lies in (Kt - 2^16, Kt + 2^16):
//   above = #(key > Kt + 2^16); candidates = keys in (Kt - 2^16, Kt + 2^16]; need = 2048 - above;
//   tau32 = the need-th largest candidate, by a radix select on off = key - Kt + 2^16 - 1 (17 bits):
//   bits 16..9 (256 bins), then bits 8..0 (512 bins); over the candidates kept in L1 (<= CAP), or by two more scans
//   of the row when they overflow (counted, exact either way).
// Out: [R, 32] uint32 TILE (only cols 0..15 written; uint32, not fp32: small integers read back as fp32 are denormals,
// flushed on the host): col 0 tau32 (fp32 bits), cols 1..5: keep count #(sc >= tau32), candidates,
// flags (1: tau_b = -inf, the row keeps every causal key; 2: candidate overflow, rescanned; 4: need outside
// [1, candidates] (cannot happen for a rounding within one step): tau32 = tau_b), above, need; debug: col 6 the row's
// first value (bits), col 7 tau_b (bits), col 8 values scanned.
// -0 counts as +0 (fp32 compare equal). common RT args: ARG_*; per-core: r0, n (rows r0 .. r0+n-1).
// FAST (NEMOCHONK_SEL32_FAST, sel32.py): ARG_TAU is the uint32 [R, 1] TILE index of the 2048th largest bf16 score
// (topk_large_indices' last column, clipped to L - 1) and ARG_SCB the bf16 [R, L] TILE scores: tau_b is read here as
// sc_b[row, idx] (the element ttnn.gather returned: 5.5 ms per pass at R 256 x L 128K); and the scan reads the block
// through a plain pointer after a compiler barrier, unrolled (the volatile loop cost ~45 cycles per value). Same
// keys, same comparisons, same order of candidates: outputs bit-identical to FAST = 0.
#include "../../../fused/kernels/fused_common.hpp"

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t CAP = NAMED("CAP");
constexpr uint32_t cb_bs = NAMED("cb_bs");
constexpr uint32_t FAST = NAMED("FAST");
constexpr uint32_t TOPK = 2048;

enum { ARG_SC = 0, ARG_TAU, ARG_OUT, ARG_L, ARG_SCB };

// scratch per RISC (HALF bytes): [0, 8K) two read buffers; [8K, 10K) tau tile; [10K, 10K + 64) out face row;
// [11K, 13K) histogram (512 bins); [13K, 13K + 4 CAP) candidate keys
constexpr uint32_t HALF = 13312 + 4 * CAP;

// face-row offset (bytes) of row rr of a 32x32 tile, element size es: cols 0..15 (cols 16..31 one face later)
FORCE_INLINE uint32_t face_row(uint32_t rr, uint32_t es) { return ((rr >= 16 ? 512u : 0u) + (rr & 15) * 16) * es; }

FORCE_INLINE uint32_t okey(uint32_t u) {
    if (u == 0x80000000u) {
        u = 0;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
FORCE_INLINE uint32_t from_key(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k; }

// bin holding the need-th largest; need -> rank within it; *gt = elements in higher bins
FORCE_INLINE uint32_t pick(const uint32_t* h, uint32_t nb, uint32_t& need) {
    uint32_t cum = 0;
    for (int b = (int)nb - 1; b >= 0; --b) {
        if (cum + h[b] >= need) {
            need -= cum;
            return (uint32_t)b;
        }
        cum += h[b];
    }
    need -= cum;
    return 0;
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t me = 0;
#else
    constexpr uint32_t me = 1;
#endif
    const uint32_t r0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const uint32_t L = get_common_arg_val<uint32_t>(ARG_L), Lt = L / 32;
    const InterleavedAddrGen<true> scg{.bank_base_address = get_common_arg_val<uint32_t>(ARG_SC), .page_size = 4096};
    const InterleavedAddrGen<true> tg{.bank_base_address = get_common_arg_val<uint32_t>(ARG_TAU),
                                      .page_size = FAST ? 4096u : 2048u};
    const InterleavedAddrGen<true> sbg{.bank_base_address = get_common_arg_val<uint32_t>(ARG_SCB), .page_size = 2048};
    const InterleavedAddrGen<true> og{.bank_base_address = get_common_arg_val<uint32_t>(ARG_OUT), .page_size = 4096};
    const uint32_t bs = get_write_ptr(cb_bs) + me * HALF;
    const uint32_t buf[2] = {bs, bs + 4096};
    volatile tt_l1_ptr uint16_t* taut = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bs + 8192);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs + 10240);
    uint32_t* hist = reinterpret_cast<uint32_t*>(bs + 11264);
    uint32_t* cand = reinterpret_cast<uint32_t*>(bs + 13312);
    const uint32_t nblk = (Lt + 31) / 32;  // blocks of 32 tiles = 1024 values of the row
    uint32_t cur_tr = 0xFFFFFFFFu;
    if (r0 == 0) {  // probe (sel32_t2: no output word written): row me's face row, cols 16..31 (not written by the rows)
        volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs + 10240 + 64);
        pr[0] = 0xC0FFEE00u | me;
        pr[1] = r0;
        pr[2] = n;
        pr[3] = L;
        pr[4] = nblk;
        for (uint32_t k = 5; k < 16; ++k) {
            pr[k] = 0;
        }
        noc_async_write(bs + 10240 + 64, og.get_noc_addr(0, face_row(me, 4) + 1024), 64);
        noc_async_write_barrier();
    }

    for (uint32_t j = me; j < n; j += 2) {
        const uint32_t row = r0 + j, tr = row / 32, rr = row & 31;
        const uint32_t fr = face_row(rr, 4);
        // the row's values of tiles [32 b, 32 b + 32) -> buf (row order: per tile cols 0..15, then 16..31)
        auto issue = [&](uint32_t b, uint32_t dst) {
            const uint32_t t1 = (b + 1) * 32 < Lt ? (b + 1) * 32 : Lt;
            for (uint32_t t = b * 32; t < t1; ++t) {
                const uint32_t page = tr * Lt + t, d = dst + (t - b * 32) * 128;
                noc_async_read(scg.get_noc_addr(page, fr), d, 64);
                noc_async_read(scg.get_noc_addr(page, fr + 1024), d + 64, 64);
            }
        };
        auto bsize = [&](uint32_t b) { return ((b + 1) * 32 < Lt ? 32 : Lt - b * 32) * 32; };
        uint32_t ub;
        if constexpr (FAST) {
            // index tile row -> buf[1]; the bf16 score tile holding sc_b[row, idx] -> buf[0] (both free before the scan)
            noc_async_read(tg.get_noc_addr(tr), buf[1], 4096);
            noc_async_read_barrier();
            const uint32_t idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf[1])[face_row(rr, 4) / 4];
            const uint32_t c = idx & 31;
            noc_async_read(sbg.get_noc_addr(tr * Lt + idx / 32), buf[0], 2048);
            noc_async_read_barrier();
            const uint32_t eo = face_row(rr, 2) + (c >= 16 ? 512u : 0u) + (c & 15) * 2;
            ub = (uint32_t)reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf[0])[eo / 2] << 16;
        } else {
            if (tr != cur_tr) {
                noc_async_read(tg.get_noc_addr(tr), bs + 8192, 2048);
                noc_async_read_barrier();
                cur_tr = tr;
            }
            ub = (uint32_t)taut[face_row(rr, 2) / 2] << 16;
        }
        for (uint32_t k = 0; k < 16; ++k) {
            out[k] = 0;
        }
        const uint64_t oaddr = og.get_noc_addr(tr, fr);  // 64-bit: a uint32 dropped the NOC coordinates (sel32_t1..t3: no row written)
        if (ub == 0xFF800000u) {  // tau_b = -inf: fewer than 2048 causal keys, keep them all
            out[0] = ub;
            out[3] = 1;
            noc_async_write(bs + 10240, oaddr, 64);
            noc_async_write_barrier();
            continue;
        }
        const uint32_t Kt = okey(ub);
        const uint32_t Klo = Kt - 0x10000u, Khi = Kt + 0x10000u;  // candidates: Klo < key <= Khi
        uint32_t above = 0, nc = 0, scanned = 0, first = 0;
        // ---- scan: above, candidates (kept while nc <= CAP)
        issue(0, buf[0]);
        for (uint32_t b = 0; b < nblk; ++b) {
            noc_async_read_barrier();
            if (b + 1 < nblk) {
                issue(b + 1, buf[(b + 1) & 1]);
            }
            const uint32_t m = bsize(b);
            scanned += m;
            if constexpr (FAST) {
                asm volatile("" ::: "memory");  // the block landed (barrier above): plain loads from here
                const uint32_t* v = reinterpret_cast<const uint32_t*>(buf[b & 1]);
                if (b == 0) {
                    first = v[0];
                }
                uint32_t ab = 0;
#pragma GCC unroll 8
                for (uint32_t i = 0; i < m; ++i) {  // m is a multiple of 32
                    const uint32_t k = okey(v[i]);
                    ab += k > Khi;
                    if (k <= Khi && k > Klo) {
                        if (nc < CAP) {
                            cand[nc] = k;
                        }
                        ++nc;
                    }
                }
                above += ab;
                asm volatile("" ::: "memory");  // done with the block before the next read lands in it
            } else {
                volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf[b & 1]);
                if (b == 0) {
                    first = v[0];
                }
                for (uint32_t i = 0; i < m; ++i) {
                    const uint32_t k = okey(v[i]);
                    if (k > Khi) {
                        ++above;
                    } else if (k > Klo) {
                        if (nc < CAP) {
                            cand[nc] = k;
                        }
                        ++nc;
                    }
                }
            }
        }
        uint32_t flags = 0, tk = Kt, keepcnt = 0;
        const uint32_t need0 = above < TOPK ? TOPK - above : 0;
        if (need0 == 0 || need0 > nc) {
            flags |= 4;
            keepcnt = above + nc;
        } else {
            const bool ovf = nc > CAP;
            if (ovf) {
                flags |= 2;
            }
            uint32_t need = need0, hiA = 0;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const uint32_t nb = pass == 0 ? 256 : 512;
                for (uint32_t b = 0; b < nb; ++b) {
                    hist[b] = 0;
                }
                if (!ovf) {
                    for (uint32_t i = 0; i < nc; ++i) {
                        const uint32_t off = cand[i] - Klo - 1;
                        if (pass == 0) {
                            ++hist[off >> 9];
                        } else if ((off >> 9) == hiA) {
                            ++hist[off & 511];
                        }
                    }
                } else {  // rescan the row
                    issue(0, buf[0]);
                    for (uint32_t b = 0; b < nblk; ++b) {
                        noc_async_read_barrier();
                        if (b + 1 < nblk) {
                            issue(b + 1, buf[(b + 1) & 1]);
                        }
                        const uint32_t m = bsize(b);
                        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf[b & 1]);
                        for (uint32_t i = 0; i < m; ++i) {
                            const uint32_t k = okey(v[i]);
                            if (k > Klo && k <= Khi) {
                                const uint32_t off = k - Klo - 1;
                                if (pass == 0) {
                                    ++hist[off >> 9];
                                } else if ((off >> 9) == hiA) {
                                    ++hist[off & 511];
                                }
                            }
                        }
                    }
                }
                const uint32_t bin = pick(hist, nb, need);
                if (pass == 0) {
                    hiA = bin;
                } else {
                    tk = Klo + 1 + ((hiA << 9) | bin);
                    keepcnt = TOPK - need + hist[bin];  // above + higher candidates + the ties at tau32
                }
            }
        }
        out[0] = from_key(tk);
        out[1] = keepcnt;
        out[2] = nc;
        out[3] = flags;
        out[4] = above;
        out[5] = need0;
        out[6] = first;
        out[7] = ub;
        out[8] = scanned;
        noc_async_write(bs + 10240, oaddr, 64);
        noc_async_write_barrier();
    }
#endif
}
