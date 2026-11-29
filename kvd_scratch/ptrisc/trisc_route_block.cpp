#ifdef KVD3_PTRISC
// ---- origin routing (KVD3=PTRISC=1, kvd3_origin.hpp): walker 3 pi + t's units, a row at a time between decodes
constexpr uint32_t P3 = 3 * KVD3_PT_P;
constexpr uint32_t L = KVD3_PT_L;
constexpr uint32_t kGW = 2;
constexpr uint32_t wpb = stripe / 32;
const uint32_t pi = get_arg_val<uint32_t>(25);
const uint32_t walker = 3 * pi + t;
const uint32_t lane = (walker / KVD3_PT_LANES3) % L;
const uint32_t or_base = plan_base + KVD3_ORIGIN_OFF;
auto* op = reinterpret_cast<volatile uint32_t*>(or_base);
volatile uint32_t* rh[2] = {
    reinterpret_cast<volatile uint32_t*>(or_base + or_ring_off(t, 0)),
    reinterpret_cast<volatile uint32_t*>(or_base + or_ring_off(t, 1))};
uint32_t prod[2] = {0, 0};
bool r_ready = false, r_done = false, in_unit = false, in_word = false;
Deal deal{};
uint32_t r_j = 0, r_cnt = 0, r_jj0 = 0, r_v = 0, r_aw = 0, r_aw0 = 0, r_aw1 = 0, r_pm = 0, r_any = 0, r_nz = 0;
uint32_t r_lb = 0, r_w = 0, n_units = 0, a_lo = 0, a_hi = 0, use_sum = 0, mo = 0, pports = 0, lines = 0, wm = 0;
uint32_t has_split = 0, split_block = 0;
uint32_t words[32], nz_of[32];
auto room = [&](uint32_t r) { return kOrRingN - (prod[r] - rh[r][kOrConsumed]); };
auto put = [&](uint32_t r, uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    auto* e = rh[r] + kOrRingHdr / 4 + (prod[r] % kOrRingN) * 4;
    e[0] = e0;
    e[1] = e1;
    e[2] = e2;
    e[3] = e3;
    ++prod[r];
};
auto block_in_part = [&](uint32_t gblock) {
    if constexpr (KVD_PART == 0) {
        return true;
    }
    const bool in_prefix = has_split == 0 || gblock < split_block;
    return in_prefix == (KVD_PART == 1);
};
// up to `budget` rows; true if anything happened
auto route_step = [&](uint32_t budget) -> bool {
    if (r_done) {
        return false;
    }
    if (!r_ready) {
        if (op[kOpReady] == 0) {
            return false;
        }
        fence_rw();
        deal = Deal{op[kOpVFirst], op[kOpNCold], op[kOpColdSplit], op[kOpHotSplit], op[kOpGLo], op[kOpGHot]};
        n_units = op[kOpNUnits];
        a_lo = op[kOpALo];
        a_hi = op[kOpAHi];
        use_sum = op[kOpUseSum];
        mo = op[kOpMeO];
        pports = op[kOpPortsPresent];
        lines = op[kOpLines];
        wm = op[kOpWm];
        has_split = op[kOpHasSplit];
        split_block = op[kOpSplitBlock];
        r_jj0 = op[kOpJjBase + t];
        r_cnt = op[kOpJjCount + t];
        r_ready = true;
    }
    const uint32_t p0 = prod[0], p1 = prod[1];
    bool moved = false;
    while (budget != 0) {
        if (!in_word) {
            if (!in_unit) {
                if (r_j == r_cnt) {
                    fence_rw();
                    rh[0][kOrProduced] = prod[0];
                    rh[1][kOrProduced] = prod[1];
                    fence_rw();
                    rh[0][kOrFin] = 1;
                    rh[1][kOrFin] = 1;
                    r_done = true;
                    return true;
                }
                r_v = walker + r_j * P3;
                const uint32_t g = deal.group(r_v);
                r_pm = deal.rows(r_v);
                r_aw0 = g * kGW > a_lo ? g * kGW : a_lo;
                r_aw1 = g * kGW + kGW < a_hi ? g * kGW + kGW : a_hi;
                r_aw = r_aw0;
                in_unit = true;
            }
            if (r_aw == r_aw1) {
                in_unit = false;
                ++r_j;
                continue;
            }
            const uint32_t u = r_aw - a_lo;
            r_lb = u / wpb;
            r_w = u % wpb;
            r_any = 0;
            r_nz = 0;
            if (block_in_part(mo + r_lb * N)) {
                const uint32_t jj = r_jj0 + r_j;
                const volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(lines + jj * N * 64) + (r_aw % 16);
                const uint32_t smask =
                    use_sum ? reinterpret_cast<volatile uint32_t*>(wm)[jj * kGW + (r_aw - r_aw0)] : ~0u;
                if (smask != ~0u) {
                    for (uint32_t m = smask; m != 0; m &= m - 1) {
                        const uint32_t i = __builtin_ctz(m);
                        const uint32_t v = p[i * 16];
                        words[r_nz] = v;
                        nz_of[r_nz++] = i;
                        r_any |= v;
                    }
                } else {
                    for (uint32_t i = 0; i < N; ++i) {
                        const uint32_t v = op[kOpOwnedWords + i] > u ? p[i * 16] : 0;
                        if (v != 0) {
                            words[r_nz] = v;
                            nz_of[r_nz++] = i;
                            r_any |= v;
                        }
                    }
                }
                r_any &= r_pm;
            }
            in_word = true;
        }
        if (r_any == 0) {
            in_word = false;
            ++r_aw;
            continue;
        }
        if (room(0) < 5 || room(1) < 5) {
            break;  // (the DM RISCs are behind: decode meanwhile)
        }
        const uint32_t k = __builtin_ctz(r_any);
        r_any &= r_any - 1;
        --budget;
        moved = true;
        uint32_t mask = 0;
        for (uint32_t z = 0; z < r_nz; ++z) {
            mask |= ((words[z] >> k) & 1) << nz_of[z];
        }
        const uint32_t in_block = r_w * 32 + k;
        const uint32_t row = (mo + r_lb * N) * stripe + in_block;
        const uint32_t local = r_lb * stripe + in_block;
        if (mask & me_bit) {
            put(0, kOrKindCopy, 0, 0, local);
        }
        const uint32_t m = mask & ~me_bit;
        if (m == 0) {
            continue;
        }
        const RowTree<R, C, WX, WY> tree(m);
        const uint32_t order = tree.order(rt, my_r, my_c, row);
        const uint32_t tie = hbit(row, kTieBit);
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t q = d * L + lane;
            if (!(pports >> q & 1)) {
                continue;
            }
            const uint32_t hops = tree.own_hops(rt, my_r, my_c, order, d, tie);
            if (hops != 0) {
                put(q % 2, q, entry_word0(row, hops, 0, order), m, local);
            }
        }
    }
    if (prod[0] != p0 || prod[1] != p1) {
        fence_rw();
        rh[0][kOrProduced] = prod[0];
        rh[1][kOrProduced] = prod[1];
    }
    return moved;
};
#endif
