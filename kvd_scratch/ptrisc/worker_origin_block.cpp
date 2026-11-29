#ifdef KVD3_PTRISC
// ---- origin (KVD3=PTRISC=1, kvd3_origin.hpp): this core is planner pi; its TRISCs route, BRISC and NCRISC place
constexpr uint32_t kQ = 4 * kMaxLinks;
constexpr uint32_t pstage = KVD3_PT_PSTAGE;
const uint32_t pi = get_arg_val<uint32_t>(25);
const uint32_t pports = get_arg_val<uint32_t>(26);  // bit q = d * L + l: TX(d, l) exists
uint32_t prd_x[kQ], prd_y[kQ];                      // this planner's lane reader of each port
for (uint32_t q = 0; q < kQ; ++q) {
    prd_x[q] = get_arg_val<uint32_t>(27 + 2 * q);
    prd_y[q] = get_arg_val<uint32_t>(28 + 2 * q);
}
const uint32_t plane3 = lanes3 == 2 ? (pi & 1) : 0;
const uint32_t or_base = plan_base + KVD3_ORIGIN_OFF;
auto* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base);
const auto input = TensorAccessor(pt_input_args, get_common_arg_val<uint32_t>(0), row_bytes);
uint32_t pubq[kQ], openq[kQ];
for (uint32_t q = 0; q < kQ; ++q) {
    pubq[q] = openq[q] = 0;
}
auto qslot = [&](uint32_t q) { return stage_base + planner_slot_off(pi, q, pubq[q] % pstage, pstage, sbytes); };
auto opublish = [&](uint32_t q) {  // close q's open slot and publish it (its reads must have landed)
    auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qslot(q));
    h[kHdrEntries] = openq[q];
    h[kHdrClass] = 0;
    h[kHdrEnd] = 0;
    openq[q] = 0;
    ++pubq[q];
    noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub(pi, 0) * 4), 1);
    noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_cls_pub(plane3, 0) * 4), 1);
    noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub_total(plane3) * 4), 1);
};
// local copies (BRISC): kCopyBatch rows through the row CB, DRAM -> L1 -> DRAM over the NoC
constexpr uint32_t kCopyBatch = 8;
const uint32_t prow_l1 = align64(get_write_ptr(KVD3_PT_CB_ROW));
uint32_t copy_rows[kCopyBatch];
uint32_t copies = 0;
uint32_t slot_base = 0, me_o = 0;
auto flush_copies = [&]() {
    for (uint32_t i = 0; i < copies; ++i) {
        noc_async_read(input.get_noc_addr(slot_base + copy_rows[i]), prow_l1 + i * row_bytes, row_bytes);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < copies; ++i) {
        noc_async_write(prow_l1 + i * row_bytes, output.get_noc_addr(me_o * owner_slot_rows + copy_rows[i]), row_bytes);
    }
    noc_async_writes_flushed();  // (the buffers are reused next)
    copies = 0;
};
bool or_ready = false, or_done = false;
uint32_t cons[3] = {0, 0, 0};
// one round of this RISC's rings: rows while their ports have a free class-0 slot (a full port stops its ring
// until TX frees one: never wait here, forwarding comes first); true if anything moved
auto origin_step = [&](uint32_t budget) {
    if (or_done) {
        return false;
    }
    if (!or_ready) {
        if (op[kOpReady] == 0) {
            return false;
        }
        asm volatile("fence" ::: "memory");
        slot_base = op[kOpSlotBase];
        me_o = op[kOpMeO];
        or_ready = true;
    }
    bool moved = false, all_fin = true;
    for (uint32_t t = 0; t < 3; ++t) {
        auto* rh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base + or_ring_off(t, wpar));
        const bool fin = rh[kOrFin] != 0;
        asm volatile("fence" ::: "memory");
        const uint32_t prod = rh[kOrProduced];
        asm volatile("fence" ::: "memory");
        while (cons[t] != prod && budget != 0) {
            const auto* e = rh + kOrRingHdr / 4 + (cons[t] % kOrRingN) * 4;
            const uint32_t e0 = e[0];
            if (e0 & kOrKindCopy) {
                copy_rows[copies++] = e[3];
                if (copies == kCopyBatch) {
                    flush_copies();
                }
            } else {
                const uint32_t q = e0 & 0xFF;
                if (openq[q] == 0 && pubq[q] - cw[p_freed_of(pi, q)] >= pstage) {
                    break;  // (head of line: this port's slots wait for TX)
                }
                const uint32_t dst = qslot(q);
                auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                de[2 * openq[q]] = e[1];
                de[2 * openq[q] + 1] = e[2];
                noc_async_read(input.get_noc_addr(slot_base + e[3]), dst + rows_off + openq[q] * row_bytes, row_bytes);
                if (++openq[q] == B) {
                    noc_async_read_barrier();
                    opublish(q);
                }
            }
            ++cons[t];
            --budget;
            moved = true;
        }
        rh[kOrConsumed] = cons[t];
        all_fin = all_fin && fin && cons[t] == prod;
    }
    if (all_fin) {  // every row of this RISC's ports placed: the partial slots, then done(0) to those ports
        flush_copies();
        noc_async_read_barrier();
        for (uint32_t q = 0; q < kQ; ++q) {
            if ((pports >> q & 1) && q % 2 == wpar && openq[q] != 0) {
                opublish(q);
            }
        }
        noc_async_atomic_barrier();  // every publish is in before done(0)
        for (uint32_t q = 0; q < kQ; ++q) {
            if ((pports >> q & 1) && q % 2 == wpar) {
                noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_done(plane3, 0) * 4), 1);
            }
        }
        noc_async_atomic_barrier();
        or_done = true;
        moved = true;
    }
    return moved;
};
auto origin_pulled = [&]() {  // every published class-0 slot of this RISC's ports pulled by TX
    for (uint32_t q = 0; q < kQ; ++q) {
        if ((pports >> q & 1) && q % 2 == wpar && cw[p_freed_of(pi, q)] != pubq[q]) {
            return false;
        }
    }
    return true;
};
if (wpar == 0) {
    origin_prologue();  // the slices' headers, summaries and lines, then the params for the TRISCs
}
#endif
