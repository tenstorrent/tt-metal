# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Test-only counterfactuals for the fixed two-wave direct lookup. Never consume synthetic outputs."""
from .probe import ed, patch_once

MODES = (
    "real",
    "waits",
    "stub",
    "sender_pack",
    "loop_pack",
    "both",
    "short",
    "reader",
    "narrow",
    "local",
    "loop_send",
    "empty",
    "sender",
    "tiny_sender",
    "cheap",
    "both",
    "real",
)
FOLLOW = ("sender", "tiny_sender", "merged", "redirect", "reader", "scalar", "bulk", "reader", "tiny_sender", "sender")
TICK = "auto ticks = []() -> uint32_t {return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);};"


def timed(s, line, dest):
    return patch_once(s, line, "{const auto before=ticks(); " + line + " " + dest + " += ticks()-before;}")


def measure_waits(r, s):
    # Readers and senders use the same order. The first destination uniquely
    # identifies each pair on its chip. Inbox page 1 is unused (requests fit page 0).
    r = patch_once(
        r,
        "const bool received = wait_min(ready, 1);",
        "const bool received = wait_min(ready, 1);"
        + TICK
        + """
        const auto origin=ticks();
        const auto rd0=NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_REQ_SENT);
        const auto words0=NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_DATA_WORD_RECEIVED);
        uint32_t reserve=0, issue=0, fence=0, rows=0;
    """,
    )
    r = timed(r, "cb_reserve_back(2, 2);", "reserve")
    r = patch_once(
        r, "for (uint32_t j = 0; j < count;", "rows+=count; const auto begin=ticks(); for (uint32_t j = 0; j < count;"
    )
    r = patch_once(r, "if (g & 1) {", "issue+=ticks()-begin; if (g & 1) {")
    r = patch_once(
        r,
        "noc_async_read_barrier();\n                    cb_push_back",
        "const auto t=ticks(); noc_async_read_barrier(); fence+=ticks()-t;\n                    cb_push_back",
    )
    r = (
        r.rstrip()[:-1]
        + """
        const uint32_t d=get_arg_val<uint32_t>(4);
        const uint32_t record[16]={ticks()-origin,reserve,issue,fence,rows,n,d,0x51aa,
            NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_REQ_SENT)-rd0,
            NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_DATA_WORD_RECEIVED)-words0};
        auto logp=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
        for(uint32_t j=0;j<16;++j) logp[j]=record[j];
        noc_async_write(meta, IB.get_noc_addr(1,d*64),64);
        noc_async_write_barrier();
    }
    """
    )
    s = patch_once(
        s,
        "for (uint32_t wave = 0;",
        TICK
        + """
        const auto origin=ticks();
        const auto wr0=NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT);
        const auto words0=NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_DATA_WORD_SENT);
        uint32_t wait=0,first=0,credit=0,submit=0,flushes=0,rows=0,packets=0;
        for (uint32_t wave = 0;""",
    )
    s = timed(s, "cb_wait_front(2, 1);", "wait")
    s = patch_once(
        s,
        "const uint32_t head = (get_read_ptr(2)",
        "if (!wave && !m && g==1) {first=wait;} const uint32_t head = (get_read_ptr(2)",
    )
    s = patch_once(s, "for (uint32_t j = 0; j < previous;", "rows+=previous; for (uint32_t j = 0; j < previous;")
    s = patch_once(
        s,
        "conn.wait_for_empty_write_slot();\n                        conn.send_current_slot_non_blocking(src, n",
        """++packets; const auto before=ticks(); conn.wait_for_empty_write_slot();
                   const auto t=ticks(); credit+=t-before;
                   conn.send_current_slot_non_blocking(src, n""",
    )
    s = patch_once(s, "reinterpret_cast<uint32_t>(packet));", "reinterpret_cast<uint32_t>(packet)); submit+=ticks()-t;")
    s = patch_once(
        s,
        "if constexpr (FABRIC) noc_async_writes_flushed();\n                else noc_async_write_barrier();",
        "if constexpr (FABRIC) {const auto t=ticks(); noc_async_writes_flushed(); flushes+=ticks()-t;}\n                else noc_async_write_barrier();",
    )
    s = patch_once(
        s,
        "    if constexpr (FABRIC) {\n        conn.close();",
        """
        const uint32_t d=get_arg_val<uint32_t>(mine)&63u;
        const uint32_t record[16]={ticks()-origin,wait,first,credit,submit,flushes,rows,packets,n_mine,d,me,my_q,FABRIC,0x51bb,
            NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT)-wr0,
            NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_DATA_WORD_SENT)-words0};
        auto logp=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win);
        for(uint32_t j=0;j<16;++j) logp[j]=record[j];
        noc_async_write(win,IB.get_noc_addr(1,(32+d)*64),64);
        noc_async_write_barrier();
    if constexpr (FABRIC) {
        conn.close();""",
    )
    return r, s


def configure(mode, patch):
    assert mode in MODES + FOLLOW + ("whole", "seven", "four")
    if mode == "real":
        return
    r, s = ed._READER, ed._SEND
    if mode in ("whole", "seven", "four"):
        # Preserve original addresses and contents. Split within each 13-row page.
        # Never reuse a header before the earlier payload has left local SRAM.
        cap = {"whole": 13, "seven": 7, "four": 4}[mode]
        s = patch_once(s, "for (uint32_t j = 0; j < previous;", "uint32_t serial=0; for (uint32_t j = 0; j < previous;")
        begin = s.index("const uint32_t index = (j / RPP) % NH;")
        end = s.index("} else {", begin)
        s = (
            s[:begin]
            + """
                        constexpr uint32_t cap=MAX_FRAGMENT;
                        for (uint32_t i=0; i<n; i+=cap) {
                            const uint32_t index=serial%NH;
                            if (serial && !index) {noc_async_writes_flushed();}
                            ++serial;
                            const uint32_t bytes=(n-i<cap?n-i:cap)*STAGE_BYTES;
                            auto packet=row_headers[index];
                            packet->to_noc_unicast_write(NocUnicastCommandHeader{IB.get_noc_addr(page,i*STAGE_BYTES)},bytes);
                            conn.wait_for_empty_write_slot();
                            conn.send_current_slot_non_blocking(src+i*STAGE_BYTES,bytes,reinterpret_cast<uint32_t>(packet));
                        }
                    """.replace(
                "MAX_FRAGMENT", str(cap)
            )
            + s[end:]
        )
        patch.setattr(ed, "_SEND", s)
        return
    if mode == "waits":
        r, s = measure_waits(r, s)
    else:
        if mode == "stub":
            # Keep NoC input reads and tile writes. Replace the rearrangement
            # with initialized tiles, prepared before either wave can arrive.
            c = ed._CONV
            key = "const uint32_t go = get_semaphore(go_sem + LANE);"
            c = patch_once(
                c,
                key,
                "for(uint32_t j=0;j<8*1088/4;++j) {reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles)[j]=0;} " + key,
            )
            start = c.index("// Read a row once")
            end = c.index("\n        for (uint32_t k = 0; k < 8; ++k)", start)
            patch.setattr(ed, "_CONV", c[:start] + c[end:])
            return
        if mode not in ("sender_pack", "loop_pack"):
            # Exchange-only legs consume both wakeups and signal the diagnostic hub.
            loop = "for (uint32_t u = u0; u < u1; ++u)"
            patch.setattr(
                ed,
                "_CONV",
                patch_once(
                    ed._CONV,
                    loop,
                    """
                if (!wait_min(go,2)) return;
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), 0);
                if constexpr (false) for (uint32_t u = u0; u < u1; ++u)""",
                ),
            )
        mode = {"sender_pack": "sender", "loop_pack": "loop_send"}.get(mode, mode)
        read = "noc_async_read<STAGE_BYTES>(src, head + 64 + j * STAGE_BYTES, STAGE_BYTES);"
        if mode in ("scalar", "bulk"):
            # Same contiguous byte ranges for each pair, using the page
            # of the first real row in each 13-row group. Never cross a page.
            start = r.index("for (uint32_t j = 0; j < count;")
            end = r.index("if (g & 1) {", start)
            copy = """for (uint32_t j=0; j<count; j+=13) {
                static_assert(13 * STAGE_BYTES <= ROW_PAGE);
                const uint32_t n=count-j<13?count-j:13;
                const uint32_t a=list[1+j+(wave?prefix:0)];
                const uint64_t src=bases[g/2][a&63u]+((a&~63u)/ROW_PAGE)*ROW_PAGE;
                const uint32_t dst=head+64+j*STAGE_BYTES;
            """
            if mode == "bulk":
                copy += "noc_async_read<13 * STAGE_BYTES>(src, dst, n*STAGE_BYTES);"
            else:
                copy += "for(uint32_t k=0;k<n;++k) {noc_async_read<STAGE_BYTES>(src+k*STAGE_BYTES,dst+k*STAGE_BYTES,STAGE_BYTES);}"
            r = r[:start] + copy + "}\n" + r[end:]
        if mode == "redirect":
            # Payloads stay on-chip, using disjoint per-peer inbox regions.
            # Requests (page zero) and completion packets (last page) remain remote.
            s = patch_once(
                s,
                "const uint32_t page = my_q * REGION + META_P + ((g - 1)",
                "const uint32_t page = cur * REGION + META_P + ((g - 1)",
            )
            s = patch_once(
                s,
                "if constexpr (FABRIC) {\n                        const uint32_t index",
                "if constexpr (false) {\n                        const uint32_t index",
            )
            s = patch_once(
                s,
                "    if constexpr (FABRIC) {\n        conn.close();",
                "    noc_async_write_barrier();\n    if constexpr (FABRIC) {\n        conn.close();",
            )
            mode = "sender"
        if mode == "merged":
            # Consolidate all the 64 B remote packets of one group and wave
            # into a single packet. Keep local copies identical.
            s = patch_once(s, "j < previous; j += RPP", "j < previous; j += (FABRIC ? previous : RPP)")
            mode = "tiny_sender"
            small = "(64 * ((previous+RPP-1)/RPP))"
        else:
            small = "64"
        if mode in ("empty", "sender", "tiny_sender", "cheap"):
            r = patch_once(r, read, "(void)src;")
            if mode in ("sender", "tiny_sender"):
                # Initialize one reusable packet in otherwise idle sender L1 while hashes run.
                key = "const uint32_t done = get_semaphore(done_sem);"
                s = patch_once(
                    s,
                    key,
                    "for(uint32_t j=0;j<PKT/4;++j) {reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf+PKT)[j]=0;} "
                    + key,
                )
                s = patch_once(
                    s, "const uint32_t src = head + 64 + j * STAGE_BYTES;", "const uint32_t src = buf + PKT;"
                )
        elif mode == "narrow":
            r = patch_once(r, read, "noc_async_read<64>(src, head + 64 + j * STAGE_BYTES, 64);")
        elif mode in ("local", "loop_send"):
            r = patch_once(
                r,
                read,
                """static_assert(MEM_ZEROS_SIZE>=STAGE_BYTES);
                noc_async_read<STAGE_BYTES>(get_noc_addr(MEM_ZEROS_BASE),head+64+j*STAGE_BYTES,STAGE_BYTES);""",
            )
        if mode in ("short", "tiny_sender"):
            # Keep local copies unchanged. Only remote data packets get shorter.
            for prefix in (
                "NocUnicastCommandHeader{IB.get_noc_addr(page)}, ",
                "conn.send_current_slot_non_blocking(src, ",
            ):
                s = patch_once(s, prefix + "n * STAGE_BYTES", prefix + small)
        elif mode not in ("both", "sender", "loop_send"):
            s = patch_once(
                s, "for (uint32_t j = 0; j < previous;", "if constexpr (false) for (uint32_t j = 0; j < previous;"
            )
        if mode == "cheap":
            # Only interpret the hash interval. Changing the hash changes owner assignment.
            h = ed._HASH
            start = h.index("const bool stop0 =")
            end = h.index("const uint32_t delta =", start)
            patch.setattr(
                ed, "_HASH", h[:start] + "uint32_t lr = offset + (c0 & 65535u);\n                    " + h[end:]
            )
    patch.setattr(ed, "_READER", r)
    patch.setattr(ed, "_SEND", s)


def diagnose(mesh, lookup, inputs, load, mode, collect, read_shards, emit):
    import ttnn

    def check():
        import torch

        assert not any(map(any, lookup.read_status()))
        if mode in ("real", "waits", "whole", "seven", "four"):
            for layer in (1, 14):
                assert torch.equal(collect(lookup.out[layer]), load("first" + str(layer))["rows"])

    # The inbox allocation can still hold valid signatures from a previous
    # layout. Only this run's first destination per worker owns a record.
    if mode == "waits":
        leaders = [[group[0] for group in lookup._sender_groups(divmod(q, lookup.C))[2]] for q in range(lookup.n)]
    lookup(*inputs)
    ttnn.synchronize_device(mesh)
    check()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        lookup(*inputs)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for i in range(-4, 12):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            if i < 0:
                continue
            clocks = [s.flatten().long().tolist() for s in read_shards(lookup.status)]
            assert len(clocks) == 32 and all(not any(x[:8]) for x in clocks)
            # Boundaries are local to each chip. Request completion separates the two phases.
            ticks = [[x[j] for j in (8, 9, 10, 14, 15, 11, 13)] for x in clocks]
            phases = [[(b - a) % 2**32 for a, b in zip(row, row[1:])] for row in ticks]
            assert max(map(sum, phases)) < 2**22
            emit("phases", mode=mode, iteration=i, cycles=phases)
            if mode == "waits" and i % 2 == 0:
                metrics = []
                offset = lookup.pkt // 4
                for q, tensor in enumerate(read_shards(lookup.inbox)):
                    page = tensor.flatten()[offset : offset + 1024].long().reshape(64, 16).tolist()
                    pairs = []
                    assert len(set(leaders[q])) == 8
                    for worker, d in enumerate(leaders[q]):
                        r, s = page[d], page[32 + d]
                        assert r[7] == 0x51AA and s[13] == 0x51BB
                        assert s[11] == q and s[10] == worker and s[9] == d
                        assert r[6] == d and r[4] == s[6] and r[5] == s[8]
                        pairs.append([r[:10], s])
                    assert sorted(s[10] for _, s in pairs) == list(range(8))
                    metrics.extend(pairs)
                assert sum(r[4] for r, _ in metrics) == 5120 * 48
                emit("waits", iteration=i, metrics=metrics)
        check()
        emit("checked", mode=mode, rows=mode in ("real", "waits", "whole", "seven", "four"))
    finally:
        ttnn.release_trace(mesh, trace)
