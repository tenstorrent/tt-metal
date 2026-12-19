# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Transient paired experiments on direct_flow. Each variant must return exact rows."""
from .probe import ed, patch_once


def network(s, flags):
    key = "const uint32_t done = get_semaphore(done_sem);"
    if "state" in flags:
        # Initialize after the ID broadcast. All subsequent writes through the last
        # completion use the same connection. Request list reads use a different command buffer.
        s = patch_once(s, key, "if constexpr (FABRIC) {conn.setup_stateful_send_cmd_bufs();}\n    " + key)
        assert s.count("conn.send_current_slot_non_blocking(src,") == 2
        s = s.replace("conn.send_current_slot_non_blocking(src,", "conn.send_current_slot_stateful_non_blocking(src,")
    if "credit" in flags:
        s = patch_once(s, key, "uint32_t free_slots=0;\n    " + key)
        i = s.index(key)
        assert s[i:].count("conn.wait_for_empty_write_slot();") == 2
        s = s[:i] + s[i:].replace(
            "conn.wait_for_empty_write_slot();",
            "while (!free_slots) {free_slots=conn.get_num_free_write_slots();} --free_slots;",
        )
    if {"address", "ready"} & flags:
        s = patch_once(
            s,
            key,
            """const auto replies=TensorAccessor(ib_args, inbox, PKT);
    constexpr uint32_t pages=4*RESPONSE_ROWS/RPP;
    static_assert(pages*8<=ITEM_WIN*8);
    auto targets=reinterpret_cast<volatile tt_l1_ptr uint64_t*>(win);
    if constexpr (FABRIC) {
        for(uint32_t i=0;i<pages;++i) targets[i]=replies.get_noc_addr(my_q*REGION+META_P+i);
    }
    """
            + key,
        )
        s = patch_once(
            s,
            "NocUnicastCommandHeader{IB.get_noc_addr(page)}, n * STAGE_BYTES",
            "NocUnicastCommandHeader{targets[page-my_q*REGION-META_P]}, n * STAGE_BYTES",
        )
    if "ready" in flags:
        s = patch_once(
            s,
            "targets[i]=replies.get_noc_addr(my_q*REGION+META_P+i);",
            """{
            hdr->to_noc_unicast_write(NocUnicastCommandHeader{replies.get_noc_addr(my_q*REGION+META_P+i)},PKT);
            targets[i]=hdr->command_fields.unicast_write.noc_address;
        }""",
        )
        s = patch_once(
            s,
            "packet->to_noc_unicast_write(NocUnicastCommandHeader{targets[page-my_q*REGION-META_P]}, n * STAGE_BYTES);",
            """packet->noc_send_type=NOC_UNICAST_WRITE;
                        packet->command_fields.unicast_write.noc_address=targets[page-my_q*REGION-META_P];
                        packet->payload_size_bytes=n*STAGE_BYTES;""",
        )
    return s


def plan(h, flags):
    if "linear" in flags:
        i = h.index("            for (uint32_t d = lo; d < end; ++d)")
        j = h.index("            // ids -> compressed", i)
        h = (
            h[:i]
            + """            if (start % W == 0) {
                const uint32_t base=server_index(lo,start);
                for(uint32_t d=0;d<end-lo;++d) comp[3+d]=ids[base+d];
            } else {
                for(uint32_t d=lo;d<end;++d) comp[3+d-lo]=ids[server_index(d,start)];
            }
"""
            + h[j:]
        )
        i = h.index("            for (uint32_t t = history_lo;")
        j = h.index("            noc_async_write_barrier();", i)
        old = h[i:j]
        old = (
            old.replace(
                "            for (uint32_t t = history_lo;",
                """            uint32_t src=nat_l1;
            if(start%W==0) {
                src=ids_l1+server_index(history_lo,start)*4;
            } else for (uint32_t t = history_lo;""",
            )
            .replace("nat_l1 + k * HIST_PAGE_BYTES", "src + k * HIST_PAGE_BYTES")
            .replace(
                "nat[full * HIST_PAGE + i]", "reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[full * HIST_PAGE + i]"
            )
        )
        h = h[:i] + old + h[j:]
    if "clean" in flags:
        i = h.index("            // ids -> compressed")
        h = h[:i] + "            bool clean=true;\n" + h[i:]
        key = "comp[b0 + i] = id < VOCAB ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1 + i * 64)[id % TMAP_PAGE]\n                                              : DEADC;"
        h = patch_once(
            h,
            key,
            """const uint32_t mapped=id < VOCAB ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1 + i * 64)[id % TMAP_PAGE] : DEADC;
                    clean &= mapped!=DEADC;
                    comp[b0+i]=mapped;""",
        )
        # Preserve boundary handling for the first three positions and explicit tails.
        i = h.index("                for (uint32_t t = lo; t < end; ++t)")
        j = h.index("                    const bool stop0", i)
        k = h.index("                    uint32_t lr = offset", j)
        m = h.index("                }\n            }\n#else", k)
        h = (
            h[:i]
            + """                if (clean && !premapped) {
"""
            + h[i:j]
            + """                    uint64_t hash=mul64(c0,m0)^mul64(c1,m1);
                    if(slot>=HEADS) hash^=mul64(c2,m2);
                    if(slot>=2*HEADS) hash^=mul64(c3,m3);
"""
            + h[k:m]
            + """                }
                } else
"""
            + h[i:]
        )
    return h


def pack(c, flags):
    # Issue all eight loads before touching the output. Delay consuming the
    # scale word to cover the latency of the last data loads.
    if "delay" in flags:
        i = c.index("                    ex[0] = scales")
        j = c.index("                    const uint32_t v0", i)
        k = c.index("                    dst[0] = v0;", j)
        c = c[:i] + c[j:k] + c[i:j] + c[k:]
    if "tile" in flags:
        i = c.index("        // Read a row once")
        j = c.index("            const uint32_t er =", i)
        k = c.index("                for (uint32_t k = 0; k < 8;", j)
        v = c.index("                    auto dst =", k)
        w = c.index("                }\n            } else {", v)
        a = c.index("                    auto dst =", w)
        b = c.index("                }\n            }\n        }", a)
        z = c.index("#else", b)
        c = (
            c[:i]
            + """        for (uint32_t k=0;k<8;++k) {
            const uint32_t tb=tiles+k*1088;
            for (uint32_t i=0;i<32;++i) {
                const uint32_t rb=rows+i*STAGE_BYTES+(i<live?delta[i]:0);
"""
            + c[j:k]
            + c[v:w]
            + """            } else {
"""
            + c[a:b]
            + """            }
            }
"""
            + c[z:]
        )
    if "flush" in flags:
        key = "        noc_async_write_barrier();\n    }"
        c = patch_once(c, key, "        noc_async_writes_flushed();\n    }\n    noc_async_write_barrier();")
    return c


def contiguous(patch):
    # The header must be adjacent to the payload, whose start retains 64-byte
    # alignment. Eight packets of up to 13 rows fit in each first-wave slot.
    patch.setattr(ed, "SLOT_PADDING", 128 + 8 * 128)
    r = patch_once(ed._READER, "(96 * STAGE_BYTES + 128)", "(96 * STAGE_BYTES + 128 + 8 * 128)")
    r = patch_once(r, "head + 64 + j * STAGE_BYTES", "head + 64 + (1 + j / 13) * 128 + j * STAGE_BYTES")
    patch.setattr(ed, "_READER", r)
    s = patch_once(
        ed._SEND,
        "const uint32_t src = head + 64 + j * STAGE_BYTES;",
        "const uint32_t src = head + 64 + (1 + j/RPP)*128 + j*STAGE_BYTES;",
    )
    i = s.index("            if constexpr (FABRIC) {\n                for (uint32_t h = 0; h < NH;")
    j = s.index("#if SPLIT", i)
    s = s[:i] + s[j:]
    i = s.index("                        const uint32_t index = (j / RPP) % NH;")
    j = s.index("                        packet->", i)
    s = (
        s[:i]
        + """                        static_assert(sizeof(PACKET_HEADER_TYPE)<=128);
                        const uint32_t addr = src - sizeof(PACKET_HEADER_TYPE);
                        auto packet=reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(addr);
                        route_to(packet,get_arg_val<uint32_t>(nodes+cur));
"""
        + s[j:]
    )
    s = patch_once(
        s,
        "conn.send_current_slot_stateful_non_blocking(src, n * STAGE_BYTES, reinterpret_cast<uint32_t>(packet));",
        "conn.send_current_slot_stateful_non_blocking_from_address(addr,n*STAGE_BYTES+sizeof(PACKET_HEADER_TYPE));",
    )
    patch.setattr(ed, "_SEND", s)


def tune(name, patch):
    flags = set(name.split("+"))
    assert flags <= {
        "flow",
        "single",
        "select",
        "short",
        "early",
        "map",
        "window",
        "wide",
        "inline",
        "state",
        "credit",
        "address",
        "delay",
        "linear",
        "clean",
        "unroll",
        "ready",
        "tile",
        "flush",
    }
    patch.setattr(ed, "_SEND", network(ed._SEND, flags))
    patch.setattr(ed, "_HASH", plan(ed._HASH, flags))
    patch.setattr(ed, "_CONV", pack(ed._CONV, flags))
    if "unroll" in flags:
        key = "                for (uint32_t j = 0; j < count;"
        patch.setattr(ed, "_READER", patch_once(ed._READER, key, "                #pragma GCC unroll 4\n" + key))

    if "inline" in flags:
        assert "state" in flags
        contiguous(patch)

    if "single" in flags:
        key = "#if PIPELINE\n    uint64_t bases"
        patch.setattr(ed, "_SEND", patch_once(ed._SEND, key, "#if PIPELINE && !SPLIT\n    uint64_t bases"))
    if "early" in flags:
        h = ed._HASH
        i = h.index("    const uint32_t done = get_semaphore(done_sem);")
        j = h.index("    noc_async_atomic_barrier();", i)
        notify = h[i:j]
        h = h[:i] + h[j:]
        key = "    if (ok && (lo < end"
        h = patch_once(h, key, "    auto notify = [&](){\n" + notify + "    };\n" + key)
        h = patch_once(h, "        const uint32_t hist_end", "        notify();\n        const uint32_t hist_end")
        h = patch_once(h, "    }\n#if !DIRECT\n    it[0]", "    } else { notify(); }\n#if !DIRECT\n    it[0]")
        patch.setattr(ed, "_HASH", h)
    if "map" in flags:
        key = "                for (uint32_t i = 0; i < nb; ++i)"
        assert ed._HASH.count(key) == 2
        patch.setattr(ed, "_HASH", ed._HASH.replace(key, "                #pragma GCC unroll 4\n" + key))
    if "window" in flags:
        h = ed._HASH
        i = h.index("                for (uint32_t t = lo; t < end; ++t)")
        j = h.index("                    const bool stop0", i)
        h = (
            h[:i]
            + """                uint32_t c0=comp[2],c1=comp[1],c2=comp[0];
                for (uint32_t t = lo; t < end; ++t) {
                    const uint32_t c3=c2;
                    c2=c1; c1=c0; c0=comp[t-lo+3];
"""
            + h[j:]
        )
        patch.setattr(ed, "_HASH", h)
    if "wide" in flags:
        key = "                for (uint32_t k = 0; k < 8; ++k)"
        patch.setattr(ed, "_CONV", ed._CONV.replace(key, "                #pragma GCC unroll 4\n" + key, 1))
    patch.setattr(ed, "SELECTIVE", "select" in flags)
    patch.setattr(ed, "PREFIX", 64 if "short" in flags else 96)
