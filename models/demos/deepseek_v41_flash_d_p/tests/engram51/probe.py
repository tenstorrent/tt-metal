# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Test-only wall-clock probes. Retain pristine production kernels for every clean run."""
import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import engram_device as ed


def patch_once(src: str, key: str, replacement: str) -> str:
    assert src.count(key) == 1, key
    return src.replace(key, replacement)


def instrument(mesh, monkeypatch) -> None:
    # The unmodified hub has no incoming local semaphore increments. Reuse its two
    # otherwise idle semaphore words. The status record has eight spare words.
    hub = ed._xy(mesh, ttnn.CoreCoord(0, 0))
    tick = "(*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))"

    def after(text, key, extra):
        return patch_once(text, key, key + "\n" + extra)

    src = after(ed._HUB, "void kernel_main() {", f"const uint32_t origin = {tick};")
    src = after(src, "const uint32_t go = get_semaphore(go_sem);", f"sv[8]=origin; sv[9]={tick};")
    src = after(
        src,
        "noc_async_write(out, EMB.get_noc_addr(0), W * 4);",
        f"""
        if (!wait_min(get_semaphore(1),n_hash * (PIPELINE ? 2 : 1))) sv[6]=1;
        sv[10]={tick};
    """,
    )
    src = after(src, "noc_semaphore_inc(get_noc_addr(rows_sem), 0u - expect);", f"sv[11]={tick};")
    key = "for (uint32_t i = 0; i < n_conv; ++i)"
    src = patch_once(src, key, f"sv[12]={tick};\n" + key)
    key = "noc_async_write(stat, ST.get_noc_addr(0), 64);"
    src = patch_once(
        src,
        key,
        f"""
        if (!wait_min(go,n_conv * (PIPELINE ? 2 : 1))) sv[7]=1;
        sv[13]={tick};
        {key}
    """,
    )
    src = after(src, "noc_semaphore_inc(get_noc_addr(req_sem), 0u - NCHIPS);", f"sv[14]={tick};")
    src = after(src, "noc_semaphore_inc(get_noc_addr(early_sem), 0u - NCHIPS);", f"sv[15]={tick};")
    monkeypatch.setattr(ed, "_HUB", src)
    for name, sem in [("_HASH", 1), ("_CONV", 0)]:
        body = getattr(ed, name).rstrip()
        assert body.endswith("}")
        monkeypatch.setattr(
            ed,
            name,
            body[:-1]
            + f"""
        noc_semaphore_inc(get_noc_addr({hub>>16},{hub&65535},get_semaphore({sem})),1);
        noc_async_atomic_barrier();
        }}
        """,
        )


def instrument_senders(monkeypatch) -> None:
    """Diagnostic pipeline only. Request page 1 is unused by the coalesced format."""
    s = ed._SEND

    def before(key, code):
        nonlocal s
        s = patch_once(s, key, code + "\n" + key)

    before(
        "    uint64_t bases[2][NUM_DRAM_BANKS];",
        """
    auto tick = []() -> uint32_t {
        return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    };
    uint32_t issue = 0, barrier = 0, publish = 0, credit = 0, drain = 0, rows = 0, packets = 0;
    const uint32_t origin = tick();
    """,
    )
    before("    for (uint32_t wave = 0;", "    const uint32_t setup = tick() - origin;")
    before(
        "                for (uint32_t j = 0; j < count; ++j) {\n                    const uint32_t address",
        """
                rows += count;
                const uint32_t r0 = tick();""",
    )
    before(
        "                for (uint32_t j = 0; j < previous;",
        """
                const uint32_t r1 = tick();
                issue += r1 - r0;""",
    )
    s = patch_once(
        s,
        "if (j && !index) noc_async_writes_flushed();",
        """if (j && !index) {
                            const uint32_t t = tick();
                            noc_async_writes_flushed();
                            drain += tick()-t;
                        }""",
    )
    before(
        "                        conn.wait_for_empty_write_slot();\n                        conn.send_current_slot_non_blocking(src, n",
        """
                        ++packets;
                        const uint32_t c0 = tick();""",
    )
    before(
        "                        conn.send_current_slot_non_blocking(src, n",
        "                        credit += tick() - c0;",
    )
    before("                // Local completion is an atomic", "                publish += tick()-r1;")
    before(
        "                noc_async_read_barrier();\n                previous = count;",
        "                const uint32_t r2 = tick();",
    )
    before("                previous = count;", "                barrier += tick()-r2;")
    before(
        "    if constexpr (FABRIC) {\n        conn.close();",
        """
    const uint32_t elapsed = tick() - origin;
    const uint32_t metrics[16] = {elapsed,setup,issue,barrier,publish-credit-drain,credit,drain,rows,packets,n_mine,FABRIC,my_q,me,0,0,0};
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win);
    for (uint32_t j=0; j<16; ++j) out[j] = metrics[j];
    noc_async_write(win, IB.get_noc_addr(1,me*64),64);
    noc_async_write_barrier();
    """,
    )
    monkeypatch.setattr(ed, "_SEND", s)
