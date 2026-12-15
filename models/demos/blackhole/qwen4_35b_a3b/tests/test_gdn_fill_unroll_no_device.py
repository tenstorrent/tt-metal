# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn F1 (``QWEN4_GDN_FILL_UNROLL``) CPU tests: the reader's ``fill_words`` stores 16 words per loop pass instead of 1 (perf only, bit-identical).  Source checks of the
kernel text (the OFF branch is the original function, the ON branch stores offsets 0..15 once each, step 16, bound ``k + 16 <= words``, remainder loop), an executable model of
the stored words (rolled == unrolled for every word count), the word counts of every call site, and the host plumbing (reader-only define, off by default).  The kernel's
behaviour is checked on the simulator (``sim/run_f1_*.sh``: digests, ELF identity, store-sequence diff, mutants)."""

import os
import re
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

KDIR = Path(gs.__file__).parent / "kernels"
READER = (KDIR / "reader.cpp").read_text()
INIT = (Path(gs.__file__).parent / "__init__.py").read_text()

ORIGINAL_BODY = """void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}
"""
CONSTANTS = {"fp32_tile_bytes": 4096, "bf16_tile_bytes": 2048, "qkv_tiles": 12, "head_tiles": 4, "tile_words": 1024}
# every fill of the reader (words per call), in source order: scalers 2 x 1024, a / b 1024, the taps NaN fill (only for QWEN4_GDN_TAPS_ROW=2), then G-A0b / G-A0c: the replay row tiles k / u 2 x 4096 + decay 1024,
# the chunk's masks 4 x 1024 + 1024 (skipped when the writer builds them, GDN_CHUNK_OPT & 3), the G-A0b per-row decay + beta 2 x 1024 + mask 512, then the base item's decay + beta 2 x 1024 + mask 512
EXPECTED_SITES = [1024, 1024, 1024, 24576, 4096, 4096, 1024, 4096, 1024, 1024, 1024, 512, 1024, 1024, 512]


def split_branches(src):
    m = re.search(r"#if GDN_FILL_UNROLL\n(.*?)#else\n(.*?)#endif\n", src, re.S)
    return (m.group(1), m.group(2)) if m else (None, None)


def fill_violations(reader, init):
    """Every way the F1 source can be wrong, as a list of strings (empty = fine); the mutants below must each produce at least one."""
    bad = []
    if not re.search(r"#ifndef GDN_FILL_UNROLL\n#define GDN_FILL_UNROLL 0\n#endif\n", reader):
        bad.append("default of GDN_FILL_UNROLL is not 0")
    on, off = split_branches(reader)
    if on is None:
        return bad + ["no #if GDN_FILL_UNROLL / #else / #endif around fill_words"]
    if off != ORIGINAL_BODY:
        bad.append("the OFF branch is not the original fill_words text")
    stores = re.findall(r"dst\[k \+ (\d+)\] = value;", on)
    if sorted(map(int, stores)) != list(range(16)) or len(stores) != 16:
        bad.append(f"unrolled stores are not offsets 0..15 once each: {stores}")
    if "for (; k + 16 <= words; k += 16) {" not in on:
        bad.append("unrolled loop is not `for (; k + 16 <= words; k += 16)`")
    if "for (; k < words; ++k) {" not in on or on.count("dst[k] = value;") != 1:
        bad.append("remainder loop missing or wrong")
    if on.count("uint32_t k = 0;") != 1:
        bad.append("loop counter init")
    if "volatile uint32_t" not in on:
        bad.append("destination is not volatile")
    sites = re.findall(r"fill_words\((.*?), (.*?), (.*?)\);", reader)
    words = []
    for _, w, _ in sites:
        words.append(eval(w.replace("/", "//"), {}, dict(CONSTANTS)))  # noqa: S307  (our own constant expressions)
    if words != EXPECTED_SITES:
        bad.append(f"call-site word counts changed: {words}")
    # the host side: reader only, default off
    if 'if int(os.environ.get("QWEN4_GDN_FILL_UNROLL", "0")):' not in init:
        bad.append("host flag test missing")
    if init.count('"GDN_FILL_UNROLL"') != 1:
        bad.append("the define must be appended exactly once")
    m = re.search(r"defines=reader_defines,", init)
    if not m or 'reader_defines.append(("GDN_FILL_UNROLL", "1"))' not in init:
        bad.append("define is not reader-only")
    if re.search(r"head_defines\.append\(\(\"GDN_FILL_UNROLL\"", init):
        bad.append("define leaks into head_defines (writer / compute would recompile)")
    return bad


def model_fill(on_src, words, value, base_mem):
    """Execute the ON branch's stores (parsed from the source) on a word array; returns the array and the store order."""
    offs = [int(x) for x in re.findall(r"dst\[k \+ (\d+)\] = value;", on_src)]
    mem, order, k = list(base_mem), [], 0
    while k + 16 <= words:
        for o in offs:
            mem[k + o] = value
            order.append(k + o)
        k += 16
    while k < words:
        mem[k] = value
        order.append(k)
        k += 1
    return mem, order


def test_source_is_clean():
    assert fill_violations(READER, INIT) == []


@pytest.mark.parametrize("words", [16, 32, 512, 1024, 24576, 17, 31, 47, 0, 1])
def test_unrolled_store_sequence_equals_rolled(words):
    on, _ = split_branches(READER)
    base = [0xDEAD0000 + i for i in range(words + 40)]  # words past `words` must stay untouched
    mem, order = model_fill(on, words, 0x3F800000, base)
    rolled = list(base)
    for k in range(words):
        rolled[k] = 0x3F800000
    assert mem == rolled
    assert order == list(range(words)), "same ascending order, no word twice"


def test_flag_off_by_default_and_reader_only(monkeypatch):
    monkeypatch.delenv("QWEN4_GDN_FILL_UNROLL", raising=False)
    assert os.environ.get("QWEN4_GDN_FILL_UNROLL") is None
    # not part of the base LEVER_DEFAULTS: the model sets it only through F1_LEVER (B = 4 | 8, V2 ring round, D-294; tests/test_model_no_device.py)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model

    assert all(name != "QWEN4_GDN_FILL_UNROLL" for name, _ in model.LEVER_DEFAULTS)


def mutate(src, old, new, count=1):
    assert src.count(old) == count, (src.count(old), old)
    return src.replace(old, new)


MUTANTS = {
    "m1_drop_a_store": lambda r, i: (mutate(r, "        dst[k + 9] = value;\n", ""), i),
    "m2_duplicate_offset": lambda r, i: (
        mutate(r, "        dst[k + 9] = value;\n", "        dst[k + 8] = value;\n"),
        i,
    ),
    "m3_extra_word": lambda r, i: (mutate(r, "        dst[k + 15] = value;\n", "        dst[k + 16] = value;\n"), i),
    "m4_wrong_stride": lambda r, i: (mutate(r, "k + 16 <= words; k += 16", "k + 16 <= words; k += 15"), i),
    "m5_bound_off_by_one": lambda r, i: (mutate(r, "k + 16 <= words; k += 16", "k + 17 <= words; k += 16"), i),
    "m6_remainder_dropped": lambda r, i: (
        mutate(
            r,
            "    for (; k < words; ++k) {  // the remainder (empty at every call site: the word counts are multiples of 16)\n        dst[k] = value;\n    }\n",
            "",
        ),
        i,
    ),
    "m7_flag_default_on": lambda r, i: (mutate(r, "#define GDN_FILL_UNROLL 0\n", "#define GDN_FILL_UNROLL 1\n"), i),
    "m8_off_branch_changed": lambda r, i: (
        mutate(r, "for (uint32_t k = 0; k < words; ++k) {", "for (uint32_t k = 0; k <= words; ++k) {"),
        i,
    ),
    "m9_call_site_words": lambda r, i: (
        mutate(
            r, "fill_words(ab_l1, 2 * bf16_tile_bytes / 4, 0);", "fill_words(ab_l1, 2 * bf16_tile_bytes / 4 + 1, 0);"
        ),
        i,
    ),
    "m10_define_in_head_defines": lambda r, i: (
        r,
        mutate(
            i,
            "    reader_defines = [*head_defines, *out_defines]\n",
            '    head_defines.append(("GDN_FILL_UNROLL", "1"))\n    reader_defines = [*head_defines, *out_defines]\n',
        ),
    ),
    "m11_flag_in_compute_defines": lambda r, i: (
        r,
        mutate(
            i,
            "defines=[*defines, *head_defines[2:]],",
            'defines=[*defines, *head_defines[2:], ("GDN_FILL_UNROLL", "1")],',
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_mutant_is_caught(name):
    reader, init = MUTANTS[name](READER, INIT)
    assert fill_violations(reader, init), f"mutant {name} slipped through"
