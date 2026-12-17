# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hardware free: LLK_COPY_KERNEL needs the factory's hint and is not derived from the SFPU chain text.

The hint lists programs; it does not say that a program copies tiles (three of the five listed ops do math). A true
LLK_COPY_KERNEL therefore only keeps main's code, and no reader may take a path that is valid for a copy alone.

usage: python3 test_kernel_flags_copy_hint.py (or pytest).
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
API = REPO / "tt_metal/hw/ckernels/blackhole/metal/llk_api"
COMPUTE_API = REPO / "tt_metal/hw/inc/api/compute"
UNARY = REPO / "ttnn/cpp/ttnn/operations/eltwise/unary/common/unary_op_utils.cpp"
HINT_OPS = ["IDENTITY", "BITCAST", "LGAMMA", "HARDSWISH", "LOGSIGMOID"]
# Where a key reader may sit. A new file reading the key fails the reader test until it is listed here and checked.
READER_ROOTS = ["tt_metal/hw", "tt_metal/tt-llk/tt_llk_blackhole"]
KEY_FILES = {
    "llk_kernel_flags.h",  # the default of the hint
    "llk_copy_kernel.h",  # LLK_COPY_KERNEL = hint && DEST mode && CB formats
    "llk_pack_common_api.h",  # llk_pack_copy_api<1>::value = LLK_COPY_KERNEL
    "cpack_common.h",  # llk_pack_copy_api, llk_pack_copy
    "llk_pack_common.h",  # the pack release (llk_pack_copy)
    "tile_move_copy.h",  # copy_tile (LLK_COPY_KERNEL)
}


def comments_text(text):
    """The text of the // comments of a source, joined, with the comment markers dropped and blanks collapsed."""
    return " ".join(
        re.sub(r"\s+", " ", m.group(1)).strip()
        for m in re.finditer(r"//([^\n]*)", text)
    )


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)


def in_negated_group(code, pos):
    """True if code[pos] sits inside a parenthesis group of its statement that opens right after a '!'."""
    start = code.rfind(";", 0, pos) + 1
    stack = []
    for i in range(start, pos):
        if code[i] == "(":
            stack.append(code[:i].rstrip().endswith("!"))
        elif code[i] == ")" and stack:
            stack.pop()
    return any(stack)


def key_uses_keep_main(name, code):
    """Violations of the reader rule in one file's code (comments stripped); [] when every use keeps main's code."""
    bad = []
    if name == "llk_copy_kernel.h":
        return bad  # the definition of LLK_COPY_KERNEL
    for m in re.finditer(r"(?<![A-Za-z0-9_])LLK_COPY_KERNEL(?![A-Za-z0-9_])", code):
        stmt_start = code.rfind("\n", 0, m.start()) + 1
        line = code[stmt_start : code.find("\n", m.end())]
        if name == "llk_pack_common_api.h" and re.search(
            r"static\s+constexpr\s+bool\s+value\s*=\s*LLK_COPY_KERNEL\s*;", line
        ):
            continue  # the trait; its readers are checked below
        if code[: m.start()].rstrip().endswith("!"):
            continue  # a negated use: the early forms are off on a true key
        bad.append(f"{name}: LLK_COPY_KERNEL used without a negation: {line.strip()}")
    for m in re.finditer(r"llk_pack_copy\s*<", code):
        if not in_negated_group(code, m.start()):
            bad.append(f"{name}: llk_pack_copy read outside a negated group")
    for m in re.finditer(r"llk_pack_copy_api\s*<[^>]*>\s*::\s*value", code):
        if name != "cpack_common.h":
            bad.append(f"{name}: llk_pack_copy_api value read outside llk_pack_copy")
    return bad


def test_hint_defaults_to_zero():
    text = (API / "llk_kernel_flags.h").read_text()
    assert re.search(
        r"#ifndef\s+LLK_COPY_KERNEL_HINT\s*\n#define\s+LLK_COPY_KERNEL_HINT\s+0", text
    )


def test_copy_kernel_reads_the_hint_not_the_chain_text():
    text = (API / "llk_copy_kernel.h").read_text()
    assert re.search(
        r"#define\s+LLK_COPY_KERNEL\s*\\?\s*\(\s*LLK_COPY_KERNEL_HINT\s*&&", text
    )
    assert "SFPU_OP_CHAIN" not in text and "#__VA_ARGS__" not in text


def test_unary_factory_sets_it_for_the_copy_ops():
    if not UNARY.is_file():
        pytest.skip(
            "ttnn sources are not part of this checkout (tt-llk / tt_metal/hw archive)"
        )
    text = UNARY.read_text()
    body = text[text.index("get_unary_chain_defines(") :]
    switch = body[
        body.index("switch (op_chain[0].type())") : body.index(
            'defines["LLK_COPY_KERNEL_HINT"]'
        )
    ]
    assert sorted(re.findall(r"case UnaryOpType::(\w+):", switch)) == sorted(HINT_OPS)
    assert 'defines["LLK_COPY_KERNEL_HINT"] = "1"' in body
    assert body.count('defines["LLK_COPY_KERNEL_HINT"]') == 1


def test_copy_tile_early_poll_is_a_template_argument_defaulting_to_the_kernel_choice():
    text = (COMPUTE_API / "tile_move_copy.h").read_text()
    assert re.search(
        r"enum class CopyTileEarlyPoll\s*\{\s*KernelDefault,\s*Off,\s*On\s*\};", text
    )
    head = re.search(r"template\s*<([^>]*)>\s*ALWI void copy_tile\(", text)
    assert head, "copy_tile template header"
    assert re.search(
        r"CopyTileEarlyPoll\s+early_poll_mode\s*=\s*CopyTileEarlyPoll::KernelDefault",
        head.group(1),
    )
    body = text[text.index("ALWI void copy_tile(") :]
    body = body[: body.index("MATH((llk_math_eltwise_unary_datacopy<")]
    # the kernel-wide choice is still what the default argument selects, and On states the poll without it
    for term in (
        "early_poll_mode == CopyTileEarlyPoll::On",
        "early_poll_mode == CopyTileEarlyPoll::KernelDefault",
        "LLK_SIZE_MODE",
        "llk_int_cbs(unpack_src_format)",
        "LLK_COPY_KERNEL",
        "is_used_d<7",
        "is_used_d<8",
    ):
        assert term in body, term


def test_the_comments_say_the_key_is_not_a_copy_claim():
    """The three math ops carry the key, so each place that explains it says what a reader may rely on."""
    flags = comments_text((API / "llk_kernel_flags.h").read_text())
    kernel = comments_text((API / "llk_copy_kernel.h").read_text())
    assert "does not say that the program copies tiles" in flags
    assert "never selects a path that is valid for a copy only" in flags
    assert "does not say that the kernel copies" in kernel
    assert "never a path that is valid for a copy alone" in kernel
    assert "hardswish" in flags and "logsigmoid" in flags and "lgamma" in flags
    if UNARY.is_file():
        factory = comments_text(UNARY.read_text())
        assert "The key never says that a program copies tiles" in factory
        assert "no path that only a copy can take" in factory
        assert "marks as a copy" not in factory
    assert "marks as a copy" not in flags + kernel


def test_every_reader_keeps_main_code_on_a_true_key():
    """No code reads the key as 'this kernel copies': each use of LLK_COPY_KERNEL is negated (a form that is off on a true
    key) or is the trait, and each read of the trait is inside a negated group."""
    readers = {}
    for root in READER_ROOTS:
        base = REPO / root
        if not base.is_dir():
            pytest.skip("tt_metal/hw / tt-llk are not part of this checkout")
        for path in base.rglob("*"):
            if path.suffix not in (".h", ".hpp", ".cpp", ".cc") or not path.is_file():
                continue
            raw = path.read_text(errors="ignore")
            if "LLK_COPY_KERNEL" not in raw and "llk_pack_copy" not in raw:
                continue
            readers[path.name] = strip_comments(raw)
    unlisted = sorted(set(readers) - KEY_FILES)
    assert (
        not unlisted
    ), f"new reader of the copy-kernel key, check it keeps main's code: {unlisted}"
    for name, code in sorted(readers.items()):
        assert key_uses_keep_main(name, code) == [], name


def test_reader_check_rejects_a_copy_only_path():
    ok = "constexpr bool early_poll = a && !LLK_COPY_KERNEL && b;"
    assert key_uses_keep_main("tile_move_copy.h", ok) == []
    assert key_uses_keep_main("tile_move_copy.h", "if constexpr (LLK_COPY_KERNEL) {}")
    ok = "constexpr bool f = x && (p || !((q && r) || llk_pack_copy<d>(e)));"
    assert key_uses_keep_main("llk_pack_common.h", ok) == []
    assert key_uses_keep_main(
        "llk_pack_common.h", "constexpr bool f = llk_pack_copy<d>(e);"
    )
    assert key_uses_keep_main(
        "llk_pack_common.h", "constexpr bool f = !a && llk_pack_copy<d>(e);"
    )
    assert key_uses_keep_main(
        "other.h", "constexpr bool v = llk_pack_copy_api<1>::value;"
    )


if __name__ == "__main__":
    test_hint_defaults_to_zero()
    test_copy_kernel_reads_the_hint_not_the_chain_text()
    test_unary_factory_sets_it_for_the_copy_ops()
    test_the_comments_say_the_key_is_not_a_copy_claim()
    test_every_reader_keeps_main_code_on_a_true_key()
    test_reader_check_rejects_a_copy_only_path()
    test_copy_tile_early_poll_is_a_template_argument_defaulting_to_the_kernel_choice()
    print("ok")
