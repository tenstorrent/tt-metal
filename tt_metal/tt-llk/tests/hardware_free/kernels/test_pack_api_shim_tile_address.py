# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Keep the hand copies of the pack API shim equal to the metal functions they stand for.

The shim (tests/helpers/include/pack_api_shim.h) cannot include the metal headers, which need headers the tt-llk tests do not provide,
so it carries copies of get_output_tile_address (llk_pack_common_api.h), main_pack_init (llk_pack_init of llk_pack_tile_api.h) and
cb_push_back (the pointer update of llk_push_tiles in llk_io_pack.h, which cb_push_back of the compute API calls). One test per
function compares the function texts, comments and whitespace aside, so a change to a metal function fails here until the shim follows.
The run-time FP32 DEST switch's restore of the shared pack words (llk_pack_restore_kernel_mode_config, called by llk_pack_wait_fp32_dest_acc)
is laid out differently in the shim (pack_wait_fp32_dest_acc), so its test compares the pieces: the shared-word constants, the guards and the writes.
The shim's LLK_ASSERTs on the CB index are its own addition and are left out of the comparison. main_pack_init is compared while the
metal llk_pack_init is main's (before llk_pack_init_body exists); after that the shim copy stands for main's init and the test skips.

Skip in standalone tt-llk checkouts, where the metal headers are absent.
"""

import re
from pathlib import Path

import pytest

# tests/hardware_free/kernels -> hardware_free -> tests -> tt-llk -> tt_metal
_TT_METAL = Path(__file__).resolve().parents[4]
_API = _TT_METAL / "hw" / "ckernels" / "blackhole" / "metal"
_COMMON = _API / "llk_api" / "llk_pack_common_api.h"
_TILE = _API / "llk_api" / "llk_pack_tile_api.h"
_IO = _API / "llk_io" / "llk_io_pack.h"
_SHIM = Path(__file__).resolve().parents[2] / "helpers" / "include" / "pack_api_shim.h"

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_SHIM_ASSERT = re.compile(r"LLK_ASSERT\([^;]*PACK_API_SHIM_LAST_CB[^;]*;")

pytestmark = pytest.mark.skipif(
    not _API.exists(), reason="metal headers are absent in a standalone tt-llk"
)


def _stripped(path):
    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", path.read_text()))


def _body(source, signature):
    """The function whose header matches `signature` (a regex), up to its closing brace."""
    match = re.search(signature + r"\s*\{", source)
    assert match, f"could not find {signature}"
    depth = 1
    pos = match.end()
    while depth:
        pos += 1
        depth += {"{": 1, "}": -1}.get(source[pos - 1], 0)
    return source[match.start() : pos]


def _flat(text):
    return "".join(text.split())


def test_shim_get_output_tile_address_is_the_metal_one():
    signature = r"template\s*<[^>]*>\s*inline\s+std::uint32_t\s+get_output_tile_address\s*\([^)]*\)"
    shim = _SHIM_ASSERT.sub("", _body(_stripped(_SHIM), signature))
    assert _flat(shim) == _flat(_body(_stripped(_COMMON), signature))


def test_shim_main_pack_init_is_llk_pack_init():
    shim = _SHIM_ASSERT.sub(
        "",
        _body(
            _stripped(_SHIM),
            r"template\s*<[^>]*>\s*inline\s+void\s+main_pack_init\s*\([^)]*\)",
        ),
    )
    if "llk_pack_init_body" in _stripped(_TILE):
        pytest.skip(
            "llk_pack_init of this tree is no longer main's: the shim copy stands for main's init"
        )
    metal = _body(
        _stripped(_TILE),
        r"template\s*<[^>]*>\s*inline\s+void\s+llk_pack_init\s*\(\s*const\s+std::uint32_t\s+pack_output\s*,\s*const\s+std::uint32_t\s+num_tiles\s*,\s*const\s+std::uint32_t\s+input_operand\s*\)",
    )
    # the body of main's llk_pack_init ends in llk_pack_init_impl, which is _llk_pack_init_ alone on Blackhole
    metal = metal.replace("llk_pack_init_impl<", "_llk_pack_init_<")
    assert _flat(shim[shim.index("{") :]) == _flat(metal[metal.index("{") :])


def test_shim_cb_push_back_is_the_pointer_update_of_llk_push_tiles():
    def update(text, name):
        flat = _flat(text).replace(f"{name}.", "cb.")
        end_text = "cb.fifo_wr_ptr-=cb.fifo_size;}"
        return flat[
            flat.index("cb.fifo_wr_ptr+=num_words;") : flat.index(end_text)
            + len(end_text)
        ]

    shim = _SHIM_ASSERT.sub(
        "",
        _body(
            _stripped(_SHIM),
            r"inline\s+void\s+cb_push_back\s*\(const\s+std::uint32_t\s+cb\s*,\s*const\s+std::uint32_t\s+num_tiles\)",
        ),
    )
    metal = _body(
        _stripped(_IO),
        r"inline\s+void\s+llk_push_tiles\s*\(const\s+std::int32_t\s+operand\s*,\s*const\s+std::int32_t\s+num_tiles\)",
    )
    assert update(shim, "c") == update(metal, "cb")
    # one tile is a page of the CB in both
    assert "num_words=num_tiles*c.fifo_page_size;" in _flat(shim)
    assert "num_words=num_tiles*cb.fifo_page_size;" in _flat(metal)


def test_shim_block_flags_helper_is_the_metal_one():
    """The block pack flags a skipped reconfigure sets: the shim's helper is the metal helper (names aside)."""
    shim = _body(
        _stripped(_SHIM),
        r"__attribute__\(\(always_inline\)\)\s+inline\s+void\s+pack_assert_block_flags_of_output\s*\([^)]*\)",
    )
    metal = _body(
        _stripped(_COMMON),
        r"__attribute__\(\(always_inline\)\)\s+inline\s+void\s+llk_pack_assert_block_flags_of_output\s*\([^)]*\)",
    )
    assert _flat(shim[shim.index("{") :]) == _flat(metal[metal.index("{") :])


def test_metal_constant_old_new_reconfigures_set_the_block_flags_when_skipped():
    """Both llk_pack_reconfig_data_format_ct2 forms (old output at run time, and at compile time) reach the block flag
    refresh when the two outputs have the same pack format, as the run-time (old, new) form does.
    """
    source = _stripped(_COMMON)
    for signature in (
        r"template\s*<[^>]*>\s*__attribute__\(\(always_inline\)\)\s+inline\s+void\s+llk_pack_reconfig_data_format_ct2\s*\(\s*const\s+std::uint32_t\s+old_output\s*\)",
        r"template\s*<[^>]*>\s*__attribute__\(\(always_inline\)\)\s+inline\s+void\s+llk_pack_reconfig_data_format_ct2\s*\(\s*\)",
    ):
        assert "llk_pack_assert_block_flags_of_output(new_output)" in _body(
            source, signature
        )


def _bodies(source, header):
    """Every block that follows a match of `header` (a regex), each up to its closing brace."""
    return [
        _body(source[match.start() :], header)
        for match in re.finditer(header + r"\s*\{", source)
    ]


# (type, constant function, writer) of each shared pack word the run-time FP32 DEST switch writes again
_SHARED_WORDS = {
    "threshold": (
        "llk_pack_threshold_t",
        "llk_pack_shared_threshold",
        "reconfigure_exp_threshold_word",
    ),
    "dest_rd_ctrl": (
        "llk_pack_dest_rd_ctrl_t",
        "llk_pack_shared_dest_rd_ctrl",
        "reconfigure_dest_rd_ctrl_word",
    ),
}


def _restore_pieces(body, word, guard, mode):
    """What one side does for a shared pack word: the constant it computes (the kernel's FP32 DEST mode spelled `mode`),
    and whether the write of its bits sits under both the constant's .shared test and the `enable == mode` guard.
    """
    type_name, constant_fn, writer = _SHARED_WORDS[word]
    decl = re.search(
        rf"constexpr\s+ckernel::packer::{type_name}\s+(\w+)\s*=\s*(ckernel::packer::{constant_fn}<[^;]*>\([^;]*\))\s*;",
        body,
    )
    assert decl, f"no {word} constant in {body[:80]!r}"
    name, call = decl.group(1), _flat(decl.group(2))
    write = _flat(f"ckernel::packer::{writer}({name}.bits);")
    shared_tests = _bodies(body, rf"if\s+constexpr\s*\({name}\.shared\)")
    guards = _bodies(body, guard)
    in_shared = [_flat(b) for b in shared_tests]
    in_guard = [_flat(b) for b in guards]
    assert any(
        write in b for b in in_shared
    ), f"{word}: the write is not under {name}.shared"
    assert any(write in b for b in in_guard), f"{word}: the write is not under {guard}"
    return call.replace(mode, "<mode>")


def test_shim_fp32_switch_restore_is_the_metal_one():
    """Back at the kernel's FP32 DEST mode the switch writes the exponent threshold and PCK_DEST_RD_CTRL words every pack CB shares again.
    The card tests run only the shim's copy, so the metal restore is pinned to it: the same constants, the same guards, the same writes.
    """
    metal_restore = _body(
        _stripped(_COMMON),
        r"template\s*<[^>]*>\s*inline\s+void\s+llk_pack_restore_kernel_mode_config\s*\(bool\s+enable\)",
    )
    metal_wait = _body(
        _stripped(_COMMON),
        r"inline\s+void\s+llk_pack_wait_fp32_dest_acc\s*\(bool\s+enable\)",
    )
    shim = _body(
        _stripped(_SHIM),
        r"inline\s+void\s+pack_wait_fp32_dest_acc\s*\(const\s+bool\s+enable\)",
    )
    # the metal wait sets the mode, restores, then forgets the live output; the shim does the same steps inline
    flat_wait = _flat(metal_wait)
    steps = [
        "_llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(enable);",
        "llk_pack_restore_kernel_mode_config(enable);",
        "ckernel::packer::llk_pack_live_forget();",
    ]
    assert [flat_wait.index(_flat(s)) for s in steps] == sorted(
        flat_wait.index(_flat(s)) for s in steps
    )
    assert "_llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(enable);" in _flat(shim)
    assert "ckernel::packer::llk_pack_live_forget();" in _flat(shim)
    # the metal kernel mode is DST_ACCUM_MODE (through kernel_mode), the shim's is_fp32_dest_acc_en
    metal_restore = metal_restore.replace("kernel_mode", "DST_ACCUM_MODE").replace(
        "static_cast<bool>(static_cast<int>(DST_ACCUM_MODE) + late_eval * 0)",
        "DST_ACCUM_MODE",
    )
    for word in _SHARED_WORDS:
        metal_call = _restore_pieces(
            metal_restore,
            word,
            r"if\s*\(enable\s*==\s*static_cast<bool>\(DST_ACCUM_MODE\)\)",
            "DST_ACCUM_MODE",
        )
        shim_call = _restore_pieces(
            shim,
            word,
            r"if\s*\(enable\s*==\s*is_fp32_dest_acc_en\)",
            "is_fp32_dest_acc_en",
        )
        assert shim_call == metal_call
