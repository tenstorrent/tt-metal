# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: ``kv_quant.h``, THE quantizer of the raw fp8_e4m3 KV pool (P2 F1 M2; b5-model ``p2/P2_F1_CPU_SPEC.md`` s2 / s5, ``P2_F1_CPU_SPEC_v3.md`` s1 / s3).  No device, no simulator: the header (stdlib only, no tt include) is compiled
with the host g++ and run through ``tests/kv_quant_host_driver.cpp``: the code the decode writer runs on the device, executed on the host.

* exhaustive: every one of the 65,536 bf16 patterns at every one of the four element positions of a word (the other three LCG-random) is byte-equal to the python table ``kv_quant_ref.quant_codes`` (sha256 pinned there), and the NaN count of
  every word equals the number of NaN inputs;
* the row assembly (``write_row``): plain 512 B / K-split 576 B rows from 16 pack tiles with the lane row at its face position (random junk in every other row of the tiles), all 32 lanes for the every-class data set (both face pairs, the edge lanes for the other two), three data sets (gaussian, specials, random bits):
  byte-equal to ``kv_quant_ref.quant_row``; canaries before / after the row untouched (nothing written past the row); ones 0x38 and pad 0x00 written by the kernel (the row buffer is pre-filled with junk);
* the PREFILL assembly (``write_row_rm``, M3-1: a row-major bf16 row [V 256 | K 256] -> the same pool row, same chunk16 / dst_word / constant blocks): all 65,536 patterns through 128 rows x 512 elements per layout, the three
  data sets, byte-equal to ``kv_quant_ref.quant_row``, canaries untouched, NaN count; and DECODE == PREFILL: the bytes ``write_row`` (any lane) and ``write_row_rm`` write for the same V / K elements are identical
  (the P3 prefix-cache invariant: a decode-written and a prefill-written row are the same bytes);
* the control is clean at -O0, -O2 and under UBSan;
* every quantizer / layout / assembly MUTANT of the header must be caught by the battery (the equivalent ones are listed and shown equivalent).
The device-side halves (the RISC-V code of the same header, the NoC protocol) are the instruction budget (``test_kv_quant_budget_no_device.py``) and the ttsim rungs (``tests/perf/qsa/sim_kvq_rungs.py``).
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "ttnn" / "fused" / "qsa_q4" / "kernels"
HEADER = KERNELS / "kv_quant.h"
DRIVER = HERE / "kv_quant_host_driver.cpp"
TABLE = kq.quant_codes(np.arange(65536, dtype=np.uint16))
NAN_PATTERN = TABLE == 0x7F  # exactly the 254 NaN inputs (the writer saturates every finite overflow to 0x7E)
ALL_LANES = tuple(
    range(32)
)  # the "mix" data set (every class of input) runs on EVERY lane (P2 M2 audit F3: a lane-9-only corruption survived the 6-lane battery) ...
EDGE_LANES = (0, 1, 15, 16, 17, 31)  # ... the other data sets on the edges of both face pairs


def compile_driver(include_dir: Path, out: Path, flags=("-O0",)) -> Path:
    gxx = shutil.which("g++")
    assert gxx, "g++ is required by the kv_quant header tests"
    cmd = [gxx, "-std=c++17", "-Wall", "-Werror", *flags, f"-I{include_dir}", str(DRIVER), "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"host compile failed: {r.stderr[:1500]}"
    return out


def run(binary: Path, *args, stdin: bytes | None = None) -> bytes:
    r = subprocess.run([str(binary), *args], input=stdin, capture_output=True)
    assert r.returncode == 0, f"driver {args} rc {r.returncode}: {r.stderr[:500]!r}"
    return r.stdout


def pack_tiles(row_bits: np.ndarray, lane: int, rng) -> bytes:
    """The 16 pack tiles of one decode step: tile t holds the lane's 32 elements ``row_bits[32 t : 32 t + 32]`` in its face layout (two 16-element halves at rows ``lane``); every other row of every tile is random junk (a writer that
    reads another lane's row, or another half, is wrong)."""
    tiles = rng.integers(0, 65536, size=(16, 1024), dtype=np.uint16)
    for t in range(16):
        for half in range(2):
            off = (((lane >> 4) << 1) + half) * 256 + (lane & 15) * 16
            tiles[t, off : off + 16] = row_bits[t * 32 + half * 16 : t * 32 + half * 16 + 16]
    return tiles.astype("<u2").tobytes()


def rm_rows(binary: Path, ks: bool, rows_bits: np.ndarray):
    """Run ``write_row_rm`` on ``rows_bits`` [N, 512] (bf16 bits, [V 256 | K 256]); returns (row bytes [N, row_bytes], nan counts [N])."""
    n = len(rows_bits)
    rb = kl.KvLayout("e4m3", ks).row_bytes
    out = np.frombuffer(run(binary, "rowsrm", str(int(ks)), str(n), stdin=rows_bits.astype("<u2").tobytes()), np.uint8)
    out = out.reshape(n, rb + 4)
    return out[:, :rb], out[:, rb:].copy().view("<u4")[:, 0]


def row_cases():
    """(name, v_bits, k_bits) data sets of one row: gaussian, a mix of every class (zeros, tiny, ties, overflow, inf, NaN of both signs), random bits."""
    rng = np.random.default_rng(7)
    g = lambda n: kq.f32_to_bf16_bits(rng.standard_normal(n).astype(np.float32))  # noqa: E731
    special = np.array(
        [
            0x0000,
            0x8000,
            0x3C80,
            0xBC80,
            0x3C7F,
            0x3C78,
            0x3C77,
            0x43E8,
            0x43E9,
            0xC3E8,
            0xC3E9,
            0x7F7F,
            0xFF7F,
            0x7F80,
            0xFF80,
            0x7FC0,
            0xFFC1,
            0x7F81,
            0x3F80,
            0xBF80,
            0x0001,
            0x8001,
        ]
        + [0x3D00 + i for i in range(10)],
        dtype=np.uint16,
    )
    mix_v, mix_k = rng.integers(0, 65536, 256, dtype=np.uint16), rng.integers(0, 65536, 256, dtype=np.uint16)
    at = np.arange(0, 256, 8)[
        : len(special)
    ]  # the specials spread over the whole row (every tile, both halves, every byte position of a word)
    mix_v[at], mix_k[at + 3] = special[: len(at)], special[::-1][: len(at)]
    return [
        ("gauss", g(256), g(256)),
        ("mix", mix_v, mix_k),
        ("random_bits", rng.integers(0, 65536, 256, dtype=np.uint16), rng.integers(0, 65536, 256, dtype=np.uint16)),
    ]


def battery(binary: Path) -> list[str]:
    """Every check on one compiled header; returns the names of the failing ones (empty = the header equals the contract)."""
    failed = []
    # ------------------------------------------------------------------------------------------ exhaustive sweep
    rec = np.frombuffer(run(binary, "sweep"), dtype="<u4").reshape(4, 65536, 4)
    for pos in range(4):
        x0, x1, out, nan = (rec[pos, :, i].astype(np.int64) for i in range(4))
        ins = np.stack([x0 & 0xFFFF, x0 >> 16, x1 & 0xFFFF, x1 >> 16], axis=1)
        want = TABLE[ins]  # [65536, 4]
        got = np.stack([(out >> (8 * i)) & 0xFF for i in range(4)], axis=1)
        if not (got == want).all():
            failed.append(f"sweep_bytes_pos{pos}")
        if not (ins[:, pos] == np.arange(65536)).all():
            failed.append(f"sweep_driver_pos{pos}")  # the driver itself (never a header mutant)
        if not (nan == NAN_PATTERN[ins].sum(axis=1)).all():
            failed.append(f"sweep_nan_count_pos{pos}")
    # ------------------------------------------------------------------------------------------ row assembly
    rb = np.frombuffer(run(binary, "bytes"), dtype="<u4")
    if tuple(rb) != (kl.KvLayout("e4m3", False).row_bytes, kl.KvLayout("e4m3", True).row_bytes):
        failed.append("row_bytes")
    rng = np.random.default_rng(11)
    for name, v, k in row_cases():
        for ks in (False, True):
            want = kq.quant_row(v, k, ks)
            for lane in ALL_LANES if name == "mix" else EDGE_LANES:
                out = run(binary, "row", str(int(ks)), str(lane), stdin=pack_tiles(np.concatenate([v, k]), lane, rng))
                pre, row, post, nan = (
                    out[:64],
                    out[64 : 64 + len(want)],
                    out[64 + len(want) : 64 + len(want) + 64],
                    out[-4:],
                )
                tag = f"{name}_{'ks' if ks else 'plain'}"
                if len(out) != 64 + len(want) + 64 + 4:
                    failed.append(f"row_len_{tag}")
                    continue
                if np.frombuffer(row, np.uint8).tolist() != want.tolist():
                    failed.append(f"row_bytes_{tag}_lane{lane}")
                if set(pre) != {0xA5} or set(post) != {0xA5}:
                    failed.append(f"row_canary_{tag}_lane{lane}")
                if int.from_bytes(nan, "little") != int((want == 0x7F).sum()):
                    failed.append(f"row_nan_count_{tag}_lane{lane}")
    # ------------------------------------------------------------------------------------------ PREFILL row assembly (write_row_rm) and decode == prefill
    every = np.arange(65536, dtype=np.uint16).reshape(128, 512)  # all 65,536 patterns, 128 rows of 512 elements
    for ks in (False, True):
        tag = "ks" if ks else "plain"
        try:
            got, nan = rm_rows(binary, ks, every)
        except AssertionError:  # rc != 0: a canary changed (write outside the row), a short read ...
            failed.append(f"rm_all_patterns_{tag}_driver")
            continue
        want = np.stack([kq.quant_row(r[:256], r[256:], ks) for r in every])
        if not (got == want).all():
            failed.append(f"rm_all_patterns_{tag}")
        if not (nan == (want == 0x7F).sum(axis=1)).all():
            failed.append(f"rm_all_patterns_nan_{tag}")
        for name, v, k in row_cases():
            try:
                got, nan = rm_rows(binary, ks, np.concatenate([v, k])[None, :])
            except AssertionError:
                failed.append(f"rm_{name}_{tag}_driver")
                continue
            want = kq.quant_row(v, k, ks)
            if got[0].tolist() != want.tolist():
                failed.append(f"rm_bytes_{name}_{tag}")
            if int(nan[0]) != int((want == 0x7F).sum()):
                failed.append(f"rm_nan_count_{name}_{tag}")
            # decode == prefill: the same elements through the tile assembly (any lane) and the row-major assembly
            for lane in EDGE_LANES:
                dec = run(binary, "row", str(int(ks)), str(lane), stdin=pack_tiles(np.concatenate([v, k]), lane, rng))
                if dec[64 : 64 + len(want)] != got[0].tobytes():
                    failed.append(f"decode_differs_from_prefill_{name}_{tag}_lane{lane}")
    return sorted(set(failed))


# --------------------------------------------------------------------------------------------------------------------------------------- mutants
# (name, old, new): ``old`` must occur exactly once in kv_quant.h; the battery must report at least one failing check on the mutated header.
RNE = "((d + 135 + ((d >> 4) & 1)) >> 4)"
MUTANTS = [
    # quantizer
    ("truncate", RNE, "((d + 128) >> 4)"),
    ("ties_away", RNE, "((d + 136) >> 4)"),
    ("ties_toward_zero", RNE, "((d + 135) >> 4)"),
    ("even_rule_without_sticky", RNE, "((d + 128 + (((d >> 3) & (d >> 4) & 1) << 3)) >> 4)"),
    ("carry_lost", RNE, "((((d + 128) >> 4) & ~7u) | (((d + 135 + ((d >> 4) & 1)) >> 4) & 7u))"),
    ("no_saturation", "constexpr uint32_t SAT_FROM = 0x43E9;", "constexpr uint32_t SAT_FROM = 0x7F80;"),
    ("saturate_late_by_one", "constexpr uint32_t SAT_FROM = 0x43E9;", "constexpr uint32_t SAT_FROM = 0x43EA;"),
    ("saturate_early", "constexpr uint32_t SAT_FROM = 0x43E9;", "constexpr uint32_t SAT_FROM = 0x4300;"),
    ("saturate_to_nan_code", "(sgn | MAX_CODE);  // flush", "(sgn | NAN_CODE);  // flush"),
    ("saturate_drops_sign", "(sgn | MAX_CODE);  // flush", "MAX_CODE;  // flush"),
    (
        "flush_boundary_off_by_one",
        "constexpr uint32_t FLUSH_BELOW = 0x3C80;",
        "constexpr uint32_t FLUSH_BELOW = 0x3C81;",
    ),
    (
        "flush_after_rounding",
        "return a < FLUSH_BELOW ? sgn :",
        "return a < FLUSH_BELOW ? (a >= 0x3C78 ? (sgn | 8) : sgn) :",
    ),
    ("zero_loses_sign", "return a < FLUSH_BELOW ? sgn :", "return a < FLUSH_BELOW ? 0 :"),
    ("inf_becomes_nan", "if (a > 0x7F80) {", "if (a >= 0x7F80) {"),
    ("nan_keeps_sign", "            return NAN_CODE;", "            return sgn | NAN_CODE;"),
    ("nan_as_max", "            return NAN_CODE;", "            return MAX_CODE;"),
    ("nan_not_counted", "            ++nan;\n", ""),
    ("nan_counted_twice", "            ++nan;\n", "            nan += 2;\n"),
    ("sign_from_wrong_bit", "e4m3((x0 >> 8) & 0x80, x0 & 0x7FFF, nan)", "e4m3((x0 >> 9) & 0x80, x0 & 0x7FFF, nan)"),
    (
        "magnitude_mask_14_bits",
        "e4m3((x1 >> 24) & 0x80, (x1 >> 16) & 0x7FFF, nan)",
        "e4m3((x1 >> 24) & 0x80, (x1 >> 16) & 0x3FFF, nan)",
    ),
    # word packing
    ("bytes_reversed", "c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)", "c3 | (c2 << 8) | (c1 << 16) | (c0 << 24)"),
    (
        "halves_swapped_in_word",
        "e4m3((x0 >> 8) & 0x80, x0 & 0x7FFF, nan);\n    const uint32_t c1 = e4m3((x0 >> 24) & 0x80, (x0 >> 16) & 0x7FFF, nan)",
        "e4m3((x0 >> 24) & 0x80, (x0 >> 16) & 0x7FFF, nan);\n    const uint32_t c1 = e4m3((x0 >> 8) & 0x80, x0 & 0x7FFF, nan)",
    ),
    (
        "words_swapped",
        "d[2] = word4(s[4], s[5], nan);\n    d[3] = word4(s[6], s[7], nan);",
        "d[2] = word4(s[6], s[7], nan);\n    d[3] = word4(s[4], s[5], nan);",
    ),
    # layout / assembly
    ("ones_byte_3F", "ONES_CODE = 0x38;", "ONES_CODE = 0x3F;"),
    ("ones_skipped", "            row[HD / 4 + k] = ONES_CODE * 0x01010101u;  // bytes 256..287, after V\n", ""),
    ("pad_skipped", "            row[(2 * HD + ONES_BYTES) / 4 + k] = 0;     // bytes 544..575, after K\n", ""),
    ("pad_not_zero", "row[(2 * HD + ONES_BYTES) / 4 + k] = 0;", "row[(2 * HD + ONES_BYTES) / 4 + k] = 1;"),
    ("ones_misplaced", "row[HD / 4 + k] = ONES_CODE", "row[HD / 4 + 8 + k] = ONES_CODE"),
    ("k_overwrites_ones", "((KS && t >= HEAD_TILES) ? ONES_WORDS : 0)", "0"),
    (
        "k_shifted_by_pad",
        "((KS && t >= HEAD_TILES) ? ONES_WORDS : 0)",
        "((KS && t >= HEAD_TILES) ? ONES_WORDS + PAD_WORDS : 0)",
    ),
    ("face_pair_ignored", "(((row >> 4) << 1) + half) * FACE_BYTES", "((0 << 1) + half) * FACE_BYTES"),
    ("half_swapped_in_source", "chunk_offset(lane, half)", "chunk_offset(lane, 1 - half)"),
    # lane-specific corruption (audit F3): one lane of the 32 reads another lane's row
    ("lane9_reads_lane8", "chunk_offset(lane, half)", "chunk_offset(lane == 9 ? 8 : lane, half)"),
    ("lane26_reads_lane10", "chunk_offset(lane, half)", "chunk_offset(lane == 26 ? 10 : lane, half)"),
    ("half_swapped_in_row", "(t * 2 + half) * 4 +", "(t * 2 + 1 - half) * 4 +"),
    ("v_k_swapped", "(t * 2 + half) * 4 +", "((t ^ 8) * 2 + half) * 4 +"),
    ("tile_stride_1024", "pack + (t * TILE_BYTES +", "pack + (t * 1024 +"),
    ("lane_row_stride_16", "(row & 15) * HALF_ROW_BYTES", "(row & 15) * 16"),
    ("row_bytes_ks_544", "2 * HD + ONES_BYTES + PAD_BYTES", "2 * HD + ONES_BYTES"),
    # prefill (row-major) assembly, M3-1
    ("rm_chunk_stride_16", "chunk16(src + c * 8,", "chunk16(src + c * 16,"),
    ("rm_source_off_by_one_word", "chunk16(src + c * 8,", "chunk16(src + c * 8 + 1,"),
    ("rm_key_read_from_value", "chunk16(src + c * 8,", "chunk16(src + (c & 15) * 8,"),
    ("rm_k_before_v", "dst_word<KS>(c >> 1, c & 1)", "dst_word<KS>((c >> 1) ^ 8, c & 1)"),
    ("rm_halves_swapped", "dst_word<KS>(c >> 1, c & 1)", "dst_word<KS>(c >> 1, 1 - (c & 1))"),
    (
        "rm_last_chunk_dropped",
        "for (uint32_t c = 0; c < 2 * PACK_TILES; ++c) {",
        "for (uint32_t c = 0; c < 2 * PACK_TILES - 1; ++c) {",
    ),
    ("rm_const_blocks_skipped", "    write_const_blocks<KS>(row);\n    for (uint32_t c", "    for (uint32_t c"),
    ("decode_const_blocks_skipped", "    write_const_blocks<KS>(row);\n    for (uint32_t t", "    for (uint32_t t"),
    (
        "writes_past_the_row",
        "            row[(2 * HD + ONES_BYTES) / 4 + k] = 0;",
        "            row[(2 * HD + ONES_BYTES) / 4 + k] = 0;\n            row[(2 * HD + ONES_BYTES) / 4 + 8 + k] = 0;",
    ),
]
# magnitudes 0x43E0..0x43E8 round to code 0x7E = what the saturate branch writes, so an earlier / one-lower saturate boundary inside the tie region is not observable: equivalent mutants, listed so nobody pins them.
EQUIVALENT = [
    ("saturate_from_the_tie", "constexpr uint32_t SAT_FROM = 0x43E9;", "constexpr uint32_t SAT_FROM = 0x43E8;"),
    ("saturate_a_little_early", "constexpr uint32_t SAT_FROM = 0x43E9;", "constexpr uint32_t SAT_FROM = 0x43E0;"),
]


def mutated(tmp_path: Path, old: str, new: str, name: str) -> Path:
    text = HEADER.read_text()
    assert (
        text.count(old) == 1
    ), f"mutant {name}: anchor found {text.count(old)} times in kv_quant.h (the header changed: update the mutant)"
    d = tmp_path / name
    d.mkdir()
    (d / "kv_quant.h").write_text(text.replace(old, new))
    return d


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    d = tmp_path_factory.mktemp("kvq_control")
    return compile_driver(KERNELS, d / "control_o0", ("-O0",))


def test_control_equals_the_contract_o0(control):
    assert battery(control) == []


def test_control_equals_the_contract_o2(tmp_path):
    assert battery(compile_driver(KERNELS, tmp_path / "o2", ("-O2",))) == []


def test_control_is_free_of_undefined_behaviour(tmp_path):
    b = compile_driver(KERNELS, tmp_path / "ubsan", ("-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all"))
    assert battery(b) == []  # a shift by >= 32, a signed overflow or a misaligned access aborts the driver (rc != 0)


def test_the_table_is_what_the_battery_compares_against():
    import hashlib

    assert (
        hashlib.sha256(TABLE.tobytes()).hexdigest()
        == "257d2dcf8ae14f0d906f9be09f775ec548b662b1f8f45d9981276e2842da1acf"
    )
    assert int(NAN_PATTERN.sum()) == 254


@pytest.mark.parametrize("name,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught(tmp_path, name, old, new):
    try:
        binary = compile_driver(mutated(tmp_path, old, new, name), tmp_path / f"{name}_bin", ("-O0",))
    except AssertionError as e:
        if "host compile failed" in str(e):
            pytest.fail(f"mutant {name} does not compile (a mutant must be a plausible compilable bug): {e}")
        raise
    assert battery(binary), f"mutant {name} SURVIVED the battery"


@pytest.mark.parametrize("name,old,new", EQUIVALENT, ids=[m[0] for m in EQUIVALENT])
def test_equivalent_mutant_is_not_observable(tmp_path, name, old, new):
    assert battery(compile_driver(mutated(tmp_path, old, new, name), tmp_path / f"{name}_bin", ("-O0",))) == []


# --------------------------------------------------------------------------------------------------------------------------------------- source
def test_the_header_is_stdlib_only_and_has_no_float_or_typecast():
    text = HEADER.read_text()
    code = "\n".join(line.split("//")[0] for line in text.splitlines())
    includes = re.findall(r"#include\s*[<\"]([^>\"]+)[>\"]", code)
    assert includes == ["cstdint"], includes
    for banned in ("float", "double", "typecast", "ttnn", "std::", "bfloat", "union"):
        assert banned not in code, f"{banned!r} in the quantizer: it is integer-only and host-compilable"


def test_the_header_constants_are_the_contract_constants():
    text = HEADER.read_text()
    val = lambda n: int(re.search(rf"\b{n}\s*=\s*(0x[0-9A-Fa-f]+|\d+)", text).group(1), 0)  # noqa: E731
    assert (val("NAN_CODE"), val("MAX_CODE"), val("ONES_CODE")) == (kq.NAN_CODE, kq.MAX_CODE, kq.ONES_CODE)
    lay = kl.KvLayout("e4m3", True)
    assert (val("HD"), val("ONES_BYTES"), val("PAD_BYTES")) == (kl.HD, lay.ones_cols, lay.pad_cols)
    assert (val("TILE_BYTES"), val("FACE_BYTES"), val("HALF_ROW_BYTES")) == (
        2048,
        512,
        32,
    )  # tile_rows.h (the kernel static_asserts it)
    assert (val("PACK_TILES"), val("HEAD_TILES")) == (16, 8)
