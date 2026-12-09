# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the instruction-budget static gate of the F1 quantizer (P2 M2; b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s7 (a) / (c): <= 16 instructions per element of the quantizer loop, W1 <= 75 us per decode step for B = 16).  No device, no simulator.

``kv_quant.h``'s row assembly is compiled for the Blackhole RISC-V cores with the sfpi toolchain (``riscv-tt-elf-g++ -mcpu=tt-bh``, the kernel build's flags) at the opt level ``kv_row_stage`` passes to the kernel build, and the assembly is
EXECUTED by ``tests/rv32_count.py`` on concrete pack tiles: the count is the dynamic instruction count of the real compiler output (loads, stores, loop control and prologue included) per element of the 512-element row, and the same run is a
functional check of the compiled code (byte-equal to ``kv_quant_ref.quant_row``, NaN count equal).

* the gate: typical data (gaussian K / V) <= 16 instructions per element, plain and K-split; the worst case (every element in the rare branch) is reported and bounded;
* W1 per decode step: 11 layers x the row's instructions / 1.35 GHz at CPI 1.0 <= 75 us, and the CPI headroom is printed (the gate is a plan figure, the silicon A/B is <= +0.1 ms per step);
* the gate is a gate: a -O0 build, a quantizer that is not inlined (a call per element) and a -O0 build fail it, the build-default -Os level is only reported; a truncating header run through the same compiled-code check is caught by the byte comparison.
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests import rv32_count as rc
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "ttnn" / "fused" / "qsa_q4" / "kernels"
PROBE = HERE / "kv_quant_budget_probe.cpp"
PACK, ROW = 0x10000, 0x40000  # L1 addresses of the pack tiles / the row in the interpreter's memory
GATE_INSTR_PER_ELEM = 16  # spec v2 s7 (a)
GATE_STEP_US, LAYERS, GHZ = (
    75.0,
    11,
    1.35,
)  # spec v2 s7 (c): 11 layers (10 QSA + the MTP draft), one core per lane in parallel, AICLK 1.35 GHz


def pack_memory(bits: np.ndarray, lane: int) -> dict:
    """The 16 pack tiles (bf16, 32x32 face layout) with the lane row ``bits`` (512 patterns) at its face position; every other row junk; as the interpreter's byte memory."""
    rng = np.random.default_rng(3)
    tiles = rng.integers(0, 65536, size=(16, 1024), dtype=np.uint16)
    rows = bits.reshape(16, 32)
    for t in range(16):
        for half in range(2):
            off = (((lane >> 4) << 1) + half) * 256 + (lane & 15) * 16
            tiles[t, off : off + 16] = rows[t, half * 16 : half * 16 + 16]
    return {PACK + i: b for i, b in enumerate(tiles.astype("<u2").tobytes())}


SRC = 0x10000  # the row-major source row of the prefill assembly


def run_probe_rm(asm: str, ks: bool, bits: np.ndarray):
    """``write_row_rm`` (the prefill assembly, M3-1) compiled and executed: the source = 512 bf16 [V | K] row-major."""
    prog = rc.Program(asm, "row_rm_ks" if ks else "row_rm_plain")
    mem = {SRC + i: b for i, b in enumerate(bits.astype("<u2").tobytes())}
    nan, n = prog.run([SRC, ROW], mem)
    rb = 576 if ks else 512
    return np.array([mem.get(ROW + i, 0) for i in range(rb)], dtype=np.uint8), nan, n


def datasets():
    rng = np.random.default_rng(5)
    f32 = lambda x: kq.f32_to_bf16_bits(x.astype(np.float32))  # noqa: E731
    gauss = f32(rng.standard_normal(512))  # typical post-norm / post-rope K and V: 1.2 % below 2^-6, none above 464
    wide = f32(
        rng.standard_normal(512) * np.exp(rng.uniform(-6, 6, 512))
    )  # a wide dynamic range: ~25 % flush, ~3 % saturate
    tiny = f32(rng.standard_normal(512) * 1e-4)  # every element in the rare branch (flush): the worst case
    return {"gauss": gauss, "wide": wide, "tiny": tiny}


def run_probe(asm: str, ks: bool, bits: np.ndarray, lane: int):
    prog = rc.Program(asm, "row_ks" if ks else "row_plain")
    mem = pack_memory(bits, lane)
    nan, n = prog.run([PACK, ROW, lane], mem)
    rb = 576 if ks else 512
    got = np.array([mem.get(ROW + i, 0) for i in range(rb)], dtype=np.uint8)
    return got, nan, n


def asm_of(header_dir: Path, opt: str, extra=()):
    return rc.compile_asm(PROBE, [header_dir], opt, extra)


@pytest.fixture(scope="module")
def asm():
    return asm_of(KERNELS, qsa_q4.KV_ROW_WRITER_Q_OPT)


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
@pytest.mark.parametrize("name", ["gauss", "wide", "tiny"])
@pytest.mark.parametrize("lane", [0, 21])
def test_the_compiled_riscv_code_is_byte_exact(asm, ks, name, lane):
    bits = datasets()[name]
    got, nan, _ = run_probe(asm, ks, bits, lane)
    want = kq.quant_row(bits[:256], bits[256:], ks)
    assert got.tolist() == want.tolist()
    assert nan == int((want == 0x7F).sum())


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
@pytest.mark.parametrize("name", ["gauss", "wide", "tiny"])
def test_the_compiled_prefill_assembly_is_byte_exact_and_equals_the_decode_row(asm, ks, name):
    bits = datasets()[name]
    got, nan, _ = run_probe_rm(asm, ks, bits)
    want = kq.quant_row(bits[:256], bits[256:], ks)
    assert got.tolist() == want.tolist()
    assert nan == int((want == 0x7F).sum())
    dec, _, _ = run_probe(asm, ks, bits, 9)  # decode == prefill on the compiled RISC-V code too
    assert got.tolist() == dec.tolist()


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
def test_the_prefill_assembly_meets_the_same_instruction_gate(asm, ks):
    _, _, n = run_probe_rm(asm, ks, datasets()["gauss"])
    n_dec = run_probe(asm, ks, datasets()["gauss"], 5)[2]
    print(
        f"W2 {'K-split' if ks else 'plain'} row: {n} instructions ({n / 512:.2f} per element); the decode row {n_dec}"
    )
    assert n / 512 <= GATE_INSTR_PER_ELEM
    assert n <= n_dec  # no per-chunk face-offset arithmetic: never dearer than the decode row


def test_the_decode_probe_functions_are_unchanged_by_the_prefill_template():
    """M3-1 refactored the constant blocks into ``write_const_blocks``: the decode functions (row_plain / row_ks) must compile to the same instructions as in the audited M2 header (the instruction counts of the M2
    result: 7,532 plain / 7,641 K-split rows at -O2)."""
    asm = asm_of(KERNELS, qsa_q4.KV_ROW_WRITER_Q_OPT)
    got = {ks: run_probe(asm, ks, datasets()["gauss"], 5)[2] for ks in (False, True)}
    assert got == {False: 7532, True: 7641}, f"the decode row instruction counts moved: {got} (M2: 7532 / 7641)"


def test_the_kernel_build_level_is_the_gate_level():
    assert qsa_q4.KV_ROW_WRITER_Q_OPT == "O2"


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
def test_gate_a_instructions_per_element(asm, ks):
    _, _, n = run_probe(asm, ks, datasets()["gauss"], 5)
    assert (
        n / 512 <= GATE_INSTR_PER_ELEM
    ), f"{n / 512:.2f} instructions per element on typical data (gate {GATE_INSTR_PER_ELEM})"


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
def test_gate_a_worst_case_is_bounded(asm, ks):
    """Every element in the rare branch (all flushed): reported, and bounded so the branch can not silently become the common cost."""
    _, _, n = run_probe(asm, ks, datasets()["tiny"], 5)
    assert n / 512 <= 18, f"worst case {n / 512:.2f} instructions per element"


@pytest.mark.parametrize("ks", [False, True], ids=["plain", "ksplit"])
def test_gate_c_w1_us_per_decode_step(asm, ks):
    _, _, n = run_probe(asm, ks, datasets()["gauss"], 5)
    us = LAYERS * n / (GHZ * 1e3)  # instructions at CPI 1.0, one core per lane, the 11 layers in sequence
    headroom = GATE_STEP_US / us
    # F4 (P2 M2 audit): this is INSTRUCTIONS / 1.35 GHz at CPI 1.0, not a time.  The same count takes 1.35 / 1.2 times as long at AICLK 1.2 GHz and 1.35 times as long at 1.0 GHz (about 70 us and 84 us at the gate's 62 us); 256 L1 loads per row (3.4 % of the instructions) are the CPI-sensitive part.
    # The real W1 time is a SILICON number (window gate G5); a miss there means "re-optimise W1", not "wrong bytes".
    print(
        f"W1 {'K-split' if ks else 'plain'}: {n} instructions per row, {us:.1f} us per step at CPI 1.0 and 1.35 GHz ({us * GHZ / 1.2:.1f} us at 1.2 GHz, {us * GHZ / 1.0:.1f} us at 1.0 GHz), CPI headroom {headroom:.2f}x (instruction count only; silicon G5 measures the time)"
    )
    assert us <= GATE_STEP_US
    assert (
        headroom >= 1.15
    )  # a real in-order core with L1 load-use stalls and taken branches does not retire one instruction per cycle


def test_the_default_os_build_is_reported(asm):
    """The data-movement default is -Os; the kernel asks for -O2 (``KV_ROW_WRITER_Q_OPT``).  Both measured, only the -O2 one is gated."""
    n_o2 = run_probe(asm, True, datasets()["gauss"], 5)[2] / 512
    n_os = run_probe(asm_of(KERNELS, "Os"), True, datasets()["gauss"], 5)[2] / 512
    print(f"K-split gauss: -O2 {n_o2:.2f}, -Os {n_os:.2f} instructions per element")
    assert n_o2 <= n_os + 1e-9  # -O2 never worse than the default level on this loop


# --------------------------------------------------------------------------------------------------------------------------------------- the gate is a gate
def header_variant(tmp_path: Path, name: str, old: str, new: str) -> Path:
    text = (KERNELS / "kv_quant.h").read_text()
    assert text.count(old) == 1, f"{name}: anchor not found exactly once"
    d = tmp_path / name
    d.mkdir()
    (d / "kv_quant.h").write_text(text.replace(old, new))
    return d


def test_gate_catches_a_quantizer_that_is_not_inlined(tmp_path):
    d = header_variant(tmp_path, "noinline", "KQ_INLINE uint32_t e4m3(", "__attribute__((noinline)) uint32_t e4m3(")
    got, _, n = run_probe(asm_of(d, qsa_q4.KV_ROW_WRITER_Q_OPT), True, datasets()["gauss"], 5)
    assert n / 512 > GATE_INSTR_PER_ELEM, f"a call per element costs {n / 512:.2f}: the gate would not notice"
    assert (
        got.tolist() == kq.quant_row(datasets()["gauss"][:256], datasets()["gauss"][256:], True).tolist()
    )  # still byte-exact: only the budget fails


def test_gate_catches_an_unoptimised_build():
    n = run_probe(asm_of(KERNELS, "O0"), True, datasets()["gauss"], 5)[2] / 512
    assert n > GATE_INSTR_PER_ELEM, f"-O0 costs {n:.2f}"


def test_compiled_code_check_catches_a_truncating_quantizer(tmp_path):
    d = header_variant(tmp_path, "truncate", "((d + 135 + ((d >> 4) & 1)) >> 4)", "((d + 128) >> 4)")
    bits = datasets()["gauss"]
    got, _, _ = run_probe(asm_of(d, qsa_q4.KV_ROW_WRITER_Q_OPT), False, bits, 5)
    assert got.tolist() != kq.quant_row(bits[:256], bits[256:], False).tolist()
