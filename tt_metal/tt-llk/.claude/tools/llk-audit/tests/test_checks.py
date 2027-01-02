# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Hermetic unit tests for the checker logic — no clang / no repo needed. Each test
builds a tiny synthetic fact base (the exact shape the C++ extractor emits) and
asserts the checker's behavior, including the ground-truth cases and the
false-positive fixes found during validation.

Run:  python3 tests/test_checks.py     (from the llk-audit dir; prints PASS/FAIL)
"""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llkaudit import hal as hal_mod
from llkaudit import registry
from llkaudit.checks.cb_sync import CbSync
from llkaudit.checks.cfg_word_overlap import CfgWordOverlap
from llkaudit.checks.hal_coverage import HalCoverage
from llkaudit.checks.mailbox_sync import MailboxSync
from llkaudit.checks.mmio_race import MmioRace
from llkaudit.checks.mop_replay import MopReplay
from llkaudit.checks.noc_atomic_exit import NocAtomicExit
from llkaudit.checks.noc_l1_invalidate import NocL1Invalidate
from llkaudit.checks.noc_read_barrier import NocReadBarrier
from llkaudit.checks.noc_sync import NocSync
from llkaudit.checks.reconfig_stall import ReconfigStall
from llkaudit.checks.semaphore_handshake import SemaphoreHandshake
from llkaudit.checks.srcreg_bank import SrcRegBank
from llkaudit.checks.tensix_risc_order import TensixRiscOrder
from llkaudit.cli import main as cli_main
from llkaudit.cli import scope_to_changed
from llkaudit.factbase import FactBase, ev_name


def fn(name, file, b, e):
    return {
        "family": "function",
        "name": name,
        "file": file,
        "off": b,
        "end_off": e,
        "line": b,
    }


def pw(file, off, producer, index, prov="call", func=""):
    return {
        "family": "pointer_write",
        "file": file,
        "off": off,
        "line": off,
        "function": func,
        "op": "=",
        "provenance_kind": prov,
        "producer": producer,
        "index_text": index,
    }


def macro(file, off, name, text, func=""):
    return {
        "family": "macro",
        "file": file,
        "off": off,
        "line": off,
        "function": func,
        "name": name,
        "text": text,
    }


def opcode_value(file, off, name, text, func=""):
    """A `TT_OP_*` word as the EXTRACTOR files it — its own family, never "macro".

    Building these as `macro` facts is what let the unattributed-word hint pass its
    tests while being dead on every real fact base; the family is the contract.
    """
    f = macro(file, off, name, text, func)
    f["family"] = registry.OPCODE_VALUE_FAMILY
    return f


def call(file, off, name, text=None, func="", arg0="", recv="", recv_type="", argc=-1):
    return {
        "family": "call",
        "file": file,
        "off": off,
        "line": off,
        "function": func,
        "name": name,
        "text": text or (name + "()"),
        "arg0": arg0,
        "recv": recv,
        "recv_type": recv_type,
        "argc": argc,
    }


CASES = []


def case(fn_):
    CASES.append(fn_)
    return fn_


@case
def test_mmio_locally_ordered_via_trisc_cfg():
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h"
    facts = [
        fn("_llk_unpack_A_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "upk0_reg", func="_llk_unpack_A_"),
        macro(
            F,
            120,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
            func="_llk_unpack_A_",
        ),
    ]
    fb = FactBase("wormhole", facts)
    out = MmioRace().run(fb)
    assert len(out) == 1 and out[0].hint == "LOCALLY_ORDERED", out
    assert "TTI_STALLWAIT" in out[0].evidence[0]


@case
def test_mmio_no_local_ordering():
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_common.h"
    facts = [
        fn("_llk_unpack_configure_addresses_", F, 300, 350),
        pw(
            F,
            313,
            "cfg",
            "THCON_SEC0_REG3_Base_address_ADDR32",
            prov="var",
            func="_llk_unpack_configure_addresses_",
        ),
    ]
    out = MmioRace().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_LOCAL_ORDERING", out


@case
def test_mmio_sync_regfile_only_orders_gpr():
    F = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    # a GPR (regfile) write followed by sync_regfile_write -> ordered
    facts = [
        fn("configure_unpack_AB", F, 800, 950),
        pw(F, 920, "get_regfile_pointer", "p_gpr::X", func="configure_unpack_AB"),
        call(F, 925, "sync_regfile_write", func="configure_unpack_AB"),
    ]
    out = MmioRace().run(FactBase("wormhole", facts))
    assert out[0].hint == "LOCALLY_ORDERED", out
    # but sync_regfile_write must NOT order a cfg (non-GPR) write
    facts2 = [
        fn("f", F, 800, 950),
        pw(F, 920, "get_cfg_pointer", "SOME_ADDR32", func="f"),
        call(F, 925, "sync_regfile_write", func="f"),
    ]
    out2 = MmioRace().run(FactBase("wormhole", facts2))
    assert out2[0].hint == "NO_LOCAL_ORDERING", out2


@case
def test_cfg_word_overlap_config_vs_threadconfig_not_aliased():
    # A Config write (cfg[] / here THCON via get_cfg_pointer) and a ThreadConfig
    # write (SETC16) at the SAME index are in different hardware arrays and must
    # NOT be reported as a shared word (BackendConfiguration.md).
    Fp = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    Fm = "tt_llk_wormhole_b0/llk_lib/llk_math_reduce.h"
    facts = [
        fn("set_packer_config", Fp, 400, 600),
        fn("mathfn", Fm, 40, 80),
        pw(
            Fp,
            493,
            "get_cfg_pointer",
            "THCON_SEC0_REG1_Row_start_section_size_ADDR32",
            func="set_packer_config",
        ),
        macro(
            Fm,
            53,
            "TTI_SETC16",
            "TTI_SETC16(FP16A_FORCE_Enable_ADDR32, x)",
            func="mathfn",
        ),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {
        "THCON_SEC0_REG1_Row_start_section_size_ADDR32": 56,
        "FP16A_FORCE_Enable_ADDR32": 56,
    }
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert (
        shared == []
    ), f"Config/ThreadConfig index-56 alias must not be flagged: {shared}"


@case
def test_cfg_word_overlap_setc16_does_not_contaminate_config_word():
    # The word-0 regression: an ALU field (Config, cfg_reg_rmw) shared by two
    # threads is a real finding; a SETC16 (ThreadConfig) write at the SAME index
    # must neither create a false pairing nor pollute the Config finding.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fm = "tt_llk_wormhole_b0/llk_lib/llk_math_common.h"
    Fc = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("u", Fu, 810, 830),
        fn("m", Fm, 50, 70),
        fn("c", Fc, 250, 300),
        call(
            Fu,
            820,
            "cfg_reg_rmw_tensix",
            "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32>",
            func="u",
        ),
        call(
            Fm,
            55,
            "cfg_reg_rmw_tensix",
            "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32>",
            func="m",
        ),
        macro(
            Fc,
            256,
            "TTI_SETC16",
            "TTI_SETC16(CFG_STATE_ID_StateID_ADDR32, x)",
            func="c",
        ),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {
        "ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32": 0,
        "CFG_STATE_ID_StateID_ADDR32": 0,
    }
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and shared[0].kind == "shared_word@CONFIG:0", shared
    assert all("CFG_STATE_ID" not in e for e in shared[0].evidence), shared[0].evidence


@case
def test_cfg_word_overlap_real_shared_word():
    # Two threads writing MAIN word 1 -> flagged.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fm = "tt_llk_wormhole_b0/llk_lib/llk_math_common.h"
    facts = [
        fn("cfgu", Fu, 840, 850),
        fn("cfgm", Fm, 50, 60),
        call(
            Fu,
            847,
            "cfg_reg_rmw_tensix",
            "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_ADDR32>",
            func="cfgu",
        ),
        call(
            Fm,
            52,
            "cfg_reg_rmw_tensix",
            "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_ADDR32>",
            func="cfgm",
        ),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"ALU_FORMAT_SPEC_REG0_SrcA_ADDR32": 1}
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and ":1" in shared[0].kind, shared


@case
def test_semaphore_excludes_wrapper_and_raii():
    Fk = "tt_llk_wormhole_b0/common/inc/ckernel.h"
    Fg = "tt_llk_wormhole_b0/common/inc/ckernel_mutex_guard.h"
    facts = [
        fn("t6_mutex_acquire", Fk, 320, 332),
        fn("T6MutexLockGuard", Fg, 15, 20),
        fn("~T6MutexLockGuard", Fg, 22, 26),
        call(Fk, 330, "t6_mutex_acquire", func="t6_mutex_acquire"),  # wrapper def
        call(Fg, 19, "t6_mutex_acquire", func="T6MutexLockGuard"),  # RAII ctor
        call(Fg, 24, "t6_mutex_release", func="~T6MutexLockGuard"),  # RAII dtor
        macro(Fk, 200, "TTI_SEMINIT", "TTI_SEMINIT(1,0,S)", func="init_fn"),
        fn("init_fn", Fk, 195, 205),
    ]
    out = SemaphoreHandshake().run(FactBase("wormhole", facts))
    assert out == [], f"wrapper-def/RAII must not be flagged: {[f.detail for f in out]}"


@case
def test_semaphore_real_imbalance_flagged():
    F = "tt_llk_wormhole_b0/llk_lib/llk_pack_common.h"
    facts = [
        fn("use", F, 200, 260),
        call(F, 210, "t6_mutex_acquire", func="use"),  # 1 acquire, 0 release
        macro(F, 205, "TTI_SEMINIT", "TTI_SEMINIT(1,0,S)", func="use"),
    ]
    out = SemaphoreHandshake().run(FactBase("wormhole", facts))
    assert any(f.hint == "MUTEX_IMBALANCE" for f in out), out


@case
def test_semaphore_mutex_release_path():
    # Exercise the mutex-balance RELEASE side: the per_fn["rel"] append + the balanced
    # equality + the release-only anchor fallback — none reached by the acquire-only
    # imbalance test above.
    F = "tt_llk_wormhole_b0/llk_lib/llk_pack_common.h"
    # balanced 1 acquire / 1 release in a normal (non-wrapper, non-RAII) fn -> NO finding
    # (this is the fail-without proof that releases are counted: if the release weren't
    # tallied, this would falsely flag 1-acquire-vs-0-release).
    balanced = [
        fn("use", F, 200, 260),
        call(F, 210, "t6_mutex_acquire", func="use"),
        call(F, 250, "t6_mutex_release", func="use"),
    ]
    assert SemaphoreHandshake().run(FactBase("wormhole", balanced)) == []
    # release-heavy imbalance (0 acquire / 1 release) -> MUTEX_IMBALANCE anchored on the
    # release (the `d["acq"] or d["rel"]` fallback).
    rel_heavy = [
        fn("use", F, 200, 260),
        call(F, 250, "t6_mutex_release", func="use"),
    ]
    out = SemaphoreHandshake().run(FactBase("wormhole", rel_heavy))
    assert len(out) == 1 and out[0].hint == "MUTEX_IMBALANCE", out
    assert "0 acquire vs 1 release" in out[0].detail, out[0].detail


@case
def test_reconfig_setdmareg_not_the_write_and_latched_allowlist():
    # program_packer_destination: SETDMAREG (GPR) first, then latched L1_Dest_addr
    # REG2FLOP -> must NOT be flagged.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("program_packer_destination", F, 860, 885),
        macro(
            F,
            866,
            "TT_SETDMAREG",
            "TT_SETDMAREG(0, x, 0, OUTPUT_ADDR)",
            func="program_packer_destination",
        ),
        macro(
            F,
            877,
            "TTI_REG2FLOP",
            "TTI_REG2FLOP(1,0,0,0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, OUTPUT_ADDR)",
            func="program_packer_destination",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert (
        out == []
    ), f"latched L1_Dest_addr must not be flagged: {[f.detail for f in out]}"


@case
def test_reconfig_no_unit_drain_flagged():
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("set_packer_strides", F, 400, 440),
        macro(
            F,
            418,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP0, WRCFG_32b, PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32)",
            func="set_packer_strides",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_UNIT_DRAIN", out


@case
def test_reconfig_pointer_write_cfg_flagged():
    # The reconfig write may be a raw cfg[]= pointer_write (get_cfg_pointer -> cfg32),
    # not only a TTI_WRCFG macro or a cfg_rmw call. Exercises reconfig_stall's
    # pointer_write branch (is_cfg_write -> classify_write in CFG_WRITE_KINDS). No
    # preceding drain -> NO_UNIT_DRAIN.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("set_packer_strides", F, 400, 440),
        pw(
            F,
            418,
            "get_cfg_pointer",
            "PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32",
            func="set_packer_strides",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_UNIT_DRAIN", out
    # positive control: a preceding unit-draining STALLWAIT clears the SAME
    # pointer_write (it is a genuine sampled-config write, so the drain is honored).
    facts.insert(
        1,
        macro(
            F,
            410,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK)",
            func="set_packer_strides",
        ),
    )
    assert ReconfigStall().run(FactBase("wormhole", facts)) == []


@case
def test_classify_write_cast_region_by_purpose():
    # A reinterpret_cast<volatile T*>(SOME_BASE) is classified by the MMIO REGION it
    # targets, grounded in the ISA + address map (purposes are arch-invariant):
    #   config register file  -> mmio_ptr   (TENSIX_CFG / *_MOP_CFG / RISCV_TDMA_REG_*
    #                                         — the last is Mover config, ISA TDMA-RISC.md)
    #   GPR register file      -> regfile_gpr (REGFILE_BASE)
    #   instruction-issue FIFO (INSTRN_BUF, ISA PushTensixInstruction.md) and sync FIFO
    #     (PC_BUF, ISA PCBufs.md) are MMIO but NOT config -> recalled as neither, even
    #     though they contain the bare "base" hint (the regression this locks: a naive
    #     "base" match wrongly flagged the FIFOs as config writes).
    def cls(base):
        return registry.classify_write(
            {
                "provenance_kind": "cast",
                "producer": f"(volatile std::uint32_t*){base}",
                "index_text": "0",
            }
        )[0]

    assert cls("TENSIX_CFG_BASE") == "mmio_ptr"
    assert cls("TENSIX_MOP_CFG_BASE") == "mmio_ptr"
    # TDMA-RISC Mover config must stay recalled (dropping it was a cap-reduction).
    assert cls("RISCV_TDMA_REG_XMOV_L1_BASE_ADDR") == "mmio_ptr"
    assert cls("REGFILE_BASE") == "regfile_gpr"
    # The two non-config FIFOs — excluded despite the "base" substring.
    assert cls("INSTRN_BUF_BASE") is None
    assert cls("PC_BUF_BASE") is None
    # A non-volatile cast is not a hardware register write at all.
    assert (
        registry.classify_write(
            {
                "provenance_kind": "cast",
                "producer": "(std::uint32_t*)TENSIX_CFG_BASE",
                "index_text": "0",
            }
        )[0]
        is None
    )


# --- Copilot review regressions -------------------------------------------


@case
def test_reconfig_stallwait_wait_operand_only():
    # #3: STALLWAIT(STALL_UNPACK, TRISC_CFG) — the UNPACK is the stall_res (1st
    # operand), the wait_res is TRISC_CFG. It must NOT count as a unit drain.
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_reconfig.h"
    facts = [
        fn("_llk_unpack_reconfig_data_format_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
            func="_llk_unpack_reconfig_data_format_",
        ),
        macro(
            F,
            120,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP, WRCFG_32b, SOME_ADDR32)",
            func="_llk_unpack_reconfig_data_format_",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "THCON_ONLY", out
    # positive control: a real unit drain in the wait_res -> not flagged
    facts[1] = macro(
        F,
        110,
        "TTI_STALLWAIT",
        "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)",
        func="_llk_unpack_reconfig_data_format_",
    )
    assert ReconfigStall().run(FactBase("wormhole", facts)) == []


@case
def test_mmio_cfgshiftmask_is_a_consumer():
    # CFGSHIFTMASK is a config-RMW that READS the target cfg word + SCRATCH_SEC
    # (BlackholeA0/.../CFGSHIFTMASK.md), so a RISC MMIO write it later consumes is raced —
    # a TRISC_CFG guard placed AFTER the CFGSHIFTMASK cannot un-race it. mmio-race must
    # treat CFGSHIFTMASK as a consumer (scoped) even though it stays classified ordered_write.
    from llkaudit import registry

    # INVARIANT: the shared classification must NOT change (cfg-word + reconfig rely on it).
    assert registry.classify_macro("TTI_CFGSHIFTMASK") == "ordered_write"
    assert "CFGSHIFTMASK" in registry.RECONFIG_WRITE_MACRO_SUBSTR

    F = "tt_llk_blackhole/llk_lib/llk_pack_untilize.h"
    # write -> CFGSHIFTMASK (consumes) -> TRISC_CFG guard: guard is too late -> unordered.
    raced = [
        fn("_llk_pack_cfg_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "SCRATCH_SEC0_val", func="_llk_pack_cfg_"),
        macro(
            F,
            120,
            "TTI_CFGSHIFTMASK",
            "TTI_CFGSHIFTMASK(SCRATCH_SEC0_val, ...)",
            func="_llk_pack_cfg_",
        ),
        macro(
            F,
            130,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
            func="_llk_pack_cfg_",
        ),
    ]
    out = MmioRace().run(FactBase("blackhole", raced))
    assert len(out) == 1 and out[0].hint == "NO_LOCAL_ORDERING", out
    # control: guard BEFORE the CFGSHIFTMASK consumer -> the write IS ordered.
    ordered = [
        fn("_llk_pack_cfg_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "SCRATCH_SEC0_val", func="_llk_pack_cfg_"),
        macro(
            F,
            120,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
            func="_llk_pack_cfg_",
        ),
        macro(
            F,
            130,
            "TTI_CFGSHIFTMASK",
            "TTI_CFGSHIFTMASK(SCRATCH_SEC0_val, ...)",
            func="_llk_pack_cfg_",
        ),
    ]
    assert MmioRace().run(FactBase("blackhole", ordered))[0].hint == "LOCALLY_ORDERED"


@case
def test_mmio_guard_after_consumer_is_not_ordering():
    # #4: write, then a consumer, then a TRISC_CFG stall. The stall follows the
    # consumer, so it cannot order that consumer -> NO_LOCAL_ORDERING.
    F = "tt_llk_blackhole/llk_lib/experimental/llk_unpack_A_topk_xl_copy.h"
    facts = [
        fn("_llk_unpack_A_topk_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "SOME_ADDR32", func="_llk_unpack_A_topk_"),
        macro(
            F,
            120,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, x)",
            func="_llk_unpack_A_topk_",
        ),
        macro(
            F,
            130,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
            func="_llk_unpack_A_topk_",
        ),
    ]
    out = MmioRace().run(FactBase("blackhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_LOCAL_ORDERING", out
    # control: guard BEFORE the consumer -> ordered (reassign both slots)
    facts[2] = macro(
        F,
        120,
        "TTI_STALLWAIT",
        "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)",
        func="_llk_unpack_A_topk_",
    )
    facts[3] = macro(
        F, 130, "TTI_UNPACR_NOP", "TTI_UNPACR_NOP(SrcA, x)", func="_llk_unpack_A_topk_"
    )
    assert MmioRace().run(FactBase("blackhole", facts))[0].hint == "LOCALLY_ORDERED"


@case
def test_cfg_word_overlap_includes_cfg_rmw_calls():
    # #5: cfg_rmw / cfg_rmw_gpr must enter the shared-word map.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fp = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("u", Fu, 10, 20),
        fn("p", Fp, 30, 40),
        call(Fu, 12, "cfg_rmw", func="u", arg0="SHARED_FIELD_RMW"),
        call(Fp, 32, "cfg_rmw_gpr", func="p", arg0="SHARED_FIELD_RMW"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"SHARED_FIELD_ADDR32": 7}  # _RMW alias -> _ADDR32
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and ":7" in shared[0].kind, shared


@case
def test_cfg_word_overlap_cfg_rmw_runtime_arg_is_unresolved():
    # #5b: cfg_rmw with a runtime address variable -> surfaced as UNRESOLVED.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [fn("f", F, 10, 20), call(F, 12, "cfg_rmw", func="f", arg0="cfg_addr32")]
    out = CfgWordOverlap().run(FactBase("wormhole", facts))
    assert any(f.hint == "UNRESOLVED" for f in out), out


@case
def test_cfg_word_overlap_unresolved_ordered_write():
    # #6: an ordered-write macro whose ADDR32 isn't in cfg_defines -> UNRESOLVED
    # (not silently dropped).
    F = "tt_llk_wormhole_b0/llk_lib/llk_math_common.h"
    facts = [
        fn("m", F, 10, 20),
        macro(F, 12, "TTI_SETC16", "TTI_SETC16(NEWLY_ADDED_FIELD_ADDR32, x)", func="m"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {}  # field not defined -> drift
    out = CfgWordOverlap().run(fb)
    assert any(
        f.hint == "UNRESOLVED" and "NEWLY_ADDED_FIELD" in f.detail for f in out
    ), out


@case
def test_semaphore_wait_without_init_per_identity():
    # #2: a concrete wait on SEM_X with only a concrete init of SEM_Y (no generic
    # init) -> flagged; matching init -> not flagged; generic init -> wildcard.
    F = "tt_llk_wormhole_b0/common/inc/cmath_common.h"

    def base(waited, inited, generic=False):
        f = [fn("use", F, 100, 200), fn("init_fn", F, 50, 80)]
        f.append(
            call(
                F,
                110,
                "t6_semaphore_wait_on_zero",
                func="use",
                arg0=f"semaphore::{waited}",
            )
        )
        if generic:
            f.append(
                macro(
                    F,
                    60,
                    "TTI_SEMINIT",
                    "TTI_SEMINIT(max_value, 0, semaphore::t6_sem(index))",
                    func="init_fn",
                )
            )
        else:
            f.append(
                macro(
                    F,
                    60,
                    "TTI_SEMINIT",
                    f"TTI_SEMINIT(1, 0, p_stall::{inited})",
                    func="init_fn",
                )
            )
        return FactBase("wormhole", f)

    # mismatched concrete init, no generic -> flagged, higher confidence (no tag)
    out = SemaphoreHandshake().run(base("FPU_SFPU", "SEMAPHORE_1"))
    ww = [f for f in out if f.hint == "WAIT_WITHOUT_INIT"]
    assert len(ww) == 1 and ww[0].safety == "", ww
    # matching concrete init -> not flagged
    out = SemaphoreHandshake().run(base("SEMAPHORE_1", "SEMAPHORE_1"))
    assert not any(f.hint == "WAIT_WITHOUT_INIT" for f in out), out
    # generic (parameterized) init present -> EMITTED as LOW_CONFIDENCE, not
    # globally suppressed (the generic t6_sem(index) init may cover it, but a
    # recall augmentor must not drop the candidate).
    out = SemaphoreHandshake().run(base("FPU_SFPU", "SEMAPHORE_1", generic=True))
    ww = [f for f in out if f.hint == "WAIT_WITHOUT_INIT"]
    assert len(ww) == 1 and ww[0].safety == "LOW_CONFIDENCE", ww


@case
def test_reconfig_pack_not_drained_by_unpack_condition():
    # 'PACK' is a substring of 'UNPACK'. A PACK-thread reconfig whose STALLWAIT
    # condition drains only the UNPACKER must NOT be treated as PACK-drained.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("set_packer_config", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)",
            func="set_packer_config",
        ),
        macro(
            F,
            120,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP, WRCFG_32b, SOME_ADDR32)",
            func="set_packer_config",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "THCON_ONLY", out  # NOT silently drained
    # a genuine PACK drain in the condition -> not flagged
    facts[1] = macro(
        F,
        110,
        "TTI_STALLWAIT",
        "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK)",
        func="set_packer_config",
    )
    assert ReconfigStall().run(FactBase("wormhole", facts)) == []


@case
def test_reconfig_latched_skip_covers_cfg_rmw_arg0_form():
    # The latched-register skip (L1_Dest_addr) fires for the template TEXT form
    # cfg_reg_rmw_tensix<L1_Dest_addr_RMW> via `text`; it must ALSO fire for the
    # cfg_rmw/cfg_rmw_gpr CALL form, which carries the field in ARG0 (Quasar idiom) —
    # else a latched-addr reconfig write is a spurious THCON_ONLY/NO_UNIT_DRAIN FP.
    F = "tt_llk_quasar/common/inc/cpack_common.h"  # PACK-thread reconfig fn
    latched = [
        fn("_llk_pack_reconfig_data_format_", F, 100, 200),
        call(
            F,
            120,
            "cfg_rmw_gpr",
            func="_llk_pack_reconfig_data_format_",
            arg0="THCON_SEC0_REG1_L1_Dest_addr",
        ),
    ]
    assert ReconfigStall().run(FactBase("quasar", latched)) == []  # latched -> skipped
    # boundary: a genuinely SAMPLED field via the SAME arg0 form is STILL flagged.
    sampled = [
        fn("_llk_pack_reconfig_data_format_", F, 100, 200),
        call(
            F,
            120,
            "cfg_rmw_gpr",
            func="_llk_pack_reconfig_data_format_",
            arg0="THCON_SEC0_REG5_Pack_fp32",
        ),
    ]
    out = ReconfigStall().run(FactBase("quasar", sampled))
    assert len(out) == 1 and out[0].hint == "NO_UNIT_DRAIN", out


@case
def test_reconfig_math_thcon_only_lists_sfpu1_alias():
    # The THCON_ONLY "needs one of ..." hint for a MATH reconfig must list the full
    # MATH drain vocabulary, including the Quasar SFPU alias SFPU1 — the drain
    # DECISION already accepts it (MATH_SFPU_TOKENS), so the advisory list must not
    # under-report it (DRAIN_UNIT_TOKENS["MATH"] is a coarser display tuple).
    F = "tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_datacopy.h"
    facts = [
        fn("reconfig_data_format", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK)",  # drains neither MATH engine
            func="reconfig_data_format",
        ),
        macro(
            F,
            120,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP, WRCFG_32b, SOME_ADDR32)",
            func="reconfig_data_format",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "THCON_ONLY", out
    assert "SFPU1" in out[0].detail, out[0].detail


@case
def test_reconfig_drain_tokens_cover_all_packer_subunits():
    # DRAIN_UNIT_TOKENS must recognize every real per-sub-unit p_stall bit from
    # ckernel_instr_params.h: WH has PACK0..PACK3 and Quasar a third unpacker
    # (UNPACK2). A STALLWAIT on a bare sub-unit token (e.g. p_stall::PACK2) is a
    # genuine packer drain and must clear a PACK reconfig, not be misread THCON_ONLY.
    from llkaudit import registry

    for tok in ("PACK", "PACK0", "PACK1", "PACK2", "PACK3"):
        assert registry.unit_drain_state(f"p_stall::{tok}", "PACK") == (True, True), tok
    for tok in ("UNPACK", "UNPACK0", "UNPACK1", "UNPACK2"):
        assert registry.unit_drain_state(f"p_stall::{tok}", "UNPACK") == (
            True,
            True,
        ), tok
    # boundary preserved: an unpacker drain is NOT a packer drain (word-boundary), and
    # MATH keeps its FPU/SFPU partial-drain model (one engine != full).
    assert registry.unit_drain_state("p_stall::UNPACK", "PACK") == (False, False)
    assert registry.unit_drain_state("p_stall::MATH", "MATH") == (True, False)
    assert registry.unit_drain_state("p_stall::WAIT_SFPU", "MATH") == (True, False)
    # end-to-end: a PACK reconfig drained by p_stall::PACK2 is cleared, not flagged.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("set_packer_config", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK2)",
            func="set_packer_config",
        ),
        macro(
            F,
            120,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP, WRCFG_32b, SOME_ADDR32)",
            func="set_packer_config",
        ),
    ]
    assert ReconfigStall().run(FactBase("wormhole", facts)) == []


@case
def test_math_sfpu_drain_token_precision():
    # The SFPU drain must be matched on the real drain tokens (WAIT_SFPU / SFPU1) at
    # word boundaries, NOT a bare "SFPU" substring: Quasar's p_stall::SFPU_SRCS_RDY is
    # a SOURCES-READY wait (not a pipeline drain) and STALL_SFPU is a block-res mask —
    # neither idles the SFPU, so neither may clear a MATH reconfig the SFPU samples.
    from llkaudit import registry

    # real drain spellings -> SFPU engine drained (partial MATH drain: FPU still busy)
    assert registry.unit_drain_state("p_stall::WAIT_SFPU", "MATH") == (True, False)
    assert registry.unit_drain_state("p_stall::SFPU1", "MATH") == (True, False)
    # both engines named -> full drain
    assert registry.unit_drain_state("p_stall::MATH, p_stall::WAIT_SFPU", "MATH") == (
        True,
        True,
    )
    # non-drains must NOT be read as an SFPU drain (were false-cleared by the substring)
    assert registry.unit_drain_state("p_stall::SFPU_SRCS_RDY", "MATH") == (False, False)
    assert registry.unit_drain_state("p_stall::STALL_SFPU", "MATH") == (False, False)


# --- Quasar validation regressions ----------------------------------------


@case
def test_cfg_word_cfg_rmw_via_rmw_macro_and_no_empty_noise():
    # Quasar writes config via cfg_rmw(FIELD_RMW,...); FIELD_RMW is captured as an
    # object-macro fact. Two threads on the same word -> CROSS_THREAD; the empty
    # arg0 cfg_rmw call must NOT emit a '?' UNRESOLVED.
    Fp = "tt_llk_quasar/common/inc/cpack_common.h"
    Fm = "tt_llk_quasar/common/inc/cmath_common.h"
    facts = [
        fn("p", Fp, 10, 20),
        fn("m", Fm, 30, 40),
        macro(Fp, 12, "SHARED_FIELD_RMW", "SHARED_FIELD_RMW", func="p"),
        macro(Fm, 32, "SHARED_FIELD_RMW", "SHARED_FIELD_RMW", func="m"),
        call(Fp, 13, "cfg_rmw", func="p", arg0=""),  # macro-expanded arg -> empty
    ]
    fb = FactBase("quasar", facts)
    fb.addr32 = {"SHARED_FIELD_ADDR32": 5}
    out = CfgWordOverlap().run(fb)
    shared = [f for f in out if f.hint == "CROSS_THREAD_SHARED_WORD"]
    assert len(shared) == 1 and ":5" in shared[0].kind, shared
    assert all(
        "could not resolve ?" not in f.detail for f in out
    ), "empty cfg_rmw noise"


@case
def test_mmio_quasar_autottsync_ordered():
    # On Quasar the per-RISC TTSync HW-orders the write->consume direction, so an
    # unguarded cfg write is AUTOTTSYNC_ORDERED, not a race candidate. Same write
    # on WH stays NO_LOCAL_ORDERING.
    F = "tt_llk_quasar/common/inc/ckernel_trisc_common.h"
    facts = [
        fn("f", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "SOME_ADDR32", func="f"),
    ]
    assert MmioRace().run(FactBase("quasar", facts))[0].hint == "AUTOTTSYNC_ORDERED"
    FW = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts_wh = [
        fn("f", FW, 100, 200),
        pw(FW, 110, "get_cfg_pointer", "SOME_ADDR32", func="f"),
    ]
    assert MmioRace().run(FactBase("wormhole", facts_wh))[0].hint == "NO_LOCAL_ORDERING"


@case
def test_reconfig_detects_cfg_rmw_write():
    # A reconfig whose config write is a cfg_rmw call (Quasar's idiom) must be
    # detected, not skipped as "writes nothing".
    F = "tt_llk_quasar/common/inc/cpack_common.h"
    facts = [
        fn("_llk_pack_reconfig_data_format_", F, 100, 200),
        call(F, 120, "cfg_rmw", func="_llk_pack_reconfig_data_format_", arg0=""),
    ]
    out = ReconfigStall().run(FactBase("quasar", facts))
    assert len(out) == 1 and out[0].hint == "NO_UNIT_DRAIN", out


@case
def test_cfg_word_intra_thread_full_word_clobber():
    # Same thread: a full-word cfg[]= write of field A to word W, and a masked
    # cfg_reg_rmw_tensix of sibling field B (same word) elsewhere -> the full-word
    # write may zero B. Flagged INTRA_THREAD_CLOBBER.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK thread
    facts = [
        fn("f", F, 100, 300),
        pw(F, 110, "get_cfg_pointer", "FIELD_A_ADDR32", func="f"),  # full-word cfg[]=
        call(
            F, 200, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FIELD_B_ADDR32>", func="f"
        ),  # masked sibling
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"FIELD_A_ADDR32": 9, "FIELD_B_ADDR32": 9}  # same word
    out = CfgWordOverlap().run(fb)
    clob = [f for f in out if f.hint == "INTRA_THREAD_CLOBBER"]
    assert len(clob) == 1 and "clobber@CONFIG:9" == clob[0].kind, clob
    assert "FIELD_B" in clob[0].detail, clob[0].detail
    # Control: a lone full-word write with NO masked sibling -> not a clobber.
    facts2 = [
        fn("g", F, 100, 300),
        pw(F, 110, "get_cfg_pointer", "FIELD_A_ADDR32", func="g"),
    ]
    fb2 = FactBase("wormhole", facts2)
    fb2.addr32 = {"FIELD_A_ADDR32": 9}
    assert not any(f.hint == "INTRA_THREAD_CLOBBER" for f in CfgWordOverlap().run(fb2))


@case
def test_cfg_word_reg2flop_sibling_is_clobber_victim():
    # A full-word cfg[]= of field A + a NON-RMW field-scoped TTI_REG2FLOP of sibling
    # B in the SAME word/thread: the REG2FLOP set is a clobber victim just like a
    # masked RMW (the victim bucket is any resolved-field non-full-word write, not
    # only the RMW helpers — cpack_common.h writes THCON_SEC0_REG1 both ways).
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK thread
    facts = [
        fn("f", F, 100, 300),
        pw(F, 110, "get_cfg_pointer", "FIELD_A_ADDR32", func="f"),  # full-word cfg[]=
        macro(
            F,
            200,
            "TTI_REG2FLOP",
            "TTI_REG2FLOP(1,0,0,0, FIELD_B_ADDR32 - THCON_CFGREG_BASE_ADDR32, OUT)",
            func="f",
        ),  # field-scoped sibling, NOT an RMW helper
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"FIELD_A_ADDR32": 9, "FIELD_B_ADDR32": 9}  # same word
    clob = [x for x in CfgWordOverlap().run(fb) if x.hint == "INTRA_THREAD_CLOBBER"]
    assert len(clob) == 1 and clob[0].kind == "clobber@CONFIG:9", clob
    assert "FIELD_B" in clob[0].detail, clob[0].detail


@case
def test_cfg_word_safety_annotation_kept_finding():
    # Cross-thread word is ALWAYS reported; `safety` is a sub-annotation.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"  # UNPACK
    Fp = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK

    def run(fa_mask, fb_mask, pack_full_word=False):
        facts = [
            fn("u", Fu, 10, 20),
            fn("p", Fp, 30, 40),
            call(
                Fu, 12, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FA_ADDR32>", func="u"
            ),
        ]
        if pack_full_word:
            facts.append(pw(Fp, 32, "get_cfg_pointer", "FB_ADDR32", func="p"))
        else:
            facts.append(
                call(
                    Fp,
                    32,
                    "cfg_reg_rmw_tensix",
                    "cfg_reg_rmw_tensix<FB_ADDR32>",
                    func="p",
                )
            )
        fb = FactBase("wormhole", facts)
        fb.addr32 = {
            "FA_ADDR32": 5,
            "FB_ADDR32": 5,
            "FA_MASK": fa_mask,
            "FB_MASK": fb_mask,
        }
        return [
            f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
        ]

    # disjoint bits, both atomic RMWCIB -> SAFE_BY_MASKING, still reported
    out = run(0x1, 0x3C)
    assert len(out) == 1 and out[0].safety == "SAFE_BY_MASKING", out
    # overlapping bits -> POTENTIAL_CLOBBER (still reported)
    out = run(0x3, 0x1)
    assert len(out) == 1 and out[0].safety == "POTENTIAL_CLOBBER", out
    # a full-word writer -> POTENTIAL_CLOBBER even if masks look disjoint
    out = run(0x1, 0xFFFFFFFF, pack_full_word=True)
    assert len(out) == 1 and out[0].safety == "POTENTIAL_CLOBBER", out


@case
def test_cfg_word_dedup_double_captured_rmw():
    # cfg_reg_rmw_tensix<FA_RMW> is captured as BOTH a call and the FA_RMW macro
    # at the same site; dedup -> one atomic writer, so a disjoint pair stays SAFE.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fp = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("u", Fu, 10, 20),
        fn("p", Fp, 30, 40),
        call(Fu, 12, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FA_RMW>", func="u"),
        macro(Fu, 12, "FA_RMW", "FA_RMW", func="u"),  # duplicate capture of same write
        call(Fp, 32, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FB_RMW>", func="p"),
        macro(Fp, 32, "FB_RMW", "FB_RMW", func="p"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"FA_ADDR32": 5, "FB_ADDR32": 5, "FA_MASK": 0x1, "FB_MASK": 0x2}
    out = [f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"]
    assert len(out) == 1 and out[0].safety == "SAFE_BY_MASKING", out
    assert len(out[0].evidence) == 2, out[0].evidence  # not double-listed


# --- srcreg-bank ----------------------------------------------------------


@case
def test_srcreg_raw_setdvalid_blackhole_flagged():
    # A raw TTI_SETDVALID on Blackhole is ISA-unsupported -> RAW_SETDVALID_BH.
    F = "tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_datacopy.h"
    facts = [
        fn("_llk_math_eltwise_unary_datacopy_", F, 100, 300),
        macro(F, 109, "TTI_SETDVALID", "TTI_SETDVALID(0b10)", func="dc"),
    ]
    out = SrcRegBank().run(FactBase("blackhole", facts))
    assert len(out) == 1 and out[0].hint == "RAW_SETDVALID_BH", out
    # Same macro on Wormhole is a normal dvalid control point, NOT the BH flag.
    out_wh = SrcRegBank().run(FactBase("wormhole", facts))
    assert len(out_wh) == 1 and out_wh[0].hint == "DVALID_SET", out_wh


@case
def test_srcreg_cleardvalid_and_supported_forms():
    F = "tt_llk_blackhole/common/inc/cunpack_common.h"
    facts = [
        fn("u", F, 100, 300),
        macro(F, 110, "TTI_CLEARDVALID", "TTI_CLEARDVALID(0b01)", func="u"),
        # UNPACR_NOP(...,SET_DVALID,...) is the SUPPORTED set form -> not a raw
        # SETDVALID, must NOT be flagged.
        macro(F, 120, "TTI_UNPACR_NOP", "TTI_UNPACR_NOP(SrcA, SET_DVALID)", func="u"),
        # TT_OP_SETDVALID is the opcode-VALUE constant, not an issue -> excluded.
        macro(F, 130, "TT_OP_SETDVALID", "", func="u"),
    ]
    out = SrcRegBank().run(FactBase("blackhole", facts))
    assert len(out) == 1 and out[0].hint == "DVALID_CLEAR", out


@case
def test_srcreg_dest_to_src_missing_math_drain():
    # The real WH shape before the fix: MOVD2A gated on SRCA_VLD alone. The wait
    # indexes MatrixUnit.SrcABank live, so a bank-flipping FPU op still in flight
    # makes it pass vacuously -> the move writes the bank the unpacker owns.
    F = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("move_d2a_fixed_face", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2A", "TTI_MOVD2A(0, 0, addrmod, 0, 0)", func="m"),
        # 3 more MOVD2As follow in the real code; only the first is reported.
        macro(F, 130, "TTI_MOVD2A", "TTI_MOVD2A(0, 4, addrmod, 0, 4)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1, out
    assert out[0].hint == "DEST2SRC_NO_MATH_DRAIN", out
    assert out[0].line == 120, out


@case
def test_srcreg_dest_to_src_with_math_drain_is_clean():
    # The fixed form: MATH | SRCB_VLD drains the FPU pipe first -> no finding.
    # Also covers the WAIT_SFPU-carrying variant used by the experimental LLKs.
    F = "tt_llk_blackhole/common/inc/cmath_common.h"
    for cond in (
        "p_stall::MATH | p_stall::SRCB_VLD",
        "p_stall::WAIT_SFPU | p_stall::MATH | p_stall::SRCB_VLD",
    ):
        facts = [
            fn("move_d2b_fixed_face", F, 100, 200),
            macro(
                F,
                110,
                "TTI_STALLWAIT",
                f"TTI_STALLWAIT(p_stall::STALL_MATH, {cond})",
                func="m",
            ),
            macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, addrmod, 0, 0)", func="m"),
        ]
        out = [
            f
            for f in SrcRegBank().run(FactBase("blackhole", facts))
            if f.kind == "dvalid:DEST_TO_SRC"
        ]
        assert out == [], (cond, out)


@case
def test_srcreg_dest_to_src_wait_in_caller_is_recall_not_flag():
    # No STALLWAIT in this function: the gate may be in the caller or in the MOP
    # that replays the move. Must be a RECALL candidate, never a hard flag.
    F = "tt_llk_blackhole/llk_lib/experimental/llk_math_sdpa_custom_mm.h"
    facts = [
        fn("_move_only_", F, 100, 200),
        macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, ADDR_MOD_1, 0, 0)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1 and out[0].hint == "DEST2SRC_WAIT_UNSEEN", out


@case
def test_srcreg_dest_to_src_direction_and_opcode_exclusions():
    # MOVA2D/MOVB2D read Src (Src->Dest) and DO auto-wait -> not this class.
    # TT_OP_MOVD2A is an opcode VALUE, not an issued instruction -> excluded.
    F = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("move_a2d_fixed_face", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVA2D", "TTI_MOVA2D(0, 0, addrmod, 0, 0)", func="m"),
        macro(F, 130, "TTI_MOVB2D", "TTI_MOVB2D(0, 0, addrmod, 0, 0)", func="m"),
        macro(F, 140, "TT_OP_MOVD2A", "", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert out == [], out


@case
def test_srcreg_dest_to_src_unrelated_stall():
    # A preceding STALLWAIT that gates on neither the bank nor the FPU pipe must
    # not be credited as the gate.
    F = "tt_llk_blackhole/llk_lib/experimental/llk_math_bcast_dest_reuse.h"
    facts = [
        fn("reuse_dest_as_src", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, ADDR_MOD_1, 0, 0)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1 and out[0].hint == "DEST2SRC_WAIT_UNRELATED", out


@case
def test_srcreg_dest_to_src_quasar_is_unconfirmed_not_flagged():
    # Quasar's 4-operand STALLWAIT splits the wait condition across operands 2..4.
    # The mask shape matches the WH/BH defect, but Quasar's bank model is not
    # confirmed to need the drain -> surface as UNCONFIRMED, never as the flag.
    F = "tt_llk_quasar/common/inc/cmath_common.h"
    facts = [
        fn("move_d2a_fixed_face", F, 100, 200),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, 0, 0, p_stall::SRCA_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2A", "TTI_MOVD2A(0, 0, addrmod, 0, 0)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("quasar", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1, out
    assert out[0].hint == "DEST2SRC_NO_MATH_DRAIN_UNCONFIRMED", out
    # The identical shape on Wormhole IS the flag.
    out_wh = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out_wh) == 1 and out_wh[0].hint == "DEST2SRC_NO_MATH_DRAIN", out_wh


@case
def test_srcreg_dummy_publication_serializing():
    # BH default form: Stall_Clr_Cntrl=0 -> waits on MatrixUnit.Src?Bank while
    # clearing Unpackers[i].SrcBank. That wait is STRONGER (it holds until no bank
    # is outstanding), so this is lost overlap, not corruption. Recall candidate,
    # never a flag.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    facts = [
        fn("_llk_unpack_set_srcb_dummy_valid_", F, 100, 200),
        # A bare unpacker-PIPELINE stall is not a bank guard.
        macro(
            F,
            105,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK)",
            func="u",
        ),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SERIALIZING", out


@case
def test_srcreg_dummy_publication_both_banks_pairing():
    """The wait-like bit and a BOTH-BANKS clear are a matched pair.

    Bank_Clr_Ctrl=1 clears both banks, but the own-bank wait covers only the bank
    being prepared - so with both set the instruction can overwrite a bank the
    Matrix Unit still owns. With the default drained wait it is correct, and must
    NOT be reported as serializing (it has to serialize by design).
    """
    F = "tt_llk_blackhole/llk_lib/experimental/llk_unpack_AB_custom_mm.h"
    # Unsafe: wait bit (idx 5) = 1 AND both-banks (idx 6) = 1.
    bad = [
        fn("_llk_unpack_reuse_dest_dummy_valid_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, 0, 0, 1, 1, 0, p_unpacr_nop::CLR_SRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", bad))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_BOTH_BANKS_WAITLIKE", out

    # Correct in-tree shape (llk_unpack_AB_custom_mm.h): both banks + default wait.
    good = [
        fn("_llk_unpack_reuse_dest_dummy_valid_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, 0, 0, 0, 1, 0, p_unpacr_nop::CLR_SRC)",
            func="u",
        ),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("blackhole", good))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]


@case
def test_srcreg_dummy_publication_packed_constant_is_arch_specific():
    """UNP_ZEROSRC_STALL_RESET_WR_RDY means the wait bit ONLY on Wormhole.

    Blackhole and Quasar take the controls as separate operands and size the last
    one at 2 bits, so passing the packed 0b10001 there would land bit 4 =
    Bank_Clr_Ctrl (an unintended both-banks clear) and leave the wait bit clear.
    Crediting the bare substring as a guard was a false all-clear. Only Wormhole
    defines these constants today, so the check guards re-introduction; this test
    pins the behaviour so a header change cannot land unnoticed.
    """
    WH = "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h"
    BH = "tt_llk_blackhole/llk_lib/llk_unpack_A.h"
    TXT = "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_ZEROSRC_STALL_RESET_WR_RDY)"
    # All three WH-packed constants must be caught, not just the wait one.
    # UNP_ZEROSRC_SET_DVALID is the worst: dropped into Blackhole's Unpack_Pop it
    # sets Clr_to1_fmt_Ctrl and leaves Set_Dvalid (at <<8) at zero, so the DVALID
    # is never published at all.
    for const in (
        "UNP_ZEROSRC_STALL_RESET_WR_RDY",
        "UNP_ZEROSRC_RESET_ALL_BANKS",
        "UNP_ZEROSRC_SET_DVALID",
    ):
        facts = [
            fn("_llk_unpack_dest_reuse_dummy_valid_", BH, 100, 200),
            macro(
                BH,
                110,
                "TTI_UNPACR_NOP",
                f"TTI_UNPACR_NOP(SrcA, 0, 0, 0, 0, 0, 0, 0, p_unpacr_nop::{const})",
                func="u",
            ),
        ]
        got = [
            f
            for f in SrcRegBank().run(FactBase("blackhole", facts))
            if f.kind == "dvalid:DUMMY_PUBLISH"
        ]
        assert (
            len(got) == 1 and got[0].hint == "DUMMY_PUBLISH_PACKED_WAIT_WRONG_ARCH"
        ), (const, got)
    # UNP_NEGINFSRC is NOT one of them: on Blackhole it lands as
    # Src_ClrVal_Ctrl=CLR_SRC_NEGINF + Unpack_Pop=CLR_SRC, bit-identical to
    # Blackhole's own idiomatic neginf clear. Flagging it would be a false positive.
    benign = [
        fn("_llk_unpack_dest_reuse_dummy_valid_", BH, 100, 200),
        macro(
            BH,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, 0, 0, 0, 0, 1, 0, 0, p_unpacr_nop::UNP_NEGINFSRC)",
            func="u",
        ),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("blackhole", benign))
        if f.hint == "DUMMY_PUBLISH_PACKED_WAIT_WRONG_ARCH"
    ]

    # On Wormhole it is the real guard -> clean.
    wh = [
        fn("_llk_unpack_dest_reuse_dummy_valid_", WH, 100, 200),
        macro(WH, 110, "TTI_UNPACR_NOP", TXT, func="u"),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("wormhole", wh))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]

    # On Blackhole the same token is a defect, not a guard.
    bh = [
        fn("_llk_unpack_dest_reuse_dummy_valid_", BH, 100, 200),
        macro(BH, 110, "TTI_UNPACR_NOP", TXT, func="u"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", bh))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_PACKED_WAIT_WRONG_ARCH", out


@case
def test_srcreg_dummy_publication_quasar_operand_index():
    """Quasar's wait bit is operand 2, not Blackhole's operand 5 (= Nop_type).

    Indexing Quasar with Blackhole's position read an unrelated operand.
    """
    Q = "tt_llk_quasar/llk_lib/llk_unpack_unary_operand.h"
    # Quasar guarded form: Stall_Cntrl (idx 2) = 1.
    guarded = [
        fn("_llk_unpack_dest_reuse_dummy_valid_", Q, 100, 200),
        macro(
            Q,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(p_unpacr::UNP_A, 1, 1, 0, 0, p_unpacr::UNP_CLRSRC_ZERO)",
            func="u",
        ),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("quasar", guarded))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]

    # Default form with a 1 sitting at Blackhole's index 5 (Nop_type) must NOT be
    # mistaken for a guard.
    default = [
        fn("_llk_unpack_dest_reuse_dummy_valid_", Q, 100, 200),
        macro(
            Q,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(p_unpacr::UNP_A, 1, 0, 0, 0, 1)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("quasar", default))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SERIALIZING", out


@case
def test_srcreg_dummy_publication_annotated_operand_is_read():
    """Operands carry inline comments in-tree; the value must be read through them.

    dest_reuse_dummy_unpack() emits `1 /* wait like UNPACR */` — the canonical
    guarded form. A raw compare against "1" read that as the default form, i.e. the
    tool reported the reference fix as the thing it was meant to detect.
    """
    F = "tt_llk_blackhole/llk_lib/llk_unpack_A.h"
    guarded = [
        fn("dest_reuse_dummy_unpack", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, "
            "1 /* wait like UNPACR */, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("blackhole", guarded))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]

    # The annotated DEFAULT form must still be reported.
    default = [
        fn("dest_reuse_dummy_unpack", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, "
            "0 /* Stall_Clr_Cntrl */, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", default))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SERIALIZING", out


@case
def test_srcreg_dummy_publication_clr_src_is_a_publication():
    """CLR_SRC clears the unpacker's bank exactly as ZEROSRC does.

    Keying publication detection on ZEROSRC/SET_DVALID alone hid every
    both-banks site in the tree, since those are all CLR_SRC with Set_Dvalid=0.
    """
    F = "tt_llk_blackhole/llk_lib/experimental/llk_unpack_AB_custom_mm.h"
    facts = [
        fn("_llk_unpack_reuse_dest_dummy_valid_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, 0, 0, 0, 0, 0, 0, 0, p_unpacr_nop::CLR_SRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SERIALIZING", out


@case
def test_srcreg_dummy_publication_guarded_forms_are_clean():
    # Three accepted guards, one per variant, must all suppress the candidate.
    BH = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    WH = "tt_llk_wormhole_b0/llk_lib/llk_unpack_common.h"
    # (1) BH Stall_Clr_Cntrl=1
    bh = [
        fn("_llk_unpack_set_srcb_dummy_valid_", BH, 100, 200),
        macro(
            BH,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    # (2) WH wait-like NoOp encoding
    wh_bit = [
        fn("_llk_unpack_mul_reduce_scalar_switch_to_reduce_", WH, 100, 200),
        macro(
            WH,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_ZEROSRC_STALL_RESET_WR_RDY)",
            func="u",
        ),
    ]
    # (3) WH explicit stall on the unpacker-owned-bank conditions (the real shape)
    wh_stall = [
        fn("_llk_unpack_set_srcb_dummy_valid_", WH, 100, 200),
        macro(
            WH,
            105,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK | p_stall::SRCA_CLR | p_stall::SRCB_CLR)",
            func="u",
        ),
        macro(
            WH,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, p_unpacr_nop::UNP_SET_DVALID)",
            func="u",
        ),
    ]
    for arch, facts in (
        ("blackhole", bh),
        ("wormhole", wh_bit),
        ("wormhole", wh_stall),
    ):
        out = [
            f
            for f in SrcRegBank().run(FactBase(arch, facts))
            if f.kind == "dvalid:DUMMY_PUBLISH"
        ]
        assert out == [], (arch, out)


@case
def test_srcreg_dummy_publication_scoped_to_publisher_functions():
    # An ordinary MOP-config publication (tilize/matmul/unpack_A) has no Dest->Src
    # consumer; unscoped this bucket would swallow ~90% of all publications.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_A.h"
    facts = [
        fn("_llk_unpack_A_mop_config_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert out == [], out


@case
def test_srcreg_waitlike_zerosrc_guards_a_following_set_dvalid():
    # Regression: the WH fix shape is a wait-like ZEROSRC followed by a bare
    # SET_DVALID that INHERITS that wait by sequencing. Crediting only a real
    # UNPACR flagged the SET_DVALID and false-positived on correct code.
    F = "tt_llk_wormhole_b0/llk_lib/experimental/llk_unpack_mul_reduce_scalar.h"
    FIX = "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_ZEROSRC_STALL_RESET_WR_RDY)"
    PUB = "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_SET_DVALID)"
    fixed = [
        fn("_llk_unpack_mul_reduce_scalar_switch_to_reduce_", F, 100, 200),
        macro(F, 110, "TTI_UNPACR_NOP", FIX, func="u"),
        macro(F, 111, "TTI_UNPACR_NOP", PUB, func="u"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", fixed))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert out == [], out
    # The same pair with a PLAIN ZEROSRC: the ZEROSRC itself is the serializing form,
    # but the SET_DVALID after it is correctly NOT flagged. Per
    # UNPACR_NOP_SETDVALID.md a bare SET_DVALID only needs to be sequenced after
    # something that performed a wait, and a plain ZEROSRC does perform one (on
    # MatrixUnit.Src?Bank, which is the STRONGER wait). So exactly one finding.
    unfixed = [
        fn("_llk_unpack_mul_reduce_scalar_switch_to_reduce_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
        macro(F, 111, "TTI_UNPACR_NOP", PUB, func="u"),
    ]
    out2 = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", unfixed))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out2) == 1 and out2[0].hint == "DUMMY_PUBLISH_SERIALIZING", out2
    assert out2[0].line == 110, out2


@case
def test_srcreg_bare_setdvalid_needs_a_predecessor():
    """A bare SET_DVALID performs NO wait, so it must inherit one by sequencing.

    UNPACR_NOP_SETDVALID.md: it "does not automatically wait at the Wait Gate to
    ensure that AllowedClient == SrcClient::Unpackers". It also does not CLEAR the
    bank -- it sets AllowedClient = MatrixUnit and flips Unpackers[i].SrcBank -- so
    the pipelined/serializing distinction does not apply to it at all.
    """
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_common.h"
    PUB = "TTI_UNPACR_NOP(SrcB, p_unpacr_nop::UNP_SET_DVALID)"

    # Nothing before it -> a real defect, and NOT reported as serializing.
    alone = [
        fn("_llk_unpack_set_srcb_dummy_valid_", F, 100, 200),
        macro(F, 110, "TTI_UNPACR_NOP", PUB, func="u"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", alone))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SETDVALID_UNSEQUENCED", out

    # An unpacker-PIPELINE stall is not a bank wait, so it still does not count.
    pipe = [
        fn("_llk_unpack_set_srcb_dummy_valid_", F, 100, 200),
        macro(
            F,
            105,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK)",
            func="u",
        ),
        macro(F, 110, "TTI_UNPACR_NOP", PUB, func="u"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", pipe))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].hint == "DUMMY_PUBLISH_SETDVALID_UNSEQUENCED", out

    # The in-tree WH shape: an SRCA_CLR|SRCB_CLR stall, then two bare SET_DVALIDs.
    guarded = [
        fn("_llk_unpack_set_srcb_dummy_valid_", F, 100, 200),
        macro(
            F,
            105,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK | "
            "p_stall::SRCA_CLR | p_stall::SRCB_CLR)",
            func="u",
        ),
        macro(F, 110, "TTI_UNPACR_NOP", PUB, func="u"),
        macro(
            F,
            111,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, p_unpacr_nop::UNP_SET_DVALID)",
            func="u",
        ),
    ]
    assert not [
        f
        for f in SrcRegBank().run(FactBase("wormhole", guarded))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]


@case
def test_srcreg_dummy_publication_guard_is_per_src_register():
    # A guard established on SrcA must NOT clear a publication on SrcB.
    F = "tt_llk_blackhole/llk_lib/experimental/llk_unpack_A_sdpa.h"
    facts = [
        fn("_llk_unpack_A_sdpa_set_srcb_dummy_valid_", F, 100, 200),
        macro(
            F,
            110,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
        macro(
            F,
            111,
            "TTI_UNPACR_NOP",
            "TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC)",
            func="u",
        ),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DUMMY_PUBLISH"
    ]
    assert len(out) == 1 and out[0].line == 111, out


@case
def test_srcreg_dest_to_src_gate_must_name_the_written_register():
    # MOVD2B writes SrcB; a stall naming only SRCA_VLD proves nothing about it.
    F = "tt_llk_wormhole_b0/x.h"
    facts = [
        fn("g", F, 100, 300),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, a, 0, 0)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1 and out[0].hint == "DEST2SRC_WRONG_SRC_GATE", out
    # A stall naming BOTH registers (transpose_dest's shape) gates either move.
    both = [
        fn("g", F, 100, 300),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, a, 0, 0)", func="m"),
    ]
    assert [
        f
        for f in SrcRegBank().run(FactBase("wormhole", both))
        if f.kind == "dvalid:DEST_TO_SRC"
    ] == []


@case
def test_srcreg_dest_to_src_bank_flip_rearms_the_drain():
    # The drain proves the FPU pipe was empty AT THE STALL; a flip issued after it
    # re-arms the same in-flight-epilogue race.
    F = "tt_llk_wormhole_b0/x.h"
    base = [
        fn("g", F, 100, 300),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2A", "TTI_MOVD2A(0, 0, a, 0, 0)", func="m"),
    ]
    flip = base + [
        macro(
            F,
            130,
            "TTI_SETRWC",
            "TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)",
            func="m",
        ),
        macro(F, 140, "TTI_MOVD2A", "TTI_MOVD2A(0, 0, a, 0, 0)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("wormhole", flip))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert (
        len(out) == 1 and out[0].hint == "DEST2SRC_DRAIN_REARMED" and out[0].line == 140
    ), out
    # CLR_NONE does not flip, and the moves of one burst do not re-arm each other.
    noflip = base + [
        macro(
            F,
            130,
            "TTI_SETRWC",
            "TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D)",
            func="m",
        ),
        macro(F, 140, "TTI_MOVD2A", "TTI_MOVD2A(0, 0, a, 0, 0)", func="m"),
    ]
    assert [
        f
        for f in SrcRegBank().run(FactBase("wormhole", noflip))
        if f.kind == "dvalid:DEST_TO_SRC"
    ] == []


@case
def test_srcreg_math_drain_alone_is_not_a_gate():
    # A MATH-only stall settles the bank pointer but never waits for the unpacker
    # to hand the bank over (the real llk_math_hadamard shape).
    F = "tt_llk_blackhole/llk_lib/experimental/llk_math_hadamard.h"
    facts = [
        fn("_llk_math_hadamard_h128_", F, 100, 300),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH)",
            func="m",
        ),
        macro(F, 120, "TTI_MOVD2B", "TTI_MOVD2B(0, 0, ADDR_MOD_7, 0, 16)", func="m"),
    ]
    out = [
        f
        for f in SrcRegBank().run(FactBase("blackhole", facts))
        if f.kind == "dvalid:DEST_TO_SRC"
    ]
    assert len(out) == 1 and out[0].hint == "DEST2SRC_WAIT_UNRELATED", out


# --- mailbox-sync (lite) --------------------------------------------------


@case
def test_mailbox_paired_channel():
    # cmath writes dst_index to UNPACK (MATH->UNPACK); cunpack reads from MATH
    # (MATH->UNPACK) -> same resolved channel -> both PAIRED.
    Fm = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    facts = [
        fn("m", Fm, 200, 260),
        fn("u", Fu, 990, 1010),
        call(Fm, 239, "mailbox_write", func="m", arg0="ThreadId::UnpackThreadId"),
        call(Fu, 1000, "mailbox_read", func="u", arg0="ThreadId::MathThreadId"),
    ]
    out = MailboxSync().run(FactBase("wormhole", facts))
    assert len(out) == 2 and all(f.hint == "PAIRED_CHANNEL" for f in out), out
    assert all("MATH->UNPACK" in f.detail for f in out), out
    # the write finding lists the read as its partner evidence
    w = next(f for f in out if f.kind == "mailbox:write")
    assert any("read" in e and "1000" in e for e in w.evidence), w.evidence


@case
def test_mailbox_unpaired_and_unresolved():
    # A write with no in-tree reader -> UNPAIRED. A debug endpoint whose issuing
    # thread isn't derivable from the file -> UNRESOLVED.
    Fm = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    Fd = "tt_llk_wormhole_b0/common/inc/ckernel_debug.h"
    facts = [
        fn("m", Fm, 200, 260),
        fn("d", Fd, 100, 160),
        call(Fm, 239, "mailbox_write", func="m", arg0="ThreadId::UnpackThreadId"),
        call(Fd, 113, "mailbox_write", func="d", arg0="ThreadId::MathThreadId"),
    ]
    out = MailboxSync().run(FactBase("wormhole", facts))
    by_line = {f.line: f.hint for f in out}
    assert by_line[239] == "UNPAIRED_ENDPOINT", out  # no reader present
    assert by_line[113] == "UNRESOLVED_ENDPOINT", out  # ckernel_debug -> no thread


@case
def test_diff_scope_filter():
    from llkaudit.cli import scope_to_changed

    findings = [
        {"file": "/x/cpack_common.h", "evidence": ["cunpack_common.h:5 [UNPACK] F"]},
        {"file": "/x/llk_math_reduce.h", "evidence": ["llk_math_reduce.h:9 [MATH] G"]},
    ]
    # no changed files -> unfiltered
    assert len(scope_to_changed(findings, [])) == 2
    # scope to cunpack: keeps the cpack finding (evidence touches cunpack), drops math
    out = scope_to_changed(findings, ["/repo/.../cunpack_common.h"])
    assert len(out) == 1 and out[0]["file"].endswith("cpack_common.h"), out
    # scope to the math file: anchor match
    out = scope_to_changed(findings, ["/repo/.../llk_math_reduce.h"])
    assert len(out) == 1 and out[0]["file"].endswith("llk_math_reduce.h"), out


# --- full-tool-review regression fixes ------------------------------------


@case
def test_cfg_word_wrcfg_128b_spans_four_words():
    # WRCFG_128b overwrites base..base+3; a sibling write to base+2 must overlap.
    Fp = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK
    Fm = "tt_llk_wormhole_b0/llk_lib/llk_math_common.h"  # MATH
    facts = [
        fn("p", Fp, 100, 200),
        fn("m", Fm, 10, 30),
        macro(
            Fp,
            110,
            "TTI_WRCFG",
            "TTI_WRCFG(x, p_cfg::WRCFG_128b, BASE_ADDR32)",
            func="p",
        ),
        call(Fm, 12, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<SIB_ADDR32>", func="m"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"BASE_ADDR32": 40, "SIB_ADDR32": 42}  # 128b spans 40..43
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert any(f.kind == "shared_word@CONFIG:42" for f in shared), shared
    # a WRCFG_32b (control) spans one word only -> no overlap at 42
    facts[2] = macro(
        Fp, 110, "TTI_WRCFG", "TTI_WRCFG(x, p_cfg::WRCFG_32b, BASE_ADDR32)", func="p"
    )
    fb2 = FactBase("wormhole", facts)
    fb2.addr32 = {"BASE_ADDR32": 40, "SIB_ADDR32": 42}
    assert not any(
        f.kind == "shared_word@CONFIG:42"
        for f in CfgWordOverlap().run(fb2)
        if f.hint == "CROSS_THREAD_SHARED_WORD"
    )


@case
def test_cfg_word_sfpu_file_attributed_to_math():
    # An SFPU file (MATH thread, no unpack/math/pack token) must be attributed to
    # MATH so its config write participates in the cross-thread analysis.
    Fu = "tt_llk_blackhole/common/inc/cunpack_common.h"  # UNPACK
    Fs = "tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_x.h"  # SFPU -> MATH
    facts = [
        fn("u", Fu, 10, 20),
        fn("s", Fs, 30, 40),
        call(Fu, 12, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<W_ADDR32>", func="u"),
        call(Fs, 32, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<W_ADDR32>", func="s"),
    ]
    fb = FactBase("blackhole", facts)
    fb.addr32 = {"W_ADDR32": 3, "W_MASK": 0x1}
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1, shared
    assert "MATH" in shared[0].detail and "UNPACK" in shared[0].detail, shared[0].detail


@case
def test_cfg_word_threadconfig_not_a_cross_thread_race():
    # Two threads SETC16 the same ThreadConfig word -> DIFFERENT physical
    # registers (per-thread), NOT a data race -> must not be flagged.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fm = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("u", Fu, 10, 20),
        fn("m", Fm, 30, 40),
        macro(Fu, 12, "TTI_SETC16", "TTI_SETC16(TC_ADDR32, x)", func="u"),
        macro(Fm, 32, "TTI_SETC16", "TTI_SETC16(TC_ADDR32, y)", func="m"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"TC_ADDR32": 5}
    assert not any(
        f.hint == "CROSS_THREAD_SHARED_WORD" for f in CfgWordOverlap().run(fb)
    )


@case
def test_cfg_word_full_word_beats_unresolved_label():
    # A full-word writer + a sibling whose mask is unresolved must stay
    # POTENTIAL_CLOBBER (a certain clobber), not downgrade to UNKNOWN.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    Fm = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("u", Fu, 10, 20),
        fn("m", Fm, 30, 40),
        pw(Fu, 12, "get_cfg_pointer", "W_ADDR32", func="u"),  # full-word cfg[]=
        call(Fm, 32, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<W_ADDR32>", func="m"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"W_ADDR32": 7}  # no W_MASK -> masked writer unresolved
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and shared[0].safety == "POTENTIAL_CLOBBER", shared


@case
def test_mailbox_query_does_not_pair_a_write():
    # A non-blocking not_empty query does NOT drain the FIFO, so it must not make
    # a writer look PAIRED (that would mask a no-reader deadlock).
    Fm = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    facts = [
        fn("m", Fm, 10, 20),
        fn("u", Fu, 30, 40),
        call(Fm, 12, "mailbox_write", func="m", arg0="ThreadId::UnpackThreadId"),
        call(Fu, 32, "mailbox_not_empty", func="u", arg0="ThreadId::MathThreadId"),
    ]
    out = MailboxSync().run(FactBase("wormhole", facts))
    w = next(f for f in out if f.kind == "mailbox:write")
    assert w.hint == "UNPAIRED_ENDPOINT", w  # query alone does not pair a write
    q = next(f for f in out if f.kind == "mailbox:query")
    assert q.hint == "PAIRED_CHANNEL", q  # the query IS satisfied by the writer


@case
def test_reconfig_latched_first_then_undrained_sampled():
    # A latched write FIRST must not abandon the whole function: a later
    # undrained SAMPLED write must still be flagged.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK
    facts = [
        fn("program_packer_reconfig", F, 100, 300),
        macro(
            F,
            110,
            "TTI_REG2FLOP",
            "TTI_REG2FLOP(1,0,0,0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32 - X, Y)",
            func="program_packer_reconfig",
        ),
        macro(
            F,
            150,
            "TTI_WRCFG",
            "TTI_WRCFG(TMP, WRCFG_32b, PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32)",
            func="program_packer_reconfig",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_UNIT_DRAIN" and out[0].line == 150, out


@case
def test_reconfig_drain_invalidated_by_reissue():
    # drain -> write (ok) -> PACR re-arms PACK -> write (flagged DRAIN_REARMED).
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"  # PACK
    facts = [
        fn("set_packer_config", F, 100, 300),
        macro(
            F,
            110,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK)",
            func="set_packer_config",
        ),
        macro(
            F,
            120,
            "TTI_WRCFG",
            "TTI_WRCFG(a, WRCFG_32b, WA_ADDR32)",
            func="set_packer_config",
        ),
        macro(
            F, 130, "TTI_PACR", "TTI_PACR(0)", func="set_packer_config"
        ),  # re-arms PACK
        macro(
            F,
            140,
            "TTI_WRCFG",
            "TTI_WRCFG(b, WRCFG_32b, WB_ADDR32)",
            func="set_packer_config",
        ),
    ]
    out = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "DRAIN_REARMED" and out[0].line == 140, out


@case
def test_mmio_matrix_op_is_a_consumer():
    # A matrix issue (TTI_MVMUL) consumes config; a guard placed AFTER it cannot
    # un-race it -> NO_LOCAL_ORDERING.
    F = "tt_llk_wormhole_b0/common/inc/cmath_common.h"
    facts = [
        fn("f", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "ALU_ADDR32", func="f"),
        macro(F, 120, "TTI_MVMUL", "TTI_MVMUL(0)", func="f"),  # consumer_math
        macro(
            F,
            130,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::TRISC_CFG)",
            func="f",
        ),
    ]
    out = MmioRace().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "NO_LOCAL_ORDERING", out
    # control: guard BEFORE the matrix op -> LOCALLY_ORDERED
    facts[2] = macro(
        F,
        120,
        "TTI_STALLWAIT",
        "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::TRISC_CFG)",
        func="f",
    )
    facts[3] = macro(F, 130, "TTI_MVMUL", "TTI_MVMUL(0)", func="f")
    assert MmioRace().run(FactBase("wormhole", facts))[0].hint == "LOCALLY_ORDERED"


@case
def test_mmio_mop_sync_and_tensix_sync_order_writes():
    F = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    for drain in ("mop_sync", "tensix_sync"):
        facts = [
            fn("f", F, 100, 200),
            pw(F, 110, "get_cfg_pointer", "SOME_ADDR32", func="f"),
            call(F, 120, drain, func="f"),
        ]
        out = MmioRace().run(FactBase("wormhole", facts))
        assert out[0].hint == "LOCALLY_ORDERED", (drain, out)


@case
def test_diff_scope_none_sentinel():
    # run.sh passes --changed-files __none__ when no LLK header changed; it must
    # scope to nothing (empty), not everything.
    from llkaudit.cli import scope_to_changed

    findings = [{"file": "/x/cpack_common.h", "evidence": ["cpack_common.h:5 F"]}]
    assert scope_to_changed(findings, ["__none__"]) == []


@case
def test_is_ctor_or_dtor_tightened():
    from llkaudit import registry

    assert registry.is_ctor_or_dtor("~T6MutexLockGuard")  # dtor
    assert registry.is_ctor_or_dtor("T6MutexLockGuard")  # CamelCase ctor/type
    assert not registry.is_ctor_or_dtor("set_packer_config")  # snake fn
    assert not registry.is_ctor_or_dtor("Process_tile")  # Capitalized_snake kept
    assert not registry.is_ctor_or_dtor("")


@case
def test_cli_empty_checks_is_hard_error():
    import os
    import tempfile

    from llkaudit import cli

    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    with open(path, "w") as f:
        f.write('{"arch":"wormhole","parse_errors":0,"facts":[]}')
    try:
        for bad in ("", ",", " "):
            try:
                cli.main(["--arch", "wormhole", "--facts", path, "--checks", bad])
                assert False, f"empty --checks {bad!r} should have errored"
            except SystemExit as e:
                assert e.code != 0
    finally:
        os.remove(path)


@case
def test_cli_empty_fact_base_marks_degraded():
    # The CLI is a documented standalone entry point; run on an empty / failed facts
    # file it must NOT read as a clean audit — the envelope is marked `degraded`.
    import io
    import json as _json
    import os
    import tempfile
    from contextlib import redirect_stdout

    from llkaudit import cli

    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    with open(path, "w") as f:
        f.write('{"arch":"wormhole","parse_errors":0,"facts":[]}')
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                ["--arch", "wormhole", "--facts", path, "--checks", "mmio-race"]
            )
        out = _json.loads(buf.getvalue())
        assert rc == 0  # still emits the envelope (contract) — but marked degraded
        assert "degraded" in out and any(
            "empty fact base" in d for d in out["degraded"]
        ), out
        assert out["checks"]["mmio-race"]["count"] == 0
    finally:
        os.remove(path)


# --- cb-sync / noc-sync (kernel tier — deterministic, fed a KERNEL fact base) ---


@case
def test_cb_sync_reserve_push_imbalance():
    K = "ttnn/cpp/.../writer_kernel.cpp"
    # balanced reserve/push -> no finding; a reserve with no push -> imbalance.
    balanced = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "cb_reserve_back", func="kernel_main", arg0="cb_out0"),
        call(K, 20, "cb_push_back", func="kernel_main", arg0="cb_out0"),
    ]
    assert CbSync().run(FactBase("wormhole", balanced)) == []
    leaked = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "cb_reserve_back", func="kernel_main", arg0="cb_out0"),
        call(K, 20, "cb_reserve_back", func="kernel_main", arg0="cb_out0"),
        call(K, 30, "cb_push_back", func="kernel_main", arg0="cb_out0"),
    ]
    out = CbSync().run(FactBase("wormhole", leaked))
    assert len(out) == 1 and out[0].hint == "CB_RESERVE_PUSH_IMBALANCE", out
    assert "cb_out0" in out[0].detail


@case
def test_cb_sync_dataflow_buffer_object_recalled():
    # Metal 2.0 `DataflowBuffer` (hw/inc/api/dataflow/dataflow_buffer.h:61) exposes the
    # SAME reserve_back/push_back/wait_front/pop_front credit quartet as CircularBuffer.
    # It must be recalled by cb_classify (was excluded from _CB_RECV_TYPES → a kernel-tier
    # cap-reduction over the whole DataflowBuffer surface). Its interface is
    # (Local)DFBInterface (parallel to (Local)CBInterface).
    from llkaudit import registry

    for rt in ("DataflowBuffer", "LocalDFBInterface", "DFBInterface"):
        op, _ = registry.cb_classify(
            call("k.cpp", 0, "push_back", recv_type=rt, recv="dfb")
        )
        assert op == "push", rt
    # end-to-end: a DataflowBuffer reserve with no matching push -> imbalance finding
    K = "ttnn/cpp/ttnn/operations/.../metal2_writer.cpp"
    leaked = [
        fn("kernel_main", K, 0, 100),
        call(
            K,
            10,
            "reserve_back",
            func="kernel_main",
            recv_type="DataflowBuffer",
            recv="dfb_out",
        ),
        call(
            K,
            20,
            "reserve_back",
            func="kernel_main",
            recv_type="DataflowBuffer",
            recv="dfb_out",
        ),
        call(
            K,
            30,
            "push_back",
            func="kernel_main",
            recv_type="DataflowBuffer",
            recv="dfb_out",
        ),
    ]
    out = CbSync().run(FactBase("wormhole", leaked))
    assert len(out) == 1 and out[0].hint == "CB_RESERVE_PUSH_IMBALANCE", out


@case
def test_cb_sync_wait_pop_imbalance_and_per_cb():
    K = "ttnn/cpp/.../reader_kernel.cpp"
    facts = [
        fn("kernel_main", K, 0, 100),
        # cb_in0: wait without pop -> imbalance
        call(K, 10, "cb_wait_front", func="kernel_main", arg0="cb_in0"),
        # cb_in1: balanced -> no finding (per-CB grouping)
        call(K, 40, "cb_wait_front", func="kernel_main", arg0="cb_in1"),
        call(K, 50, "cb_pop_front", func="kernel_main", arg0="cb_in1"),
    ]
    out = CbSync().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "CB_WAIT_POP_IMBALANCE", out
    assert "cb_in0" in out[0].kind


@case
def test_noc_sync_signal_without_flush():
    K = "ttnn/cpp/.../writer_kernel.cpp"
    # flush before the signal -> ok; signal with no preceding flush -> flagged.
    ok = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_write_barrier", func="kernel_main"),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem_addr"),
    ]
    assert NocSync().run(FactBase("wormhole", ok)) == []
    bad = [
        fn("kernel_main", K, 0, 100),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem_addr"),
        call(K, 30, "noc_async_write_barrier", func="kernel_main"),  # AFTER — too late
    ]
    out = NocSync().run(FactBase("wormhole", bad))
    assert len(out) == 1 and out[0].hint == "NOC_SIGNAL_NO_FLUSH", out


@case
def test_cb_noc_empty_over_tt_llk():
    # No cb_*/noc_* calls in a tt-llk fact base -> both trivially empty.
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h"
    facts = [
        fn("_llk_unpack_A_", F, 0, 50),
        macro(F, 10, "TTI_UNPACR", "TTI_UNPACR(0)", func="_llk_unpack_A_"),
    ]
    assert CbSync().run(FactBase("wormhole", facts)) == []
    assert NocSync().run(FactBase("wormhole", facts)) == []


# --- bot-review follow-up fixes -------------------------------------------


@case
def test_cli_list_without_required_args():
    # `--list` must work WITHOUT --arch/--facts (they are validated only for an
    # actual audit) — previously it exited 2 on the missing required args.
    import contextlib
    import io

    from llkaudit import cli

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(["--list"])
    assert rc == 0, rc
    assert "mmio-race" in buf.getvalue() and "cb-sync" in buf.getvalue()


@case
def test_cfg_word_nonliteral_index_surfaces_unresolved():
    # A config write through a NON-LITERAL index (cfg[upk0_reg]=) can't resolve to
    # a word; it must surface as UNRESOLVED, not be silently dropped.
    F = "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h"
    facts = [
        fn("_llk_unpack_A_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "upk0_reg", func="_llk_unpack_A_"),
    ]
    out = CfgWordOverlap().run(FactBase("wormhole", facts))
    assert any(f.hint == "UNRESOLVED" for f in out), out


# --- package-review follow-up (registry primitive completeness) -----------


@case
def test_noc_sync_remote_signals_and_local_set():
    K = "ttnn/cpp/x/writer.cpp"
    # remote credit signals with no preceding flush -> flagged
    for sig in ("noc_semaphore_inc_multicast", "noc_semaphore_set_remote"):
        facts = [
            fn("kernel_main", K, 0, 100),
            call(K, 20, sig, func="kernel_main", arg0="sem"),
        ]
        out = NocSync().run(FactBase("wormhole", facts))
        assert len(out) == 1 and out[0].hint == "NOC_SIGNAL_NO_FLUSH", (sig, out)
    # plain noc_semaphore_set is a LOCAL reset, NOT a remote signal -> not flagged
    facts = [
        fn("kernel_main", K, 0, 100),
        call(K, 20, "noc_semaphore_set", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", facts)) == []
    # a bare FLUSHED (not an ack barrier) does NOT clear an ATOMIC inc (conservative:
    # departure != commit) -> still flagged, but TAGGED FLUSH_NOT_BARRIER since a flush
    # is present (for the skill to confirm vs the NoC Ordering + posted_writes docs,
    # not a pre-declared safe idiom).
    facts = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_write_flushed_with_trid", func="kernel_main"),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    r = NocSync().run(FactBase("wormhole", facts))
    assert r[0].hint == "NOC_SIGNAL_NO_FLUSH" and r[0].safety == "FLUSH_NOT_BARRIER"
    # a write BARRIER before the atomic inc DOES clear it (data landed).
    facts = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_write_barrier", func="kernel_main"),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", facts)) == []
    # a WRITE credit (set_remote) IS ordered by a bare flushed (it is a write).
    facts = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_writes_flushed", func="kernel_main"),
        call(K, 20, "noc_semaphore_set_remote", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", facts)) == []


@case
def test_cb_sync_remote_cb_family():
    K = "ttnn/cpp/x/remote_writer.cpp"
    facts = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "remote_cb_reserve_back", func="kernel_main", arg0="cb_r"),
        call(K, 20, "remote_cb_reserve_back", func="kernel_main", arg0="cb_r"),
        call(
            K,
            30,
            "remote_cb_push_back_and_write_pages",
            func="kernel_main",
            arg0="cb_r",
        ),
    ]
    out = CbSync().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "CB_RESERVE_PUSH_IMBALANCE", out


# --- object/method CB/NoC API (modern ttnn kernels) -----------------------


@case
def test_cb_sync_method_api_grouped_by_receiver():
    # cb_obj.reserve_back()/push_back() on a CircularBuffer: cb id is the RECEIVER,
    # not arg0 (the count). An imbalance per receiver is flagged; a std::vector
    # push_back must NOT be mistaken for a CB push.
    K = "ttnn/cpp/x/reader.cpp"
    facts = [
        fn("kernel_main", K, 0, 100),
        call(
            K,
            10,
            "reserve_back",
            func="kernel_main",
            arg0="1",
            recv="cb_in0",
            recv_type="CircularBuffer",
        ),
        call(
            K,
            20,
            "reserve_back",
            func="kernel_main",
            arg0="1",
            recv="cb_in0",
            recv_type="CircularBuffer",
        ),
        call(
            K,
            30,
            "push_back",
            func="kernel_main",
            arg0="1",
            recv="cb_in0",
            recv_type="CircularBuffer",
        ),
        # a std::vector push_back — different receiver type, must be ignored
        call(
            K,
            40,
            "push_back",
            func="kernel_main",
            arg0="x",
            recv="vec",
            recv_type="vector<int>",
        ),
        # a DIFFERENT cb, balanced -> no finding for it (per-receiver grouping)
        call(
            K,
            50,
            "wait_front",
            func="kernel_main",
            arg0="1",
            recv="cb_out",
            recv_type="CircularBuffer",
        ),
        call(
            K,
            60,
            "pop_front",
            func="kernel_main",
            arg0="1",
            recv="cb_out",
            recv_type="CircularBuffer",
        ),
    ]
    out = CbSync().run(FactBase("wormhole", facts))
    assert len(out) == 1 and out[0].hint == "CB_RESERVE_PUSH_IMBALANCE", out
    assert "cb_in0" in out[0].kind, out[0].kind  # grouped by the receiver object


@case
def test_noc_sync_method_write_flush_recognized():
    # A Noc-method write-flush (noc.async_write_barrier()) before a free-function
    # noc_semaphore_inc signal must be recognized -> not flagged.
    K = "ttnn/cpp/x/writer.cpp"
    ok = [
        fn("kernel_main", K, 0, 100),
        call(
            K,
            10,
            "async_write_barrier",
            func="kernel_main",
            recv="noc",
            recv_type="Noc",
        ),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", ok)) == []
    # no flush before the signal -> flagged
    bad = [
        fn("kernel_main", K, 0, 100),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", bad))[0].hint == "NOC_SIGNAL_NO_FLUSH"


@case
def test_noc_sync_object_api_signals_recognized():
    # Modern ttnn kernels signal via the Semaphore OBJECT API. A remote signal
    # (mcast or the NoC-carrying up overload) with no preceding write flush must be
    # flagged; the LOCAL up(value)/set(value) forms must NOT be (no NoC, no flush).
    K = "ttnn/cpp/x/writer.cpp"
    # sem.set_multicast(...) with no flush -> flagged (mcast is unambiguously remote)
    mcast = [
        fn("kernel_main", K, 0, 100),
        call(
            K,
            20,
            "set_multicast",
            func="kernel_main",
            recv="sem",
            recv_type="Semaphore",
        ),
    ]
    r = NocSync().run(FactBase("wormhole", mcast))
    assert (
        len(r) == 1
        and r[0].hint == "NOC_SIGNAL_NO_FLUSH"
        and r[0].kind == "noc_signal:mcast"
    )
    # remote sem.up(noc, x, y, v) (argc>=2) with no flush -> flagged
    up_remote = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 20, "up", func="kernel_main", recv="sem", recv_type="Semaphore", argc=5
        ),
    ]
    assert NocSync().run(FactBase("wormhole", up_remote))[0].kind == "noc_signal:inc"
    # LOCAL sem.up(value) (argc==1) is NOT a remote signal -> no finding
    up_local = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 20, "up", func="kernel_main", recv="sem", recv_type="Semaphore", argc=1
        ),
    ]
    assert NocSync().run(FactBase("wormhole", up_local)) == []
    # a flush before the object-API mcast signal clears it
    guarded = [
        fn("kernel_main", K, 0, 100),
        call(
            K,
            10,
            "async_write_barrier",
            func="kernel_main",
            recv="noc",
            recv_type="Noc",
        ),
        call(
            K,
            20,
            "set_multicast",
            func="kernel_main",
            recv="sem",
            recv_type="Semaphore",
        ),
    ]
    assert NocSync().run(FactBase("wormhole", guarded)) == []
    # `up` on a NON-Semaphore receiver is never a signal (guard against false match)
    other = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 20, "up", func="kernel_main", recv="counter", recv_type="Widget", argc=5
        ),
    ]
    assert NocSync().run(FactBase("wormhole", other)) == []


@case
def test_noc_sync_nested_scope_not_double_counted():
    # A signal recorded in an inner (lambda) function is attributed ONCE — by its
    # recorded `function` field — not once per enclosing offset-range. The old
    # fb.functions + facts_in(offset) approach emitted it for BOTH outer and lambda.
    K = "ttnn/cpp/x/w.cpp"
    facts = [
        fn("outer", K, 0, 100),
        fn("outer_lambda", K, 40, 60),  # nested range fully inside outer
        call(K, 50, "noc_semaphore_inc", func="outer_lambda", arg0="sem"),
    ]
    r = NocSync().run(FactBase("wormhole", facts))
    assert len(r) == 1 and r[0].function == "outer_lambda", r


@case
def test_factbase_stray_brace_does_not_eat_following_objects():
    # A stray close-brace / leaked diagnostic between objects must be COUNTED and
    # skipped, never desync the scan and silently drop every following object.
    good = '{"facts": [], "parse_errors": 0}'
    withfact = (
        '{"facts": [{"family":"function","name":"f","file":"a.h",'
        '"off":0,"end_off":9,"line":0}], "parse_errors": 0}'
    )
    text = "}\n" + good + "\nleaked diagnostic line\n" + withfact
    fb = FactBase.from_concatenated_json("wormhole", text)
    assert any(x.get("name") == "f" for x in fb.facts), fb.facts  # later obj survived
    assert fb.parse_errors >= 1  # the garbage was counted, not silent


@case
def test_noc_sync_atomic_multicast_and_relay_unicast():
    K = "ttnn/cpp/x/w.cpp"
    # inc_multicast is an ATOMIC increment (despite the mcast op label) -> a bare
    # writes_flushed does NOT clear it (multicast genuinely needs the ack barrier —
    # departure-order doesn't guarantee all receivers landed); only a barrier clears.
    im_flushed = [
        fn("k", K, 0, 100),
        call(K, 10, "noc_async_writes_flushed", func="k"),
        call(K, 20, "noc_semaphore_inc_multicast", func="k", arg0="sem"),
    ]
    assert (
        NocSync().run(FactBase("wormhole", im_flushed))[0].hint == "NOC_SIGNAL_NO_FLUSH"
    )
    im_barrier = [
        fn("k", K, 0, 100),
        call(K, 10, "noc_async_write_barrier", func="k"),
        call(K, 20, "noc_semaphore_inc_multicast", func="k", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", im_barrier)) == []
    # Semaphore.relay_unicast -> a WRITE credit (set_remote): flagged with no flush,
    # cleared by a bare flushed (it is a write, ordered by any flush).
    ru = [
        fn("k", K, 0, 100),
        call(
            K, 20, "relay_unicast", func="k", recv="sem", recv_type="Semaphore", argc=2
        ),
    ]
    r = NocSync().run(FactBase("wormhole", ru))
    assert len(r) == 1 and r[0].kind == "noc_signal:set", r
    ru_flushed = [
        fn("k", K, 0, 100),
        call(K, 10, "noc_async_writes_flushed", func="k"),
        call(
            K, 20, "relay_unicast", func="k", recv="sem", recv_type="Semaphore", argc=2
        ),
    ]
    assert NocSync().run(FactBase("wormhole", ru_flushed)) == []


@case
def test_cfg_word_unresolved_cowriter_widens():
    # One KNOWN thread (UNPACK) + an unattributable co-writer (llk_io.h -> UNKNOWN
    # thread) writing the SAME Config word -> surfaced as CROSS_THREAD_SHARED_WORD
    # with safety=UNRESOLVED_COWRITER (low-confidence widen), NOT dropped.
    Fu = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"  # UNPACK
    Fx = "tt_llk_wormhole_b0/llk_lib/llk_io.h"  # UNKNOWN thread
    facts = [
        fn("u", Fu, 800, 820),
        fn("x", Fx, 40, 60),
        call(
            Fu,
            810,
            "cfg_reg_rmw_tensix",
            "cfg_reg_rmw_tensix<FIELD_A_ADDR32>",
            func="u",
        ),
        call(
            Fx, 50, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FIELD_B_ADDR32>", func="x"
        ),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"FIELD_A_ADDR32": 5, "FIELD_B_ADDR32": 5}  # same word
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and shared[0].safety == "UNRESOLVED_COWRITER", shared
    # TWO unattributable co-writers (both UNKNOWN thread, token-less file AND function)
    # to the same word -> also WIDENED (a possible cross-thread share the tool can't
    # confirm) with safety=UNRESOLVED_COWRITER, NOT dropped.
    facts2 = [
        fn("x", Fx, 40, 60),
        fn("y", Fx, 70, 90),
        call(
            Fx, 50, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FIELD_A_ADDR32>", func="x"
        ),
        call(
            Fx, 80, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FIELD_B_ADDR32>", func="y"
        ),
    ]
    fb2 = FactBase("wormhole", facts2)
    fb2.addr32 = {"FIELD_A_ADDR32": 5, "FIELD_B_ADDR32": 5}
    shared2 = [
        f for f in CfgWordOverlap().run(fb2) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared2) == 1 and shared2[0].safety == "UNRESOLVED_COWRITER", shared2
    # Real negative control: a SINGLE writer to the word is not a shared word.
    facts3 = [
        fn("x", Fx, 40, 60),
        call(
            Fx, 50, "cfg_reg_rmw_tensix", "cfg_reg_rmw_tensix<FIELD_A_ADDR32>", func="x"
        ),
    ]
    fb3 = FactBase("wormhole", facts3)
    fb3.addr32 = {"FIELD_A_ADDR32": 5}
    assert [
        f for f in CfgWordOverlap().run(fb3) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ] == []


@case
def test_thread_of_fact_function_name_fallback():
    # A token-less file (Quasar common/lib header) falls back to the writing
    # function name — so a cross-function clobber (full-word write in one function,
    # masked sibling in another) there is no longer dropped as UNKNOWN.
    from llkaudit import registry

    assert (
        registry.thread_of_fact(
            {
                "file": "tt_llk_quasar/common/inc/ckernel_trisc_common.h",
                "function": "_set_packer_dest_registers_<PACK1>",
            }
        )
        == "PACK"
    )
    # A file WITH a thread token wins over the function name (WH/BH unaffected).
    assert (
        registry.thread_of_fact(
            {"file": "tt_llk_wormhole_b0/common/inc/cunpack_common.h", "function": "z"}
        )
        == "UNPACK"
    )
    # Token-less file AND token-less function -> still UNKNOWN.
    assert (
        registry.thread_of_fact({"file": "x/generic.h", "function": "helper"})
        == "UNKNOWN"
    )


@case
def test_cb_sync_recognizes_known_wrapper():
    from llkaudit import registry

    assert (
        registry.cb_classify({"name": "cb_push_back_hold_wr_ptr", "arg0": "cb0"})[0]
        == "push"
    )
    assert registry.cb_classify({"name": "cb_wait_fronts", "arg0": "cb0"})[0] == "wait"


@case
def test_cli_changed_file_with_no_facts_marks_degraded():
    # A diff-scoped run whose changed file contributed no facts must be marked
    # degraded — a 0-finding result for it is not "race-free".
    import io
    import json as _json
    import os
    import tempfile
    from contextlib import redirect_stdout

    from llkaudit import cli

    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    with open(path, "w") as f:
        f.write(
            '{"arch":"wormhole","parse_errors":0,"facts":[{"family":"function",'
            '"name":"g","file":"fileA.h","off":0,"end_off":9,"line":0}]}'
        )
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "--arch",
                    "wormhole",
                    "--facts",
                    path,
                    "--checks",
                    "mmio-race",
                    "--changed-files",
                    "fileB.h",
                ]
            )
        out = _json.loads(buf.getvalue())
        assert rc == 0
        assert "degraded" in out and any("fileB.h" in d for d in out["degraded"]), out
    finally:
        os.remove(path)


@case
def test_reconfig_partial_math_drain():
    # A MATH reconfig fully clears only when BOTH engines (FPU=MATH, SFPU=WAIT_SFPU/
    # SFPU1) are drained; draining only one -> PARTIAL_MATH_DRAIN (code-dependent,
    # low-confidence) rather than a silent clear (false negative) or a hard flag.
    F = "tt_llk_wormhole_b0/common/inc/cmath_common.h"  # MATH thread
    W = "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>"

    def run_with(stall_text):
        facts = [
            fn("_llk_math_reconfig_data_format_", F, 0, 100),
            macro(
                F,
                10,
                "TTI_STALLWAIT",
                stall_text,
                func="_llk_math_reconfig_data_format_",
            ),
            call(
                F, 20, "cfg_reg_rmw_tensix", W, func="_llk_math_reconfig_data_format_"
            ),
        ]
        return ReconfigStall().run(FactBase("wormhole", facts))

    assert (
        run_with(
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::WAIT_SFPU)"
        )
        == []
    )
    assert (
        run_with("TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::SFPU1)")
        == []
    )  # SFPU1 spelling
    r = run_with("TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH)")  # FPU only
    assert len(r) == 1 and r[0].hint == "PARTIAL_MATH_DRAIN", r
    r = run_with("TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU)")  # SFPU only
    assert len(r) == 1 and r[0].hint == "PARTIAL_MATH_DRAIN", r
    # no stall at all -> the definite NO_UNIT_DRAIN, not the low-confidence partial
    facts = [
        fn("_llk_math_reconfig_data_format_", F, 0, 100),
        call(F, 20, "cfg_reg_rmw_tensix", W, func="_llk_math_reconfig_data_format_"),
    ]
    r = ReconfigStall().run(FactBase("wormhole", facts))
    assert len(r) == 1 and r[0].hint == "NO_UNIT_DRAIN", r


@case
def test_stallwait_operand_quasar_4operand():
    # Quasar's TTI_STALLWAIT is 4-operand: the wait condition spans the last three
    # operands (operand 2 is often 0). WH/BH are 2-operand. stallwait_wait_operand
    # must return ALL wait_res operands so the Quasar drain token is seen.
    from llkaudit import registry as r

    q = "TTI_STALLWAIT(p_stall::STALL_CFG, 0, p_stall::MATH, p_stall::WAIT_SFPU)"
    w = "TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::MATH)"
    assert r.condition_drains_unit(
        r.stallwait_wait_operand(q), r.DRAIN_UNIT_TOKENS["MATH"]
    )
    assert r.condition_drains_unit(
        r.stallwait_wait_operand(w), r.DRAIN_UNIT_TOKENS["MATH"]
    )
    # stall_res (operand 1) is NOT the drain condition: STALL_UNPACK must not read
    # as an UNPACK drain.
    assert not r.condition_drains_unit(
        r.stallwait_wait_operand(w), r.DRAIN_UNIT_TOKENS["UNPACK"]
    )
    # Quasar per-packer tokens are recognized (word-boundary: PACK0 != PACK).
    qp = "TTI_STALLWAIT(p_stall::STALL_CFG, 0, 0, p_stall::PACK1)"
    assert r.condition_drains_unit(
        r.stallwait_wait_operand(qp), r.DRAIN_UNIT_TOKENS["PACK"]
    )


@case
def test_cfgshiftmask_is_ordered_config_write():
    # Quasar TTI_CFGSHIFTMASK(CfgRegAddr, ...) is a config RMW write — classify_macro
    # must treat it as an ordered_write (so cfg-word folds it into the shared-word
    # map and reconfig-stall requires a drain before it).
    from llkaudit import registry

    assert registry.classify_macro("TTI_CFGSHIFTMASK") == "ordered_write"
    assert "CFGSHIFTMASK" in registry.RECONFIG_WRITE_MACRO_SUBSTR


@case
def test_noc_sync_posted_flush_only():
    from llkaudit import registry

    K = "ttnn/cpp/x/writer_l1.cpp"
    # noc_async_posted_writes_flushed is recognized as a flush, but classified
    # "posted" (drains only the posted HW counter) — distinct from a real flush.
    assert (
        registry.noc_flush_kind(call(K, 0, "noc_async_posted_writes_flushed"))
        == "posted"
    )
    assert (
        registry.noc_flush_kind(
            call(K, 0, "async_posted_writes_flushed", recv_type="Noc")
        )
        == "posted"
    )
    # A posted flush is a no-op for a NON-posted write/inc, so it must NOT clear a
    # credit: the atomic inc is still flagged and TAGGED POSTED_FLUSH_ONLY (skill
    # confirms the write's posted-ness), NOT silently cleared.
    atomic = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_posted_writes_flushed", func="kernel_main"),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    r = NocSync().run(FactBase("wormhole", atomic))
    assert len(r) == 1 and r[0].hint == "NOC_SIGNAL_NO_FLUSH", r
    assert r[0].safety == "POSTED_FLUSH_ONLY", r
    # Same for a WRITE credit (set_remote): a posted flush does not clear it either.
    write = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_posted_writes_flushed", func="kernel_main"),
        call(K, 20, "noc_semaphore_set_remote", func="kernel_main", arg0="sem"),
    ]
    rw = NocSync().run(FactBase("wormhole", write))
    assert len(rw) == 1 and rw[0].safety == "POSTED_FLUSH_ONLY", rw
    # REGRESSION: a real (non-posted) writes_flushed STILL clears a write credit — the
    # posted variant must not have narrowed/widened what clears a write credit.
    ok = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_writes_flushed", func="kernel_main"),
        call(K, 20, "noc_semaphore_set_remote", func="kernel_main", arg0="sem"),
    ]
    assert NocSync().run(FactBase("wormhole", ok)) == []
    # When BOTH a posted flush and a real writes_flushed precede an atomic inc, the
    # non-posted flushed wins the tag (FLUSH_NOT_BARRIER), not POSTED_FLUSH_ONLY.
    both = [
        fn("kernel_main", K, 0, 100),
        call(K, 5, "noc_async_posted_writes_flushed", func="kernel_main"),
        call(K, 10, "noc_async_writes_flushed", func="kernel_main"),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
    ]
    rb = NocSync().run(FactBase("wormhole", both))
    assert len(rb) == 1 and rb[0].safety == "FLUSH_NOT_BARRIER", rb


@case
def test_capture_tu_ledger_one_row_per_tu():
    # capture.tu_ledger_status must emit EXACTLY ONE ledger row per TU: a host leak is
    # FOLDED into the single status (never a second row -> no coverage-denominator
    # double-count), and the marker must LEAD the status so bootstrap.sh's HOLE grep
    # (anchored at the '[') still trips AND the tripwire TU is not counted as clean "ok".
    import re

    kt_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_tier"
    )
    sys.path.insert(0, kt_dir)
    import capture

    dev = {"file": "ttnn/cpp/x/kernels/reader.cpp"}  # device kernel surface
    host = {"file": "tt_metal/impl/buffers/semaphore.hpp"}  # host tree
    # Single-source the HOLE-marker pattern from bootstrap.sh's actual `grep -cE` rather
    # than redeclaring it here: a mirrored copy DRIFTS — dropping a marker from
    # bootstrap.sh would still pass a hardcoded copy, silently disabling hole detection.
    # Extracting the shell's own pattern makes such a drop break THIS test.
    with open(os.path.join(kt_dir, "bootstrap.sh")) as fh:
        _bs = re.search(r"HOLES=\$\(grep -cE '([^']*)'", fh.read())
    assert (
        _bs
    ), "no HOLE-marker `HOLES=$(grep -cE ...)` in bootstrap.sh (test/shell drift)"
    HOLE = re.compile(_bs.group(1))

    # clean TU: one "ok" row, all facts kept.
    kept, status, nf, hl = capture.tu_ledger_status([dev, dev], 0)
    assert status == "ok" and nf == 2 and hl == [], (status, nf, hl)
    assert status.startswith("ok") and not HOLE.search(f"[{status:16}]")

    # host leak WITH surviving device facts: ONE row, marker LEADS, device fact KEPT
    # (the bare-`continue` trap: those facts must not be dropped), NOT counted as "ok",
    # and the bootstrap HOLE grep still matches.
    kept, status, nf, hl = capture.tu_ledger_status([dev, host], 0)
    assert len(hl) == 1, hl
    assert nf == 1 and kept == [dev], (nf, kept)  # device fact survived
    assert status.startswith("HOST-LEAK="), status  # leads so the grep + non-ok
    assert not status.startswith("ok")
    assert HOLE.search(f"[{status:16}]"), status  # bootstrap still detects the hole

    # host leak with NO surviving device fact: still ONE row, still hole-detected.
    kept, status, nf, hl = capture.tu_ledger_status([host], 0)
    assert nf == 0 and status.startswith("HOST-LEAK=") and ":nonkernel" in status
    assert HOLE.search(f"[{status:16}]"), status

    # PARSE-HOLE: parsed WITH errors and kept ZERO kernel facts. A kernel TU whose facts
    # were lost to those errors is indistinguishable from a real non-kernel TU, and no
    # envelope is written for nf==0 (so the audit JSON's `parse_errors` never sees them)
    # -> the ledger is the only signal, so the marker must LEAD and trip the HOLE grep.
    # Without this, `ok(parse_errors):nonkernel` counted as clean and one other
    # fact-contributing TU made the whole run read as an all-clear.
    kept, status, nf, hl = capture.tu_ledger_status([], 3)
    assert nf == 0 and kept == [] and hl == []
    assert status.startswith("PARSE-HOLE:"), status
    assert not status.startswith("ok")  # excluded from the `ok/N parsed` headline
    assert HOLE.search(f"[{status:16}]"), status

    # ...and the underlying diagnosis is preserved, not replaced by the marker.
    assert "ok(parse_errors)" in status and ":nonkernel" in status, status

    # A TU whose facts were all DROPPED as non-kernel-surface under parse errors is the
    # same hole (0 kept, errors present) — the drop count must not mask it.
    kept, status, nf, hl = capture.tu_ledger_status([{"file": "x/ckernels/y.h"}], 1)
    assert nf == 0 and status.startswith("PARSE-HOLE:") and ":drop=1" in status, status
    assert HOLE.search(f"[{status:16}]"), status

    # DELIBERATELY NOT a hole: parse errors WITH surviving facts. That envelope IS
    # written, so its parse_errors are summed into the audit JSON's top-level
    # `parse_errors`. Marking it would flag nearly every TU and drown the signal.
    kept, status, nf, hl = capture.tu_ledger_status([dev], 5)
    assert nf == 1 and status == "ok(parse_errors)", status
    assert not HOLE.search(f"[{status:16}]"), status

    # DELIBERATELY NOT a hole: a clean parse that legitimately holds no kernel facts
    # (e.g. a pure-library TU) — 0 errors, so nothing was lost.
    kept, status, nf, hl = capture.tu_ledger_status([], 0)
    assert nf == 0 and status == "ok:nonkernel", status
    assert not HOLE.search(f"[{status:16}]"), status

    # The hole predicate must be the exact negation of the one behind the
    # "ok(parse_errors)" label, so the two can never disagree: whenever the status claims
    # parse errors, the row is also counted as a hole. A JSON-null parse_errors is the
    # one value that tells `pe != 0` apart from a truthiness test (None is falsy but
    # != 0), and claiming parse errors while skipping the marker is the unsafe direction.
    kept, status, nf, hl = capture.tu_ledger_status([], None)
    assert "ok(parse_errors)" in status, status
    assert status.startswith("PARSE-HOLE:"), status
    assert HOLE.search(f"[{status:16}]"), status

    # Both tripwires at once: one row, both markers retained, hole still detected.
    kept, status, nf, hl = capture.tu_ledger_status([host], 2)
    assert nf == 0 and len(hl) == 1
    assert status.startswith("HOST-LEAK=") and "PARSE-HOLE:" in status, status
    assert not status.startswith("ok")
    assert HOLE.search(f"[{status:16}]"), status


@case
def test_kernel_surface_filter():
    # capture.in_kernel_surface: JIT/op kernels + '<prefix>_kernels/' trees are KEPT;
    # LLK 'ckernels/' primitive defs, hw/inc/api, sfpi STL, tt-llk are DROPPED. This
    # is the fix that lets the kernel tier reach models/.../unified_kernels/ — which
    # a plain '/kernels/' substring silently drops (no underscore-before match).
    kt_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_tier"
    )
    sys.path.insert(0, kt_dir)
    import capture

    keep = [
        "ttnn/cpp/ttnn/operations/ccl/reduce_to_root/device/kernels/root.cpp",
        "ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/dataflow/r.cpp",
        "models/demos/deepseek_v3_b1/unified_kernels/matmul_expert.hpp",
        "tt_metal/kernels/dataflow/blank.cpp",
        # DEVICE dispatch/prefetch kernels live UNDER tt_metal/impl/ but ARE device
        # code (JIT-compiled, run on the RISC cores) — must be kept, not host-dropped.
        "tt_metal/impl/dispatch/kernels/cq_dispatch.cpp",
        "tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp",
    ]
    drop = [
        "tt_metal/hw/ckernels/wormhole_b0/metal/common/chlkc_unpack.h",
        "tt_metal/hw/inc/api/dataflow/dataflow_api.h",
        "runtime/sfpi/include/sfpi.h",
        "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h",
        # HOST Semaphore — must be excluded so it can't be conflated with the
        # device Semaphore (name-only recv_type match); the tool is device-only.
        "tt_metal/impl/buffers/semaphore.hpp",
    ]
    for p in keep:
        assert capture.in_kernel_surface(p), ("KEEP", p)
    for p in drop:
        assert not capture.in_kernel_surface(p), ("DROP", p)
    # HOST trees are recognized as host (the device-only tripwire in the merge loop):
    # a host-tree fact that ever leaked past the scope filter is dropped + flagged.
    assert capture.is_host_path("tt_metal/impl/buffers/semaphore.hpp"), "host impl"
    assert not capture.is_host_path(
        "ttnn/cpp/ttnn/operations/ccl/reduce_to_root/device/kernels/root.cpp"
    ), "device kernel is not host"
    # REGRESSION (H1): a DEVICE kernel under a host tree (tt_metal/impl/.../kernels/)
    # is NOT host — in_kernel_surface wins, so the host-leak pass must not drop it.
    for dev_under_impl in (
        "tt_metal/impl/dispatch/kernels/cq_dispatch.cpp",
        "tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp",
    ):
        assert not capture.is_host_path(dev_under_impl), (
            "device-under-impl",
            dev_under_impl,
        )
    # REGRESSION (C): the host tt::tt_metal::Kernel management tree lives DIRECTLY under
    # impl/ (tt_metal/impl/kernels/) and ALSO contains '/kernels/', so the H1 yield would
    # wrongly admit it as device unless the host-exception catches it first. It is host.
    for host_kernel_mgmt in (
        "tt_metal/impl/kernels/kernel.cpp",
        "tt_metal/impl/kernels/kernel.hpp",
        "tt_metal/impl/kernels/kernel_source.hpp",
    ):
        assert capture.is_host_path(host_kernel_mgmt), (
            "host-kernel-mgmt",
            host_kernel_mgmt,
        )
    # ...but the device subsystem-kernel trees (a segment between impl/ and kernels/) and
    # the fabric device kernels stay DEVICE — the exception must not over-reach.
    for still_device in (
        "tt_metal/impl/dispatch/kernels/cq_dispatch.cpp",
        "tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp",
        "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
    ):
        assert not capture.is_host_path(still_device), ("still-device", still_device)


@case
def test_cmd_is_device_kernel_classification():
    # Authoritative device/host signal: jit_build's own markers (the riscv-tt-elf
    # toolchain and -DTENSIX_FIRMWARE, both set env-level for EVERY device kernel),
    # NOT the file path. Recall-safe: EITHER marker classifies device.
    kt_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_tier"
    )
    sys.path.insert(0, kt_dir)
    import capture

    def parse_defs(cmd):
        _, _, _, defs = capture._parse_cmd(cmd)
        return defs

    # a real device-kernel command: riscv toolchain + -DTENSIX_FIRMWARE
    dev = "cd /b && riscv-tt-elf-g++ -DTENSIX_FIRMWARE -DKERNEL_BUILD -I. brisck.cc -o brisck.o"
    assert capture.cmd_is_device_kernel(dev, parse_defs(dev)) is True
    # toolchain present but no TENSIX_FIRMWARE in defs -> still device (either marker)
    tc_only = "cd /b && riscv-tt-elf-g++ -I. k.cc -o k.o"
    assert capture.cmd_is_device_kernel(tc_only, parse_defs(tc_only)) is True
    # define present but a non-riscv command spelling -> still device
    def_only = "cd /b && some-g++ -DTENSIX_FIRMWARE -I. k.cc -o k.o"
    assert capture.cmd_is_device_kernel(def_only, parse_defs(def_only)) is True
    # ccache-wrapped device command still contains the toolchain -> device
    cc = "cd /b && ccache riscv-tt-elf-g++ -DTENSIX_FIRMWARE k.cc -o k.o"
    assert capture.cmd_is_device_kernel(cc, parse_defs(cc)) is True
    # -DTENSIX_FIRMWARE=1 value form -> device (startswith)
    val = "cd /b && riscvx -DTENSIX_FIRMWARE=1 k.cc"
    assert (
        capture.cmd_is_device_kernel(
            "cd /b && x-g++ -DTENSIX_FIRMWARE=1 k.cc", parse_defs(val)
        )
        is True
    )
    # HOST command: x86 g++, no device markers -> NOT a device kernel (skipped at capture)
    host = (
        "cd /b && /usr/bin/g++ -DFMT_HEADER_ONLY -I/usr/include kernel.cpp -o kernel.o"
    )
    assert capture.cmd_is_device_kernel(host, parse_defs(host)) is False


@case
def test_parse_cmd_both_log_formats():
    # jit_build logs a shell-free `fmt::join(argv," ")` — no `cd <dir> &&` prefix, the
    # build dir only in `-o`. Pinning just the legacy shape let the tier silently stop
    # capturing: every TU skipped while the suite stayed green.
    kt_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_tier"
    )
    sys.path.insert(0, kt_dir)
    import capture

    new = (
        "/sfpi/bin/riscv-tt-elf-g++ -O3 -I. -DTENSIX_FIRMWARE -c "
        "-o /home/u/.cache/ttm/ab/brisc/brisc.o /repo/kernel.cpp -MF /x/brisc.d"
    )
    cwd, src, incs, defs = capture._parse_cmd(new)
    assert cwd == "/home/u/.cache/ttm/ab/brisc", cwd
    assert (src, incs, defs) == ("/repo/kernel.cpp", ["-I."], ["-DTENSIX_FIRMWARE"])

    # legacy shape still works; the cd prefix wins over the -o dirname
    old = "cd /b && riscv-tt-elf-g++ -I. -c -o brisc.o k.cpp -MF brisc.d"
    assert capture._parse_cmd(old)[0] == "/b"

    # defines carry LITERAL quotes and must round-trip; shell-splitting strips them
    argv = [
        '-DFULL_KERNEL_NAME="ttnn_binary/reader"',
        '-DKERNEL_COMPILE_TIME_ARG_MAP={"cb",1},',
    ]
    _, _, _, defs = capture._parse_cmd(
        "riscv-tt-elf-g++ " + " ".join(argv) + " -c -o /d/k.o /s/k.cpp"
    )
    assert defs == argv, defs

    # a joined -o carrying no directory must not end the scan before the real -o
    stray = "riscv-tt-elf-g++ -ok.o -c -o /home/u/.cache/ttm/cd/nc/k.o k.cpp"
    assert capture._parse_cmd(stray)[0] == "/home/u/.cache/ttm/cd/nc", stray


@case
def test_noc_atomic_exit():
    K = "ttnn/cpp/x/writer_fused.cpp"
    # A remote atomic (Semaphore.up, argc>=2) is the last NoC op in kernel_main with
    # no following noc_async_atomic_barrier -> in-flight atomic at exit -> flagged.
    bad = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 10, "noc_async_write_barrier", func="kernel_main"
        ),  # drains WRITES only
        call(
            K, 20, "up", func="kernel_main", recv="sem", recv_type="Semaphore", argc=4
        ),
    ]
    r = NocAtomicExit().run(FactBase("wormhole", bad))
    assert len(r) == 1 and r[0].hint == "NO_ATOMIC_BARRIER_AT_EXIT", r
    # An atomic barrier AFTER the last atomic drains it -> cleared.
    ok = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 20, "up", func="kernel_main", recv="sem", recv_type="Semaphore", argc=4
        ),
        call(K, 30, "async_atomic_barrier", func="kernel_main", recv_type="Noc"),
    ]
    assert NocAtomicExit().run(FactBase("wormhole", ok)) == []
    # A WRITE barrier does NOT drain the atomic counter -> still flagged (regression:
    # noc_async_write_barrier must not be mistaken for an atomic drain).
    wb = [
        fn("kernel_main", K, 0, 100),
        call(K, 20, "noc_semaphore_inc", func="kernel_main", arg0="sem"),
        call(K, 30, "noc_async_write_barrier", func="kernel_main"),  # wrong barrier
    ]
    assert NocAtomicExit().run(FactBase("wormhole", wb))[0].hint == (
        "NO_ATOMIC_BARRIER_AT_EXIT"
    )
    # Only kernel_main is scoped — a helper ending in an atomic is not flagged.
    helper = [
        fn("send_signal", K, 0, 100),
        call(K, 20, "noc_semaphore_inc", func="send_signal", arg0="sem"),
    ]
    assert NocAtomicExit().run(FactBase("wormhole", helper)) == []


@case
def test_noc_raw_atomic_increment_recognized():
    # A kernel that posts its credit via the RAW remote-atomic form (the low-level
    # call noc_semaphore_inc itself lowers to; used directly by dispatch/prefetch fast
    # paths) must be recognized as an atomic credit — otherwise noc-sync and
    # noc-atomic-exit silently miss it (a false negative).
    from llkaudit import registry

    for nm in ("noc_atomic_increment", "noc_fast_atomic_increment"):
        assert registry.noc_op(nm) == "inc", nm
        assert registry.noc_signal_is_atomic({"name": nm}) is True, nm
    # end-to-end: a raw atomic left in flight at kernel exit is flagged.
    K = "tt_metal/impl/dispatch/kernels/cq_dispatch.cpp"
    bad = [
        fn("kernel_main", K, 0, 100),
        call(K, 20, "noc_fast_atomic_increment", func="kernel_main", arg0="sem"),
    ]
    r = NocAtomicExit().run(FactBase("wormhole", bad))
    assert len(r) == 1 and r[0].hint == "NO_ATOMIC_BARRIER_AT_EXIT", r


@case
def test_noc_read_barrier():
    K = "ttnn/cpp/x/reader.cpp"
    # read then consume (cb_push_back) with NO read-barrier between -> flagged.
    bad = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_read", func="kernel_main", arg0="src"),
        call(K, 20, "cb_push_back", func="kernel_main", arg0="cb0"),
        call(K, 30, "noc_async_read_barrier", func="kernel_main"),  # too late
    ]
    r = NocReadBarrier().run(FactBase("wormhole", bad))
    assert len(r) == 1 and r[0].hint == "READ_CONSUMED_BEFORE_BARRIER", r
    # #1's shape: read forwarded by tt_memmove before the (deferred) barrier.
    memmove = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_read", func="kernel_main", arg0="pkt"),
        call(K, 20, "tt_memmove", func="kernel_main", arg0="pkt"),
        call(K, 40, "noc_async_read_barrier", func="kernel_main"),
    ]
    assert (
        NocReadBarrier().run(FactBase("wormhole", memmove))[0].hint
        == "READ_CONSUMED_BEFORE_BARRIER"
    )
    # Correct idiom: read; barrier; consume -> safe (consumer after the barrier).
    ok = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_read", func="kernel_main", arg0="src"),
        call(K, 20, "noc_async_read_barrier", func="kernel_main"),
        call(K, 30, "cb_push_back", func="kernel_main", arg0="cb0"),
    ]
    assert NocReadBarrier().run(FactBase("wormhole", ok)) == []
    # BATCH-then-drain: read; read; barrier; consume; consume -> safe (both consumers
    # fall after each read's next barrier).
    batch = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_read", func="kernel_main", arg0="a"),
        call(K, 15, "noc_async_read", func="kernel_main", arg0="b"),
        call(K, 20, "noc_async_read_barrier", func="kernel_main"),
        call(K, 30, "cb_push_back", func="kernel_main", arg0="cb0"),
        call(K, 35, "cb_push_back", func="kernel_main", arg0="cb1"),
    ]
    assert NocReadBarrier().run(FactBase("wormhole", batch)) == []


@case
def test_noc_full_barrier_drains_all_counters():
    # noc_async_full_barrier (free fn) / .async_full_barrier (Noc method) drains reads +
    # non-posted writes + non-posted atomics (dataflow_api.h) — a strict superset of every
    # barrier, so it must satisfy the write-commit, atomic, AND read drains.
    from llkaudit import registry as r

    for f in (
        {"name": "noc_async_full_barrier"},
        {"name": "async_full_barrier", "recv_type": "Noc"},
    ):
        assert r.noc_op_of(f) == "flush", f
        assert r.noc_flush_kind(f) == "barrier", f  # committed, not merely departed
        assert r.noc_is_atomic_barrier(f) is True, f
        assert r.noc_is_read_barrier(f) is True, f
    # the object-method form is TYPE-gated: a `.async_full_barrier()` on a non-Noc
    # receiver must NOT match (mirrors the other Noc-method predicates).
    foo = {"name": "async_full_barrier", "recv_type": "Foo"}
    assert r.noc_is_atomic_barrier(foo) is False
    assert r.noc_is_read_barrier(foo) is False

    K = "ttnn/cpp/x/quasar_reader.cpp"
    # end-to-end: a full barrier after a terminal atomic drains it -> NOT flagged.
    ok_atomic = [
        fn("kernel_main", K, 0, 100),
        call(
            K, 20, "up", func="kernel_main", recv="sem", recv_type="Semaphore", argc=4
        ),
        call(K, 30, "async_full_barrier", func="kernel_main", recv_type="Noc"),
    ]
    assert NocAtomicExit().run(FactBase("wormhole", ok_atomic)) == []
    # end-to-end: read; full_barrier; consume -> the full barrier drains the read -> safe.
    ok_read = [
        fn("kernel_main", K, 0, 100),
        call(K, 10, "noc_async_read", func="kernel_main", arg0="src"),
        call(K, 20, "noc_async_full_barrier", func="kernel_main"),
        call(K, 30, "cb_push_back", func="kernel_main", arg0="cb0"),
    ]
    assert NocReadBarrier().run(FactBase("wormhole", ok_read)) == []


def pr_read(file, off, producer, func="", prov="call"):
    # a pointer_read fact (volatile-pointer read inside a loop) as the extractor emits.
    return {
        "family": "pointer_read",
        "file": file,
        "off": off,
        "line": off,
        "function": func,
        "op": "read",
        "provenance_kind": prov,
        "producer": producer,
        "index_text": "",
    }


@case
def test_noc_l1_invalidate():
    K = "ttnn/cpp/x/writer_dispatch.cpp"
    # BH: a hand-rolled semaphore poll (get_semaphore provenance) with NO
    # invalidate_l1_cache -> stale-cache candidate.
    bad = [
        fn("kernel_main", K, 0, 100),
        pr_read(K, 30, "get_semaphore", func="kernel_main"),
    ]
    r = NocL1Invalidate().run(FactBase("blackhole", bad))
    assert len(r) == 1 and r[0].hint == "MISSING_L1_INVALIDATE", r
    # BH: same poll but the function invalidates the L1 cache -> cleared.
    ok = bad + [call(K, 40, "invalidate_l1_cache", func="kernel_main")]
    assert NocL1Invalidate().run(FactBase("blackhole", ok)) == []
    # WH: the write-through L1 read cache is BH-specific -> never flagged on WH.
    assert NocL1Invalidate().run(FactBase("wormhole", bad)) == []
    # BH: an LLK-style spin-wait — volatile poll whose provenance is NOT get_semaphore
    # AND the function issues no NoC ops -> scoped OUT (a local status-reg poll, not a
    # remote L1 flag), so NOT flagged. This is why the check is empty over tt-llk.
    llk = [
        fn("wait", K, 0, 100),
        pr_read(K, 30, "get_cfg_pointer", func="wait"),
    ]
    assert NocL1Invalidate().run(FactBase("blackhole", llk)) == []
    # BH: a non-semaphore poll but the function DOES issue NoC ops (dataflow kernel)
    # -> in scope, flagged.
    nocfn = [
        fn("kernel_main", K, 0, 100),
        pr_read(K, 30, "cast:route_info", func="kernel_main", prov="cast"),
        call(K, 40, "noc_async_read", func="kernel_main", arg0="src"),
    ]
    assert (
        NocL1Invalidate().run(FactBase("blackhole", nocfn))[0].hint
        == "MISSING_L1_INVALIDATE"
    )


@case
def test_cfg_word_runtime_offset_surfaces_unresolved():
    # cfg[FIELD_ADDR32 + i] (runtime/loop offset): the BASE word is still recorded,
    # but the span beyond it is unknowable -> ALSO surfaced UNRESOLVED, not silently
    # reduced to the base word.
    F = "tt_llk_wormhole_b0/common/inc/cpack_common.h"
    facts = [
        fn("_llk_pack_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "FIELD_ADDR32 + i", func="_llk_pack_"),
    ]
    fb = FactBase("wormhole", facts)
    fb.addr32 = {"FIELD_ADDR32": 7}
    out = CfgWordOverlap().run(fb)
    assert any(
        f.hint == "UNRESOLVED" and "runtime offset" in f.detail for f in out
    ), out
    # a LITERAL offset is fully resolved -> NO runtime-offset UNRESOLVED
    facts2 = [
        fn("_llk_pack_", F, 100, 200),
        pw(F, 110, "get_cfg_pointer", "FIELD_ADDR32 + 2", func="_llk_pack_"),
    ]
    fb2 = FactBase("wormhole", facts2)
    fb2.addr32 = {"FIELD_ADDR32": 7}
    assert not any("runtime offset" in f.detail for f in CfgWordOverlap().run(fb2))


@case
def test_resolve_word_signed_literal_offset():
    # A NEGATIVE literal offset `FIELD_ADDR32 - N` must resolve to base-N, symmetric
    # with `+ N` -> base+N — NOT silently reduce to the base word (that would drop a
    # real shared-word overlap at base-N). A non-literal signed offset (`- i`) still
    # routes to has_runtime_word_offset -> UNRESOLVED, not a base-word reduction.
    from llkaudit import registry

    a = {"FIELD_ADDR32": 7}
    assert registry.resolve_word("cfg[FIELD_ADDR32]", a) == (7, "FIELD_ADDR32")
    assert registry.resolve_word("cfg[FIELD_ADDR32 + 2]", a) == (9, "FIELD_ADDR32")
    assert registry.resolve_word("cfg[FIELD_ADDR32 - 2]", a) == (5, "FIELD_ADDR32")
    assert registry.resolve_word("cfg[FIELD_ADDR32 - 0x2]", a) == (5, "FIELD_ADDR32")
    # a runtime (non-literal) signed offset is NOT a literal reduction:
    assert registry.has_runtime_word_offset("cfg[FIELD_ADDR32 - i]")
    assert not registry.has_runtime_word_offset("cfg[FIELD_ADDR32 - 2]")
    assert not registry.has_runtime_word_offset("cfg[FIELD_ADDR32 + 2]")


@case
def test_cfg_word_drift_producer_surfaces_unresolved():
    # A renamed/unrecognized producer whose NAME looks like a cfg accessor
    # (get_cfg_pointer_v2) -> UNRESOLVED signature-drift guard, not a silent drop.
    F = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    drift = [
        fn("_llk_unpack_", F, 0, 100),
        pw(F, 10, "get_cfg_pointer_v2", "SOME_ADDR32", func="_llk_unpack_"),
    ]
    out = CfgWordOverlap().run(FactBase("wormhole", drift))
    assert any(
        f.hint == "UNRESOLVED" and "unrecognized cfg-space producer" in f.detail
        for f in out
    ), out
    # a genuinely non-cfg data producer (no cfg-ish token) is STILL dropped — no flood.
    data = [
        fn("_llk_unpack_", F, 0, 100),
        pw(F, 10, "get_tile_ptr", "SOME_ADDR32", func="_llk_unpack_"),
    ]
    assert CfgWordOverlap().run(FactBase("wormhole", data)) == []


@case
def test_cfg_word_explicit_mask_operand_overrides_field_mask():
    # cfg_reg_rmw_tensix<FIELD_B_ADDR32, 0, 0xffffffff> writes the WHOLE word — the
    # explicit 3rd operand (0xffffffff), NOT the narrow field _MASK, is the true mask.
    # Thread A masks a disjoint field; thread B uses the full-word operand -> the word
    # is POTENTIAL_CLOBBER. (Field-only masking would call 0x0F vs 0xF0 disjoint = SAFE
    # — the exact under-report the fix closes.)
    Fa = "tt_llk_wormhole_b0/llk_lib/llk_math_x.h"  # MATH
    Fb = "tt_llk_wormhole_b0/llk_lib/llk_pack_x.h"  # PACK
    base = [
        fn("_llk_math_", Fa, 0, 50),
        fn("_llk_pack_", Fb, 0, 50),
        call(
            Fa,
            10,
            "cfg_reg_rmw_tensix",
            text="cfg_reg_rmw_tensix<FIELD_A_RMW>",
            func="_llk_math_",
        ),
    ]
    defines = {
        "FIELD_A_ADDR32": 5,
        "FIELD_A_MASK": 0x0F,
        "FIELD_B_ADDR32": 5,
        "FIELD_B_MASK": 0xF0,
    }
    explicit = base + [
        call(
            Fb,
            10,
            "cfg_reg_rmw_tensix",
            text="cfg_reg_rmw_tensix<FIELD_B_ADDR32, 0, 0xffffffff>",
            func="_llk_pack_",
        )
    ]
    fb = FactBase("wormhole", explicit)
    fb.addr32 = dict(defines)
    shared = [
        f for f in CfgWordOverlap().run(fb) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared) == 1 and shared[0].safety == "POTENTIAL_CLOBBER", shared
    # Control: thread B via the NARROW field mask (composite <FIELD_B_RMW>) instead ->
    # 0x0F vs 0xF0 disjoint -> SAFE_BY_MASKING (proves the flip is due to the operand).
    composite = base + [
        call(
            Fb,
            10,
            "cfg_reg_rmw_tensix",
            text="cfg_reg_rmw_tensix<FIELD_B_RMW>",
            func="_llk_pack_",
        )
    ]
    fb2 = FactBase("wormhole", composite)
    fb2.addr32 = dict(defines)
    shared2 = [
        f for f in CfgWordOverlap().run(fb2) if f.hint == "CROSS_THREAD_SHARED_WORD"
    ]
    assert len(shared2) == 1 and shared2[0].safety == "SAFE_BY_MASKING", shared2


@case
def test_dedup_merge_prefers_resolved_duplicate():
    # One object-API call site captured by 2 TUs: one resolved recv_type/argc, the
    # other (dependent parse) did not. from_objects must MERGE to keep the RESOLVED
    # values regardless of order — first-win would drop them and silently disable
    # cb_classify / noc_signal_is_atomic on the surviving empty copy.
    K = "ttnn/cpp/x/w.cpp"
    empty = {
        "family": "call",
        "file": K,
        "off": 20,
        "line": 20,
        "function": "m",
        "name": "push_back",
        "text": "cb.push_back",
        "arg0": "1",
        "recv": "cb",
        "recv_type": "",
        "argc": -1,
    }
    resolved = {**empty, "recv_type": "CircularBuffer", "argc": 1}
    for order in ([empty, resolved], [resolved, empty]):
        fb = FactBase.from_objects(
            "wormhole", [{"arch": "wormhole", "parse_errors": 0, "facts": order}]
        )
        s = [x for x in fb.facts if x.get("name") == "push_back"]
        assert len(s) == 1, (order, s)
        assert s[0]["recv_type"] == "CircularBuffer" and s[0]["argc"] == 1, (order, s)


@case
def test_factbase_reattributes_facts_after_extent_repair():
    # A partial parse can drop a function's end location so its end_off collapses to
    # its begin; the C++ then stamps the body facts' `function` from the un-repaired
    # (zero-width) range, leaving them with "" — and the function-keyed grouping
    # checkers (cb/noc*/semaphore) lump every such fact into one "?" bucket where a
    # real per-function imbalance cancels (a false negative). The constructor repairs
    # each collapsed extent to the next function's start, then RE-ATTRIBUTES every
    # fact from the repaired enclosing() so those checkers see the true owner.
    facts = [
        {
            "family": "function",
            "file": "f.h",
            "off": 100,
            "end_off": 100,
            "name": "writer_A",
        },
        {
            "family": "function",
            "file": "f.h",
            "off": 200,
            "end_off": 200,
            "name": "writer_B",
        },
        {
            "family": "pointer_write",
            "file": "f.h",
            "off": 150,
            "function": "",
            "name": "cfg",
        },
        {
            "family": "pointer_write",
            "file": "f.h",
            "off": 250,
            "function": "",
            "name": "cfg",
        },
    ]
    fb = FactBase("wormhole", facts)
    got = {f["off"]: f["function"] for f in fb.facts if f["family"] == "pointer_write"}
    assert got == {150: "writer_A", 250: "writer_B"}, got
    # A genuine file-scope fact (no enclosing function) must be left untouched, and a
    # fact the C++ already attributed correctly must not change.
    fs = FactBase(
        "wormhole",
        [
            {
                "family": "pointer_write",
                "file": "g.h",
                "off": 5,
                "function": "",
                "name": "x",
            }
        ],
    )
    assert fs.facts[0]["function"] == "", fs.facts[0]
    ok = FactBase(
        "wormhole",
        [
            {
                "family": "function",
                "file": "h.h",
                "off": 10,
                "end_off": 90,
                "name": "good",
            },
            {
                "family": "pointer_write",
                "file": "h.h",
                "off": 50,
                "function": "good",
                "name": "c",
            },
        ],
    )
    assert ok.facts[-1]["function"] == "good", ok.facts[-1]
    # REGRESSION (B): the repair loop has no nesting model — a collapsed NESTED lambda
    # that is last-by-begin gets an OPEN_ENDED extent that swallows the rest of its
    # enclosing kernel_main, so enclosing(max begin_off) would return the lambda for a
    # fact that is really in kernel_main. A fact the C++ attributed to kernel_main
    # (non-empty) must NOT be re-stamped onto the lambda — else a name-gated checker
    # (noc-atomic-exit's is_kernel_entry) lets the atomic escape (a false-all-clear).
    nested = FactBase(
        "wormhole",
        [
            {
                "family": "function",
                "file": "k.cpp",
                "off": 0,
                "end_off": 1000,
                "name": "kernel_main",
            },
            {
                "family": "function",
                "file": "k.cpp",
                "off": 40,
                "end_off": 40,
                "name": "operator()",
            },  # collapsed lambda
            {
                "family": "call",
                "file": "k.cpp",
                "off": 500,
                "function": "kernel_main",
                "name": "noc_semaphore_inc",
            },
            {
                "family": "call",
                "file": "k.cpp",
                "off": 45,
                "function": "",
                "name": "noc_semaphore_inc",
            },  # truly in the lambda
        ],
    )
    byoff = {f["off"]: f["function"] for f in nested.facts if f["family"] == "call"}
    assert (
        byoff[500] == "kernel_main"
    ), byoff  # non-empty C++ owner preserved (not clobbered to operator())
    assert (
        byoff[45] == "operator()"
    ), byoff  # the genuinely-empty lambda-body fact is still filled


@case
def test_factbase_flags_uncertain_attribution_on_double_collapse():
    # The residual the B fix cannot resolve: when a fact's OWN function AND an enclosing
    # one both collapse (a "double collapse"), the C++ leaves function="" and the
    # repaired extents can't recover the true owner — the collapsed parent (kernel_main)
    # is capped at its first child's start, so a later body fact is filled from the inner
    # collapsed-and-over-extended lambda. The end locations are gone, so we can't RESOLVE
    # it; we COUNT it (uncertain_attribution) so the kernel-tier surfaces a coverage hole
    # instead of a silent 0-findings (option 1).
    fb = FactBase(
        "wormhole",
        [
            {
                "family": "function",
                "file": "k.cpp",
                "off": 0,
                "end_off": 0,
                "name": "kernel_main",
            },
            {
                "family": "function",
                "file": "k.cpp",
                "off": 40,
                "end_off": 40,
                "name": "operator()",
            },
            {
                "family": "call",
                "file": "k.cpp",
                "off": 500,
                "function": "",
                "name": "noc_semaphore_inc",
            },
        ],
    )
    assert (
        fb.uncertain_attribution == 1
    ), fb.uncertain_attribution  # filled from a REPAIRED fn
    # a fully-parsed base (no collapse) never flags uncertainty
    clean = FactBase(
        "wormhole",
        [
            {
                "family": "function",
                "file": "k.cpp",
                "off": 0,
                "end_off": 1000,
                "name": "kernel_main",
            },
            {
                "family": "call",
                "file": "k.cpp",
                "off": 500,
                "function": "",
                "name": "noc_semaphore_inc",
            },
        ],
    )
    assert clean.uncertain_attribution == 0, clean.uncertain_attribution


@case
def test_cli_degraded_note_appended():
    # --degraded-note surfaces an EXTERNAL coverage hole (e.g. bootstrap reporting
    # failed kernel captures) into the envelope's `degraded`, so a coverage-holed run
    # can't read as a clean all-clear to a JSON consumer.
    import contextlib
    import io
    import json
    import os
    import tempfile

    from llkaudit import cli

    fd, p = tempfile.mkstemp(suffix=".jsonl")
    os.write(
        fd,
        b'{"arch":"wormhole","parse_errors":0,"facts":[{"family":"function",'
        b'"name":"f","file":"tt_llk_x/a.h","off":0,"end_off":9,"line":0}]}\n',
    )
    os.close(fd)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main(
            [
                "--arch",
                "wormhole",
                "--facts",
                p,
                "--checks",
                "mmio-race",
                "--degraded-note",
                "CAPTURE-HOLE-XYZ",
            ]
        )
    os.unlink(p)
    d = json.loads(buf.getvalue())
    assert "degraded" in d and any(
        "CAPTURE-HOLE-XYZ" in n for n in d["degraded"]
    ), d.get("degraded")


# --- mop-replay: a word's SLOT, not its line ---------------------------------
_MR_F = "tt_llk_wormhole_b0/llk_lib/llk_math_matmul.h"


def _mr(facts):
    return MopReplay().run(FactBase("wormhole", facts))


def _hints(out):
    return sorted(f.hint for f in out)


@case
def test_mop_end_op_flip_is_recalled_with_the_wrap_note():
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            call(
                _MR_F,
                120,
                "set_end_op",
                text="tmp.set_end_op",
                func="configure_mop",
                arg0="TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)",
                argc=1,
            ),
        ]
    )
    assert _hints(out) == ["MOP_SLOTTED_SRC_FLIP"], out
    assert out[0].kind == "END_OP0", out[0].kind
    # the wrap-around adjacency is the thing a textual reading gets wrong
    assert "next outer iteration's START_OP" in out[0].detail, out[0].detail


@case
def test_mop_slot_notes_name_the_right_executed_neighbour():
    """END_OP1 is issued only when END_OP0 is not a plain NOP, so the word that
    precedes the next START_OP depends on the live slots. A _LAST override
    replaces the last inner-loop op and the END ops still follow it — claiming
    direct next-START adjacency for it would invent an executed edge."""
    flip = "TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)"

    def detail_for(setter):
        out = _mr(
            [
                fn("configure_mop", _MR_F, 100, 200),
                call(
                    _MR_F,
                    120,
                    setter,
                    text=f"tmp.{setter}",
                    func="configure_mop",
                    arg0=flip,
                    argc=1,
                ),
            ]
        )
        assert _hints(out) == ["MOP_SLOTTED_SRC_FLIP"], out
        return out[0].detail

    # set_end_op leaves END_OP1 a plain NOP, so END_OP0 really is that word
    assert "next outer iteration's START_OP" in detail_for("set_end_op")
    # set_end_ops reports arg0 only, and END_OP1 still follows it
    assert "END_OP1 still follows it" in detail_for("set_end_ops")
    # a _LAST override is followed by the END ops, not by the next START_OP
    for setter in ("set_last_inner_loop_instr", "set_last_outer_loop_instr"):
        d = detail_for(setter)
        assert "replaces the last inner-loop op" in d, d
        assert "any live END op issues after" in d, d


@case
def test_mop_end_op_flip_recalled_through_the_clr_src_alias():
    """The in-tree binary kernels spell the selector `CLR_SRC`, an alias for
    CLR_A / CLR_AB. A slotted flip must be recalled through the alias, or the
    Src-bank audit loses exactly the sites this check exists to surface."""
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            call(
                _MR_F,
                120,
                "set_end_op",
                text="tmp.set_end_op",
                func="configure_mop",
                arg0="TT_OP_SETRWC(CLR_SRC, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB)",
                argc=1,
            ),
        ]
    )
    assert _hints(out) == ["MOP_SLOTTED_SRC_FLIP"], out
    assert out[0].kind == "END_OP0", out[0].kind


@case
def test_mop_longer_clr_src_spellings_are_not_bank_flips():
    """`CLR_SRC_NEGINF` and friends name a clear VALUE or a dvalid clear, not a
    bank hand-back; a substring match on the alias would misread them."""
    for selector in ("CLR_SRC_NEGINF", "CLR_SRC_0", "CLR_SRCB_VLD", "CLR_NONE"):
        out = _mr(
            [
                fn("configure_mop", _MR_F, 100, 200),
                call(
                    _MR_F,
                    120,
                    "set_end_op",
                    text="tmp.set_end_op",
                    func="configure_mop",
                    arg0=f"TT_OP_SETRWC({selector}, p_setrwc::CR_AB, 0, 0, 0, 0)",
                    argc=1,
                ),
            ]
        )
        assert _hints(out) == ["MOP_SLOTTED_WORD"], (selector, out)


@case
def test_mop_last_inner_loop_instr_flip_slot():
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            call(
                _MR_F,
                130,
                "set_last_inner_loop_instr",
                text="tmp.set_last_inner_loop_instr",
                func="configure_mop",
                arg0="TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_0, 0)",
                argc=1,
            ),
        ]
    )
    assert _hints(out) == ["MOP_SLOTTED_SRC_FLIP"], out
    assert out[0].kind == "LOOP1_LAST", out[0].kind


@case
def test_mop_clr_none_is_not_a_flip():
    """CLR_NONE flips nothing — it must not be reported as handing a bank back."""
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            call(
                _MR_F,
                140,
                "set_start_op",
                text="tmp.set_start_op",
                func="configure_mop",
                arg0="TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD)",
                argc=1,
            ),
        ]
    )
    assert _hints(out) == ["MOP_SLOTTED_WORD"], out
    assert out[0].kind == "START_OP", out[0].kind


@case
def test_replay_record_defaults_to_noexec_and_a_literal_index_is_resolved():
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            call(
                _MR_F,
                150,
                "record",
                text="lltt::record",
                func="_llk_math_matmul_",
                arg0="0",
                argc=2,
            ),
        ]
    )
    assert _hints(out) == ["REPLAY_RECORD_NOEXEC"], out


@case
def test_replay_record_noexec_beats_the_exec_substring():
    """ "NoExec" CONTAINS "Exec" — the negative form must be tested first."""
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            call(
                _MR_F,
                150,
                "record",
                text="lltt::record<lltt::NoExec>",
                func="_llk_math_matmul_",
                arg0="4",
                argc=2,
            ),
        ]
    )
    assert _hints(out) == ["REPLAY_RECORD_NOEXEC"], out


@case
def test_replay_record_exec_is_not_flagged_noexec():
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            call(
                _MR_F,
                150,
                "record",
                text="lltt::record<lltt::Exec>",
                func="_llk_math_matmul_",
                arg0="0",
                argc=2,
            ),
        ]
    )
    assert out == [], out


@case
def test_replay_record_dependent_exec_is_unresolved():
    out = _mr(
        [
            fn("load_replay_buf", _MR_F, 100, 200),
            call(
                _MR_F,
                150,
                "record",
                text="lltt::record<lltt::ExecBool(Exec)>",
                func="load_replay_buf",
                arg0="start",
                argc=2,
            ),
        ]
    )
    assert "REPLAY_RECORD_EXEC_UNRESOLVED" in _hints(out), out


@case
def test_replay_symbolic_index_is_unresolved():
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            call(
                _MR_F,
                160,
                "replay",
                text="lltt::replay",
                func="_llk_math_matmul_",
                arg0="ckernel::math::replay_buf_offset",
                argc=2,
            ),
        ]
    )
    assert _hints(out) == ["REPLAY_INDEX_UNRESOLVED"], out
    assert "32" in out[0].detail, out[0].detail


@case
def test_generic_record_outside_lltt_is_not_recalled():
    """`record` is a generic method name — gate it on the lltt namespace."""
    out = _mr(
        [
            fn("some_helper", _MR_F, 100, 200),
            call(
                _MR_F,
                170,
                "record",
                text="tracer.record",
                func="some_helper",
                arg0="0",
                argc=1,
            ),
        ]
    )
    assert out == [], out


@case
def test_unattributed_opcode_value_flip_is_recalled():
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            opcode_value(
                _MR_F,
                180,
                "TT_OP_SETRWC",
                "TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)",
                func="configure_mop",
            ),
        ]
    )
    assert _hints(out) == ["MOP_WORD_SLOT_UNATTRIBUTED"], out
    assert "Src bank flip" in out[0].detail, out[0].detail


@case
def test_unattributed_opcode_value_sync_is_recalled():
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            opcode_value(
                _MR_F,
                190,
                "TT_OP_SEMPOST",
                "TT_OP_SEMPOST(ckernel::semaphore::MATH_PACK)",
                func="configure_mop",
            ),
        ]
    )
    assert _hints(out) == ["MOP_WORD_SLOT_UNATTRIBUTED"], out
    assert "sync/wait" in out[0].detail, out[0].detail


@case
def test_arithmetic_opcode_value_is_not_recalled_here():
    """Scoped to flips/sync — instruction-latency widens its own enumeration."""
    out = _mr(
        [
            fn("sfpu_kernel", _MR_F, 100, 200),
            opcode_value(
                _MR_F,
                195,
                "TT_OP_SFPMAD",
                "TT_OP_SFPMAD(0,1,2,3,0)",
                func="sfpu_kernel",
            ),
        ]
    )
    assert out == [], out


@case
def test_issued_instruction_is_not_an_unattributed_word():
    """A TTI_/TT_ form IS issued at its line; only TT_OP_* values are slotted."""
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            macro(
                _MR_F,
                198,
                "TTI_SETRWC",
                "TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)",
                func="_llk_math_matmul_",
            ),
        ]
    )
    assert out == [], out


@case
def test_mop_replay_is_registered_in_all():
    from llkaudit.checks import ALL

    assert "mop-replay" in ALL, sorted(ALL)
    assert ALL["mop-replay"].blind_spots, "every check must declare blind_spots"


@case
def test_mop_replay_hints_are_documented_in_the_skill_and_readme():
    """The tool and the skills must name the SAME hints, or an agent handed a
    finding cannot look up what to do with it. Skips (does not fail) if a doc is
    not alongside the tool, so a vendored copy of the tool still tests clean."""
    import re

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(here, "llkaudit", "checks", "mop_replay.py")).read()
    hints = sorted(set(re.findall(r'"(MOP_[A-Z_]+|REPLAY_[A-Z_]+)"', src)))
    assert hints, "no hints found in mop_replay.py"
    docs = [
        os.path.join(here, "README.md"),
        os.path.join(here, "..", "..", "skills", "race-audit-all", "SKILL.md"),
    ]
    for d in docs:
        if not os.path.exists(d):
            continue
        text = open(d).read()
        missing = [h for h in hints if h not in text]
        assert not missing, f"{os.path.basename(d)} does not name: {missing}"


@case
def test_replay_hex_literal_index_is_resolved():
    """A hex index pins the slot just as a decimal one does."""
    out = _mr(
        [
            fn("_llk_math_matmul_", _MR_F, 100, 200),
            call(
                _MR_F,
                165,
                "replay",
                text="lltt::replay",
                func="_llk_math_matmul_",
                arg0="0x10",
                argc=2,
            ),
        ]
    )
    assert out == [], out


@case
def test_opcode_value_filed_as_a_macro_is_not_recalled():
    """The family IS the contract. A `TT_OP_*` word the extractor filed under
    "macro" is invisible to this check by design — the instruction-consuming
    checks own that family, and an opcode value must never reach them."""
    out = _mr(
        [
            fn("configure_mop", _MR_F, 100, 200),
            macro(
                _MR_F,
                180,
                "TT_OP_SETRWC",
                "TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)",
                func="configure_mop",
            ),
        ]
    )
    assert out == [], out


@case
def test_extractor_files_opcode_values_under_the_checkers_family():
    """Extractor/checker sync, the axis a hint-NAME check cannot see.

    `is_mop_word()` selects `TT_OP_*`; if the C++ MacroPass denylists that prefix
    outright (as it once did) the unattributed-word hint is structurally DEAD — it
    passes every hermetic test and returns 0 on every real fact base, which reads
    as an all-clear. Assert the two sides still agree. Skips (does not fail) if the
    extractor is not alongside, so a vendored copy of the Python tier tests clean."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_path = os.path.join(here, "extractor", "llk_extract.cpp")
    if not os.path.exists(src_path):
        return
    src = open(src_path).read()
    assert (
        f'"{registry.OPCODE_VALUE_FAMILY}"' in src
    ), f"extractor never files facts under {registry.OPCODE_VALUE_FAMILY}"
    # The prefix the checker selects must not be dropped wholesale by the macro pass.
    assert (
        f'nm.starts_with("{registry.OPCODE_VALUE_PREFIX}")' not in src
    ), "extractor denylists the very prefix is_mop_word() matches -> dead hint"


@case
def test_built_extractor_places_instruction_and_opcode_facts_at_use_sites():
    """Runs the BUILT extractor on a header shaped like `ckernel_ops.h`: the instruction
    macros are layered over the `TT_INSN`/`TTI_INSN` encoding plumbing and `TT_OP`. An
    instruction must be recorded at its use line, the plumbing must record nothing, and an
    opcode value must land in its own family only where the source writes it. Skips (does
    not fail) if the extractor is not built, or is older than its source."""
    import json
    import subprocess
    import tempfile

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = os.path.join(here, "extractor", "llk_extract")
    src_path = os.path.join(here, "extractor", "llk_extract.cpp")
    if not os.access(exe, os.X_OK) or os.path.getmtime(exe) < os.path.getmtime(
        src_path
    ):
        return
    lines = [
        "#define TT_OP(opcode, params) ((opcode << 24) + params)",
        '#define TTI_INSN(ENCODING) void(({ __asm__ __volatile__(".ttinsn %0" : : "n"((ENCODING))); }))',
        "#define TT_INSN(ENCODING) void(::ckernel::instrn_buffer[0] = (ENCODING))",
        "#define TT_OP_NOP TT_OP(0x02, 0)",
        "#define TTI_NOP TTI_INSN(TT_OP_NOP)",
        "#define TT_OP_SETC16(a, b) TT_OP(0xb2, (((a) << 16) + (b)))",
        "#define TT_SETC16(a, b) TT_INSN(TT_OP_SETC16(a, b))",
        "#define TTI_SETC16(a, b) TTI_INSN(TT_OP_SETC16(a, b))",
        "namespace ckernel { extern volatile unsigned int instrn_buffer[]; }",
        "inline unsigned f(unsigned v) {",
        "    TTI_NOP;",  # use line 11
        "    TTI_SETC16(1, 2);",  # 12
        "    TT_SETC16(3, v);",  # 13
        "    return TT_OP_SETC16(4, 5);",  # 14: an opcode VALUE written in source
        "}",
    ]
    use = {"TTI_NOP": 11, "TTI_SETC16": 12, "TT_SETC16": 13}
    with tempfile.TemporaryDirectory(prefix="llk_extract_probe_") as d:
        hdr = os.path.join(d, "ops_probe.h")
        with open(hdr, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        run = subprocess.run(
            [
                exe,
                "--arch=wormhole",
                f"--path-filter={d}",
                hdr,
                "--",
                "clang++",
                "-x",
                "c++-header",
                "-std=c++17",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert run.returncode == 0, run.stderr[-2000:]
    facts = [
        f
        for ln in run.stdout.splitlines()
        if ln.strip()
        for f in json.loads(ln).get("facts", [])
    ]
    assert facts, "extractor emitted no facts for the probe header"
    by_name = {}
    for f in facts:
        if f.get("family") in ("macro", "opcode_value"):
            by_name.setdefault(f["name"], []).append((f["family"], f["line"]))
    for name, line in use.items():
        assert by_name.get(name) == [("macro", line)], (name, by_name.get(name))
    assert "TT_INSN" not in by_name and "TTI_INSN" not in by_name, by_name
    # nested TT_OP_* inside the instruction macros are dropped; only the source-written value remains
    assert by_name.get("TT_OP_SETC16") == [("opcode_value", 14)], by_name.get(
        "TT_OP_SETC16"
    )
    assert "TT_OP_NOP" not in by_name and "TT_OP" not in by_name, by_name


@case
def test_opcode_value_never_earns_an_instruction_role():
    """Defense in depth for the same thesis: even if an opcode value reached a
    macro-consuming path, it must not classify as an issued instruction — every
    consumer of a role reasons about the fact's own LINE, which is exactly what a
    MOP/replay word does not have."""
    for name in ("TT_OP_STALLWAIT", "TT_OP_MVMUL", "TT_OP_UNPACR", "TT_OP_MOP"):
        assert registry.classify_macro(name) is None, name
    # the issued forms still classify
    assert registry.classify_macro("TTI_STALLWAIT") == "stall"
    assert registry.classify_macro("TTI_MVMUL") == "consumer_math"


@case
def test_is_mop_word_is_anchored_not_a_substring():
    assert registry.is_mop_word("TT_OP_SETRWC")
    assert not registry.is_mop_word("TTI_SETRWC")
    # a name that merely CONTAINS the token is not an opcode-value macro
    assert not registry.is_mop_word("MY_TT_OP_WRAPPER")
    assert not registry.is_mop_word("")


_FC = "tt_llk_blackhole/common/inc/cunpack_common.h"
_FA = "tt_llk_blackhole/llk_lib/llk_unpack_A.h"
_ZS = "UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32"


def _store_side(extra_before_store=()):
    """configure_unpack_AB: polls UNPACK_SYNC (wait_for_idle), then stores Z-stride."""
    return [
        fn("wait_for_idle", _FC, 190, 199),
        call(
            _FC,
            194,
            "semaphore_read",
            func="wait_for_idle",
            arg0="semaphore::UNPACK_SYNC",
        ),
        fn("configure_unpack_AB", _FC, 700, 900),
        call(_FC, 786, "wait_for_idle", func="configure_unpack_AB"),
        *extra_before_store,
        pw(_FC, 806, "get_cfg_pointer", _ZS, func="configure_unpack_AB"),
    ]


def _wrcfg(off, func, file=_FC, tok=_ZS, name="TTI_WRCFG"):
    text = f"{name}(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, {tok})"
    if name == "TTI_SETC16":
        text = f"TTI_SETC16({tok}, 0x0)"
    return macro(file, off, name, text, func=func)


def _tile_done_case(release_after_tile_done=False):
    """_llk_unpack_A_ releases UNPACK_SYNC, then calls tile_done, whose WRCFG sits
    behind a stalled SEMPOST (or, fixed, the release comes after tile_done)."""
    get_off, done_off = (40, 30) if release_after_tile_done else (30, 40)
    return _store_side() + [
        fn("unpack_to_dest_tile_done", _FC, 970, 999),
        call(
            _FC,
            978,
            "t6_semaphore_post",
            text="t6_semaphore_post<p_stall::UNPACK0>",
            func="unpack_to_dest_tile_done",
            arg0="semaphore::UNPACK_TO_DEST",
        ),
        _wrcfg(980, "unpack_to_dest_tile_done"),
        fn("_llk_unpack_A_", _FA, 10, 60),
        call(
            _FA,
            get_off,
            "t6_semaphore_get",
            func="_llk_unpack_A_",
            arg0="semaphore::UNPACK_SYNC",
        ),
        call(_FA, done_off, "unpack_to_dest_tile_done", func="_llk_unpack_A_"),
    ]


def _order(facts):
    return TensixRiscOrder().run(FactBase("blackhole", facts))


@case
def test_order_write_after_release_flagged_and_held():
    out = _order(_tile_done_case())
    assert len(out) == 1, out
    f = out[0]
    assert f.hint == "TENSIX_WRITE_AFTER_RELEASE", f.hint
    assert f.function == "configure_unpack_AB" and "UNPACK_SYNC" in f.detail, f.detail
    assert (
        "unpack_to_dest_tile_done" in f.evidence[0]
        and "held: after t6_semaphore_post" in f.evidence[0]
    ), f.evidence


@case
def test_order_release_after_the_write_is_clean():
    # SEMGET after tile_done: the poll cannot return before the WRCFG executes.
    assert _order(_tile_done_case(release_after_tile_done=True)) == []


@case
def test_order_writer_without_release_flagged():
    # A reconfig that waits on UNPACK0 and then writes the register, with no
    # SEMGET after it: nothing the store's poll waits for comes after the write.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    facts = _store_side() + [
        fn("_llk_unpack_reconfig_data_format_srca_impl_", F, 230, 260),
        macro(
            F,
            235,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0)",
            func="x",
        ),
        call(
            F,
            251,
            "cfg_reg_rmw_tensix",
            text="cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>",
            func="_llk_unpack_reconfig_data_format_srca_impl_",
        ),
    ]
    out = _order(facts)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_NO_RELEASE", out
    assert "held: after TTI_STALLWAIT" in out[0].evidence[0], out[0].evidence


@case
def test_order_same_function_write_then_store():
    facts = _store_side(extra_before_store=[_wrcfg(800, "configure_unpack_AB")])
    out = _order(facts)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_SAME_FN", out


@case
def test_order_tensix_sync_orders_earlier_writes_only():
    sync = call(_FC, 790, "tensix_sync", func="configure_unpack_AB")
    # a drain before the store orders writes issued before it ...
    assert _order(_tile_done_case() + [sync]) == []
    # ... but not a write the same function issues after the drain
    out = _order(
        _store_side(extra_before_store=[sync, _wrcfg(800, "configure_unpack_AB")])
    )
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_SAME_FN", out


@case
def test_order_drain_in_every_caller_counts():
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    facts = _tile_done_case() + [
        fn("_llk_unpack_hw_configure_", F, 60, 90),
        call(F, 70, "tensix_sync", func="_llk_unpack_hw_configure_"),
        call(F, 80, "configure_unpack_AB", func="_llk_unpack_hw_configure_"),
    ]
    assert _order(facts) == []


@case
def test_order_thread_config_write_not_matched():
    # SETC16 writes ThreadConfig, which no RISC cfg[] store reaches.
    facts = _store_side() + [
        fn("switch_config_context", _FC, 170, 185),
        _wrcfg(176, "switch_config_context", tok=_ZS, name="TTI_SETC16"),
    ]
    assert _order(facts) == []


@case
def test_order_release_between_writer_and_store_in_one_function():
    # if/else arms: writer + SEMGET in one arm, poll + store in the other; across
    # calls the SEMGET orders the writer before the store.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_tilize.h"
    B = "THCON_SEC0_REG3_Base_address_ADDR32"
    facts = [
        fn("wait_for_next_context", _FC, 160, 170),
        call(
            _FC,
            165,
            "semaphore_read",
            func="wait_for_next_context",
            arg0="semaphore::UNPACK_SYNC",
        ),
        fn("_llk_unpack_tilize_", F, 200, 360),
        macro(
            F,
            271,
            "TTI_CFGSHIFTMASK",
            f"TTI_CFGSHIFTMASK(1, 3, 31, 0, 3, {B})",
            func="_llk_unpack_tilize_",
        ),
        call(
            F,
            299,
            "t6_semaphore_get",
            func="_llk_unpack_tilize_",
            arg0="semaphore::UNPACK_SYNC",
        ),
        call(F, 306, "wait_for_next_context", func="_llk_unpack_tilize_"),
        pw(F, 319, "get_cfg_pointer", B, func="_llk_unpack_tilize_"),
    ]
    assert _order(facts) == []


@case
def test_order_runtime_offset_store_matches_same_reg():
    w = "THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32"
    s = "THCON_SEC0_REG2_Out_data_format_ADDR32"
    assert registry.same_register(w, s, True, {})  # `s + i` may reach w
    assert not registry.same_register(w, s, False, {})  # a fixed word does not
    assert not registry.same_register(
        "THCON_SEC0_REG5_Dest_cntx0_address_ADDR32", s, True, {}
    )


def _helper_writer(off=950):
    """A helper whose only body is a same-register WRCFG."""
    return [fn("write_zstride", _FC, 940, 960), _wrcfg(off, "write_zstride")]


@case
def test_order_callee_write_after_drain_flagged():
    # tensix_sync(); write_zstride(); cfg[...] = v: the helper's write is queued
    # after the drain, so the drain does not order it.
    sync = call(_FC, 790, "tensix_sync", func="configure_unpack_AB")
    helper = call(_FC, 795, "write_zstride", func="configure_unpack_AB")
    out = _order(_store_side(extra_before_store=[sync, helper]) + _helper_writer())
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_SAME_FN", out
    # the same helper called BEFORE the drain is ordered by it
    helper_early = call(_FC, 788, "write_zstride", func="configure_unpack_AB")
    facts = _store_side(extra_before_store=[helper_early, sync]) + _helper_writer()
    assert _order(facts) == []


def _caller_with_drain(writer_call_off, drain_off):
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    return [
        fn("_llk_unpack_hw_configure_", F, 60, 90),
        call(F, writer_call_off, "write_zstride", func="_llk_unpack_hw_configure_"),
        call(F, drain_off, "tensix_sync", func="_llk_unpack_hw_configure_"),
        call(F, 80, "configure_unpack_AB", func="_llk_unpack_hw_configure_"),
    ]


@case
def test_order_caller_drain_between_writer_call_and_store_call_is_clean():
    facts = _store_side() + _helper_writer() + _caller_with_drain(65, 70)
    assert _order(facts) == []


@case
def test_order_caller_writer_call_after_caller_drain_flagged():
    facts = _store_side() + _helper_writer() + _caller_with_drain(75, 70)
    out = _order(facts)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_NO_RELEASE", out


@case
def test_order_drain_beyond_caller_depth_is_not_credited():
    # store fn <- L1 <- L2 <- L3(tensix_sync): L3 is past CALLER_DEPTH = 2, so the
    # writer stays a NO_RELEASE finding instead of being cleared.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    facts = (
        _store_side()
        + _helper_writer()
        + [
            fn("l1", F, 10, 19),
            call(F, 15, "configure_unpack_AB", func="l1"),
            fn("l2", F, 20, 29),
            call(F, 25, "l1", func="l2"),
            fn("l3", F, 30, 39),
            call(F, 32, "tensix_sync", func="l3"),
            call(F, 35, "l2", func="l3"),
        ]
    )
    out = _order(facts)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_NO_RELEASE", out


@case
def test_order_release_after_poll_does_not_order():
    # wait_for_idle(); WRCFG; t6_semaphore_get(UNPACK_SYNC); cfg[...] = v: the
    # poll returned before the write and the release were issued.
    get = call(
        _FC,
        800,
        "t6_semaphore_get",
        func="configure_unpack_AB",
        arg0="semaphore::UNPACK_SYNC",
    )
    facts = _store_side(extra_before_store=[_wrcfg(795, "configure_unpack_AB"), get])
    out = _order(facts)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_SAME_FN", out


@case
def test_order_callee_write_after_poll_flagged():
    # wait_for_idle(); write_zstride(); cfg[...] = v, where the helper releases
    # UNPACK_SYNC after its write: that release follows the poll, so it does
    # not order the write.
    helper = call(_FC, 795, "write_zstride", func="configure_unpack_AB")
    rel = call(
        _FC,
        955,
        "t6_semaphore_get",
        func="write_zstride",
        arg0="semaphore::UNPACK_SYNC",
    )
    out = _order(_store_side(extra_before_store=[helper]) + _helper_writer() + [rel])
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_SAME_FN", out
    # called before the poll, the helper's own release orders it
    helper_early = call(_FC, 780, "write_zstride", func="configure_unpack_AB")
    facts = (
        _store_side(extra_before_store=[]) + [helper_early] + _helper_writer() + [rel]
    )
    assert _order(facts) == []


@case
def test_order_literal_word_offset_kept():
    R = "THCON_SEC0_REG1_Row_start_section_size_ADDR32"
    a32 = {R: 68}
    w = macro(
        _FC, 1, "TTI_WRCFG", f"TTI_WRCFG(p_gpr_pack::TMP_LO, p_cfg::WRCFG_32b, {R} + 2)"
    )
    ns, tok = registry.ordered_write_target(w)
    assert (ns, tok) == ("cfg", f"{R}+2"), tok
    assert registry.resolve_word(tok, a32)[0] == 70
    s0 = registry.risc_store_target(pw(_FC, 2, "get_cfg_pointer", f"{R} + 0"))
    s2 = registry.risc_store_target(pw(_FC, 3, "get_cfg_pointer", f"{R}+0x2"))
    assert s0 == ("cfg", R, False) and s2 == ("cfg", f"{R}+2", False), (s0, s2)
    assert not registry.same_register(tok, s0[1], False, a32)
    assert registry.same_register(tok, s2[1], False, a32)
    assert registry.same_register(tok, s2[1], False, {})  # equal normalized tokens
    # a runtime offset stays outside the token
    sr = registry.risc_store_target(pw(_FC, 4, "get_cfg_pointer", f"{R} + i"))
    assert sr == ("cfg", R, True), sr


_FT = "tt_llk_wormhole_b0/llk_lib/llk_unpack_tilize.h"
_BA = "THCON_SEC0_REG3_Base_address_ADDR32"


def _store_then_writer(release=False, poll=False):
    """One per-tile function: RISC store to Base_address, then a same-register
    REG2FLOP held behind a stall (call N's writer meets call N+1's store)."""
    F = "tt_llk_wormhole_b0/common/inc/cunpack_common.h"
    facts = [
        fn("unpack_tilize_to_dest_impl", _FT, 170, 240),
        pw(_FT, 195, "get_cfg_pointer", _BA, func="unpack_tilize_to_dest_impl"),
        macro(
            _FT,
            210,
            "TTI_STALLWAIT",
            "TTI_STALLWAIT(p_stall::STALL_TDMA, p_stall::UNPACK)",
            func="unpack_tilize_to_dest_impl",
        ),
        macro(
            _FT,
            219,
            "TTI_REG2FLOP",
            f"TTI_REG2FLOP(1, 0, 0, 0, {_BA} - THCON_CFGREG_BASE_ADDR32, p_gpr_unpack::TMP0)",
            func="unpack_tilize_to_dest_impl",
        ),
    ]
    if poll:
        facts += [
            fn("wait_for_idle", F, 190, 199),
            call(
                F,
                194,
                "semaphore_read",
                func="wait_for_idle",
                arg0="semaphore::UNPACK_SYNC",
            ),
            call(_FT, 180, "wait_for_idle", func="unpack_tilize_to_dest_impl"),
        ]
    if release:
        facts.append(
            call(
                _FT,
                230,
                "t6_semaphore_get",
                func="unpack_tilize_to_dest_impl",
                arg0="semaphore::UNPACK_SYNC",
            )
        )
    return facts


@case
def test_order_writer_after_store_in_same_function_flagged():
    # call N's writer is issued before call N+1's store; with no release it is
    # unordered, like a writer in another function.
    out = _order(_store_then_writer())
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_NO_RELEASE", out
    assert "llk_unpack_tilize.h:219" in out[0].evidence[0], out[0].evidence


@case
def test_order_writer_after_store_released_before_next_poll_is_clean():
    # a SEMGET after the writer, and a poll before the store: call N+1's poll
    # waits for call N's SEMGET, so the writer has executed.
    assert _order(_store_then_writer(release=True, poll=True)) == []


def _partial_poll_case(n, store_tok, writer_tok):
    """Store behind wait_for_next_context(n); the writer is in another function
    and is followed by a SEMGET of UNPACK_SYNC."""
    F = "tt_llk_blackhole/llk_lib/llk_unpack_AB.h"
    return [
        fn("wait_for_next_context", _FC, 160, 170),
        call(
            _FC,
            165,
            "semaphore_read",
            func="wait_for_next_context",
            arg0="semaphore::UNPACK_SYNC",
        ),
        fn("_llk_unpack_AB_", F, 300, 340),
        call(F, 310, "wait_for_next_context", func="_llk_unpack_AB_", arg0=str(n)),
        pw(F, 320, "get_cfg_pointer", store_tok, func="_llk_unpack_AB_"),
        fn("_llk_unpack_writer_", F, 400, 440),
        _wrcfg(410, "_llk_unpack_writer_", file=F, tok=writer_tok),
        call(
            F,
            420,
            "t6_semaphore_get",
            func="_llk_unpack_writer_",
            arg0="semaphore::UNPACK_SYNC",
        ),
    ]


@case
def test_order_partial_poll_does_not_clear_a_shared_word():
    # wait_for_next_context(2) returns while the last SEMGET may be pending, so it
    # does not order a write to a word both contexts use.
    out = _order(_partial_poll_case(2, _ZS, _ZS))
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_AFTER_RELEASE", out
    assert "UNPACK_SYNC (partial)" in out[0].detail, out[0].detail
    # a full poll does
    assert _order(_partial_poll_case(1, _ZS, _ZS)) == []


@case
def test_order_partial_poll_clears_a_per_context_word():
    assert _order(_partial_poll_case(2, _BA, _BA)) == []


@case
def test_order_per_context_word_needs_a_single_context():
    a32 = {
        _BA: 76,
        "THCON_SEC0_REG3_Base_cntx1_address_ADDR32": 77,
        "THCON_SEC0_REG5_Dest_cntx0_address_ADDR32": 84,
        "THCON_SEC0_REG5_Dest_cntx1_address_ADDR32": 84,
    }
    assert registry.is_per_context_word(_BA, a32)
    assert registry.is_per_context_word(
        "THCON_SEC0_REG3_Base_cntx1_address_ADDR32", a32
    )
    # Dest_cntx0/1 share one word: not per-context
    assert not registry.is_per_context_word(
        "THCON_SEC0_REG5_Dest_cntx0_address_ADDR32", a32
    )
    assert not registry.is_per_context_word(_ZS, a32)


@case
def test_order_callers_mixing_full_and_partial_polls_keep_the_poll():
    # every caller polls UNPACK_SYNC, one fully and one partially: the store is
    # still behind a poll, graded partial.
    F = "tt_llk_blackhole/llk_lib/llk_unpack_common.h"
    G = "tt_llk_blackhole/llk_lib/llk_unpack_AB.h"
    facts = [
        fn("wait_for_next_context", _FC, 160, 170),
        call(
            _FC,
            165,
            "semaphore_read",
            func="wait_for_next_context",
            arg0="semaphore::UNPACK_SYNC",
        ),
        fn("_llk_unpack_configure_addresses_", F, 360, 380),
        pw(F, 368, "get_cfg_pointer", _BA, func="_llk_unpack_configure_addresses_"),
        fn("a_", G, 10, 30),
        call(G, 12, "wait_for_next_context", func="a_", arg0="1"),
        call(G, 14, "_llk_unpack_configure_addresses_", func="a_"),
        fn("b_", G, 40, 60),
        call(G, 42, "wait_for_next_context", func="b_", arg0="2"),
        call(G, 44, "_llk_unpack_configure_addresses_", func="b_"),
        fn("_llk_unpack_writer_", G, 400, 440),
        _wrcfg(410, "_llk_unpack_writer_", file=G, tok=_BA),
        call(
            G,
            420,
            "t6_semaphore_get",
            func="_llk_unpack_writer_",
            arg0="semaphore::UNPACK_SYNC",
        ),
    ]
    assert _order(facts) == []  # per-context word: the partial poll orders it
    shared = [
        dict(f, index_text=_ZS) if f["family"] == "pointer_write" else f for f in facts
    ]
    shared = [
        (
            _wrcfg(410, "_llk_unpack_writer_", file=G, tok=_ZS)
            if f.get("name") == "TTI_WRCFG"
            else f
        )
        for f in shared
    ]
    out = _order(shared)
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_AFTER_RELEASE", out


@case
def test_order_evidence_names_caller_sites_for_diff_scoping():
    # The Z-stride pair is decided by where _llk_unpack_A_ issues its SEMGET, so a
    # diff touching only llk_unpack_A.h must keep the finding.
    from llkaudit.cli import scope_to_changed

    out = _order(_tile_done_case())
    assert len(out) == 1, out
    assert any(e.startswith("llk_unpack_A.h:") for e in out[0].evidence), out[
        0
    ].evidence
    kept = scope_to_changed(
        [out[0].__dict__], ["tt_llk_blackhole/llk_lib/llk_unpack_A.h"]
    )
    assert len(kept) == 1, kept


@case
def test_order_store_to_a_local_index_is_unresolved():
    facts = _store_side() + [
        fn("_llk_unpack_A_", _FA, 10, 60),
        pw(_FA, 20, "get_cfg_pointer", "upk0_reg", func="_llk_unpack_A_"),
    ]
    out = [f for f in _order(facts) if f.function == "_llk_unpack_A_"]
    assert len(out) == 1 and out[0].hint == "UNRESOLVED_TARGET", out
    # a generic MMIO pointer (MOP template) is not a config store
    mop = {
        **pw(
            _FA,
            30,
            "volatile std::uint32_t* mop_cfg_base",
            "1",
            prov="cast",
            func="_llk_unpack_A_",
        )
    }
    assert registry.unresolved_store_ns(mop) is None


@case
def test_order_gpr_literal_offset_kept():
    T = "p_gpr_pack::TILE_HEADER"
    w = macro(_FC, 1, "TTI_SETDMAREG", f"TTI_SETDMAREG(0, 0, 0, LO_16({T}))")
    w1 = macro(_FC, 2, "TTI_SETDMAREG", f"TTI_SETDMAREG(0, 0, 0, LO_16({T} + 0x1))")
    assert registry.ordered_write_target(w) == ("gpr", T)
    assert registry.ordered_write_target(w1) == ("gpr", f"{T}+1")
    s0 = registry.risc_store_target(pw(_FC, 3, "get_regfile_pointer", f"{T} + 0"))
    s1 = registry.risc_store_target(pw(_FC, 4, "get_regfile_pointer", f"{T} + 1"))
    assert s0 == ("gpr", T, False) and s1 == ("gpr", f"{T}+1", False), (s0, s1)
    assert not registry.same_register(T, s1[1], False, {})
    assert registry.same_register(f"{T}+1", s1[1], False, {})


@case
def test_order_runtime_offset_store_end_to_end():
    # a `FIELD_ADDR32 + i` store spans the words of its REG, so a same-REG writer
    # issued after the release it waits for is reported; a fixed-index store is not.
    w = "THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32"
    s = "THCON_SEC0_REG2_Out_data_format_ADDR32"

    def case_(index):
        return [
            dict(f, index_text=index) if f["family"] == "pointer_write" else f
            for f in _tile_done_case()
            if not (f.get("name") == "TTI_WRCFG")
        ] + [_wrcfg(980, "unpack_to_dest_tile_done", tok=w)]

    out = _order(case_(f"{s} + i"))
    assert len(out) == 1 and out[0].hint == "TENSIX_WRITE_AFTER_RELEASE", out
    assert _order(case_(s)) == []


# --- Blackhole HAL (llkaudit/hal.py) ---------------------------------------------
# What a HAL call does comes from the extractor (hal_effects.h) as instruction words and
# device accesses; these tests feed such effects. tests/test_hal_effects.py checks how the
# extractor gets them from C++.
HF = "tt_llk_blackhole/llk_lib/llk_unpack_X.h"
MF = "tt_llk_blackhole/llk_lib/llk_math_X.h"
C_MATH, C_SRCA_VLD, C_SRCB_VLD, C_TRISC, C_SFPU = 0x10, 0x80, 0x100, 0x400, 0x800
T_UNPACK, T_MATH, T_SYNC = 0x8, 0x40, 0x2

#: mnemonic -> (opcode, [(operand, shift)]) of the encodings the tests use.
ENCODINGS = {
    "NOP": (0x02, []),
    "REPLAY": (0x04, [("start", 14), ("len", 4), ("exec", 1), ("load", 0)]),
    "MOVD2A": (0x08, [("d32", 23), ("srca", 17), ("am", 14), ("mode", 12), ("dst", 0)]),
    "MOVD2B": (0x0A, [("d32", 23), ("srcb", 17), ("am", 14), ("mode", 12), ("dst", 0)]),
    "MOVA2D": (0x12, [("d32", 23), ("srca", 17), ("am", 14), ("mode", 12), ("dst", 0)]),
    "MVMUL": (0x26, [("clear", 22), ("bcast", 19), ("am", 14), ("dst", 0)]),
    "ELWADD": (0x28, [("clear", 22), ("acc", 21), ("bcast", 19), ("am", 14), ("d", 0)]),
    "CLEARDVALID": (0x36, [("clear", 22), ("reset", 0)]),
    "SETRWC": (0x37, [("clear", 22), ("cr", 18), ("d", 14), ("bit", 0)]),
    "INCRWC": (0x38, [("cr", 18), ("d", 14), ("b", 10), ("a", 6)]),
    "UNPACR_NOP": (
        0x43,
        [("unp", 23), ("stream", 16), ("msg", 12), ("dvalid", 8), ("fmt", 6)]
        + [("stall", 5), ("banks", 4), ("val", 2), ("pop", 0)],
    ),
    "SETDMAREG": (0x45, [("size", 22), ("sel", 8), ("mode", 7), ("reg", 0)]),
    "SETADC": (0x50, [("mask", 21), ("chan", 20), ("dim", 18), ("val", 0)]),
    "INCADCXY": (0x52, [("mask", 21), ("y1", 15), ("x0", 0)]),
    "ATGETM": (0xA0, [("mutex", 0)]),
    "ATRELM": (0xA1, [("mutex", 0)]),
    "STALLWAIT": (0xA2, [("res", 15), ("cond", 0)]),
    "SEMINIT": (0xA3, [("max", 20), ("init", 16), ("sem", 2)]),
    "SEMPOST": (0xA4, [("sem", 2)]),
    "SEMGET": (0xA5, [("sem", 2)]),
    "SEMWAIT": (0xA6, [("res", 15), ("sem", 2), ("cond", 0)]),
    "WRCFG": (0xB0, [("gpr", 16), ("wide", 15), ("reg", 0)]),
    "SETC16": (0xB2, [("reg", 16), ("val", 0)]),
    **{
        f"RMWCIB{i}": (0xB3 + i, [("mask", 16), ("data", 8), ("reg", 0)])
        for i in range(4)
    },
}


def _define(name, opcode, operands):
    params = f"({', '.join(o for o, _ in operands)})" if operands else ""
    sum_ = " + ".join(f"(({o}) << {s})" for o, s in operands) or "0"
    return f"#define TT_OP_{name}{params} \\\n    TT_OP({opcode:#04x}, ({sum_}))\n"


def _struct(name, **values):
    body = "".join(
        f"    constexpr static std::uint32_t {n} = {v}; // {n}\n"
        for n, v in values.items()
    )
    return f"struct {name}\n{{\n{body}}};\n"


CFG_BASE, MOP_BASE = 0xFFEF0000, 0xFFB80000
HW = hal_mod.Hardware(
    {
        "ops": "".join(_define(n, *e) for n, e in ENCODINGS.items()),
        "stall": _struct(
            "p_stall",
            NONE="0x0",
            UNPACK0="0x2",
            MATH="0x10",
            SRCA_VLD="0x80",
            SRCB_VLD="0x100",
            TRISC_CFG="0x400",
            WAIT_SFPU="0x800",
            ALL="MATH | UNPACK0",
            STALL_SYNC="0x2",
            STALL_UNPACK="0x8",
            STALL_MATH="0x40",
            STALL_ON_ZERO="0x1",
            STALL_ON_MAX="0x2",
            SEMAPHORE_4="0x10",
        ),
        "sync": _struct(
            "semaphore",
            FPU_SFPU=0,
            MATH_PACK=1,
            UNPACK_TO_DEST=2,
            UNPACK_SYNC=5,
            NUM_SEMAPHORES=6,
        )
        + _struct("mutex", REG_RMW=0),
        "gpr": _struct("p_gpr", ZERO=0)
        + _struct("p_gpr_unpack", TMP0=12)
        + _struct("p_gpr_math", TMP0=30)
        + _struct("p_gpr_pack", TILE_HEADER=16),
        "map": f"#define TENSIX_CFG_BASE {CFG_BASE:#x} // -\n"
        f"#define TENSIX_MOP_CFG_BASE {MOP_BASE:#x} // -\n",
        "cfg": "#define CFG_STATE_SIZE 56\n",
    }
)


def value(known, *unknown):
    """One value: known bits plus (name, bits it can set)."""
    return {"v": known, "t": [list(u) for u in unknown]} if unknown else {"v": known}


def word(mnemonic, *operands):
    """An instruction word. A str operand is a run-time value, a tuple (known, name)
    one of which some bits are known."""
    opcode, layout = ENCODINGS[mnemonic]
    v, unknown = opcode << 24, []
    ends = sorted(s for _, s in layout) + [24]
    for x, (_, shift) in zip(operands, layout):
        name = x if isinstance(x, str) else x[1] if isinstance(x, tuple) else None
        known = 0 if isinstance(x, str) else x[0] if isinstance(x, tuple) else x
        v |= known << shift
        if name:
            width = ends[ends.index(shift) + 1] - shift
            unknown.append((name, ((1 << width) - 1) << shift))
    return value(v, *unknown)


def issue(*words, **kw):
    return dict({"k": "issue", "value": list(words)}, **kw)


def store(addr, *values, **kw):
    addr = [addr] if isinstance(addr, dict) else [value(a) for a in _list(addr)]
    return dict(
        {"k": "store", "addr": addr, "value": list(values) or [value(0, ("v", ~0))]},
        **kw,
    )


def _list(x):
    return x if isinstance(x, list) else [x]


def cfg(word_):
    """The address of a config word, in either state bank."""
    return [CFG_BASE + 4 * word_, CFG_BASE + 4 * (word_ + 224)]


def at(variable, word_):
    return value(4 * word_, (variable, 0xFFFFFFFF))


def mop(**slots):
    """The MopCfg stores of a whole template 1 program: slot name -> word."""
    nop = word("NOP")
    index = {name: i for i, name in hal_mod._SLOTS1.items()}
    body = {"LOOP_OP0": nop, "LOOP_OP1": nop, **slots}
    last = body["LOOP_OP1"] if body["LOOP_OP1"] != nop else body["LOOP_OP0"]
    full = {**dict.fromkeys(index, nop), "LOOP0_LAST": last, "LOOP1_LAST": last, **body}
    words = {0: value(4), 1: value(2), **{index[n]: w for n, w in full.items()}}
    return [store(MOP_BASE + 4 * i, w) for i, w in sorted(words.items())]


def hal(file, off, qual, *effects, func="f", at=()):
    """A HAL call in LLK code and what it does. `at`: the calls that led here."""
    f = dict(call(file, off, qual.split("::")[-1], text=qual, func=func))
    f.update(family="hal_call", name=qual, end_off=off + 5, acts=True)
    here = [file, off, off, func, True]
    return f, [dict(e, at=[here, *at]) for e in effects]


def program(*calls, instances=None, func="f", generic=False):
    """The facts of LLK function `func` made of `calls`. `instances`: [(open template
    parameters, calls)] when they differ between the instances of a template."""
    instances = instances or [("", calls)]
    sites = {(c["file"], c["off"]): c for _, cs in instances for c, _ in cs}
    file = next(iter(sites))[0]
    lo = min(o for _, o in sites) // 1000 * 1000
    made = lambda c: {"k": "call", "at": [[c["file"], c["off"], c["off"], func, True]]}
    runs = [
        dict(
            {"effects": [e for c, es in cs for e in (made(c), *es)]},
            **({"open": o} if o else {}),
        )
        for o, cs in instances
    ]
    effects = {"family": "hal_effects", "name": func, "file": file, "off": lo}
    effects.update(line=lo, end_off=lo + 999, instances=runs, generic=generic)
    reached = [
        {"family": "hal_reached", "file": f, "off": o, "line": o} for f, o in sites
    ]
    raw = [dict(c, family="call", name=func, end_off=None) for c in sites.values()]
    return [fn(func, file, lo, lo + 999), effects, *sites.values(), *reached, *raw]


HAL_DEFINES = {
    "THCON_SEC0_REG3_Base_address_ADDR32": 76,
    "THCON_SEC0_REG3_Base_address_MASK": 0xFFFFFFFF,
    "THCON_SEC0_REG3_Base_cntx1_address_ADDR32": 77,
    "THCON_SEC0_REG3_Base_cntx1_address_MASK": 0xFFFFFFFF,
    "ALU_FORMAT_SPEC_REG0_SrcA_ADDR32": 1,
    "ALU_FORMAT_SPEC_REG0_SrcA_MASK": 0xF,
    "ALU_FORMAT_SPEC_REG0_SrcB_ADDR32": 1,
    "ALU_FORMAT_SPEC_REG0_SrcB_MASK": 0xF0,
}
STALL, W = "hal::sync::wait::stall", "hal::cfg::write"


def lowered(facts, arch="blackhole", defines=None):
    fb = FactBase(arch, facts)
    fb.addr32 = dict(HAL_DEFINES if defines is None else defines)
    hal_mod.lower_with(fb, HW)
    return fb


def hal_facts(fb, family):
    return [f for f in fb.family(family) if f.get("hal")]


def hal_texts(fb, family="macro"):
    return [f.get("text") for f in hal_facts(fb, family)]


def coverage(fb):
    return [(f.hint, f.kind) for f in HalCoverage().run(fb)]


UNRESOLVED = "HAL_OPERAND_UNRESOLVED"


@case
def test_hal_mmio_store_and_stall_condition():
    """A RISC config store is ordered only by a stall on TRISC_CFG, exactly as for
    cfg[] + TTI_STALLWAIT."""

    def hint(*conditions):
        stall = issue(*(word("STALLWAIT", T_UNPACK, c) for c in conditions))
        fb = lowered(
            program(
                hal(HF, 10, "hal::cfg::StateBank::write", store(cfg(76))),
                hal(HF, 20, STALL, stall),
            )
        )
        out = MmioRace().run(fb)
        assert len(out) == 1 and out[0].kind == "cfg32", out
        assert "THCON_SEC0_REG3_Base_address_ADDR32" in out[0].detail
        return out[0].hint, coverage(fb)

    assert hint(C_TRISC) == ("LOCALLY_ORDERED", [])
    assert hint(C_MATH) == ("NO_LOCAL_ORDERING", [])
    # An unresolved condition is surfaced and never credited as a guard ...
    assert hint("Cond") == ("NO_LOCAL_ORDERING", [(UNRESOLVED, STALL)])
    # ... a conditional one only with the bits every choice has.
    assert hint(C_TRISC, C_MATH) == ("NO_LOCAL_ORDERING", [])
    assert hint(C_TRISC | C_MATH, C_TRISC) == ("LOCALLY_ORDERED", [])
    # `TRISC_CFG | Extra`: the known side of an OR holds whatever Extra is.
    assert hint((C_TRISC, "Extra")) == ("LOCALLY_ORDERED", [(UNRESOLVED, STALL)])


@case
def test_hal_thread_idle_drains_like_tensix_sync():
    facts = program(
        hal(HF, 10, "hal::cfg::StateBank::write", store(cfg(76))),
        hal(
            HF, 20, "hal::sync::wait::thread_idle", store(at("ckernel::pc_buf_base", 1))
        ),
    )
    out = MmioRace().run(lowered(facts))
    assert out[0].hint == "LOCALLY_ORDERED" and "tensix_sync" in out[0].evidence[0], out


@case
def test_hal_write_indexed_is_one_store_per_field():
    Q = "hal::cfg::StateBank::write_indexed"
    fb = lowered(program(hal(HF, 10, Q, store(cfg(76)), store(cfg(77)))))
    words = [
        registry.resolve_word(f["index_text"], fb.addr32)[0]
        for f in hal_facts(fb, "pointer_write")
    ]
    assert words == [76, 77], words


@case
def test_hal_cfg_write_mechanism_follows_access_scope_and_width():
    # MMIO of part of a word: load/modify/store -> masked but NOT atomic.
    kept = value(0, ("read back", 0xFFFFFFF0), ("v", 0xF))
    read = {"k": "load", "addr": store(cfg(1))["addr"]}
    fb = lowered(program(hal(HF, 10, W, read, store(cfg(1), kept))))
    (pw_,) = hal_facts(fb, "pointer_write")
    assert registry.classify_write(pw_)[0] == "cfg_rmw", pw_
    assert pw_["index_text"] == "ALU_FORMAT_SPEC_REG0_SrcA_ADDR32"
    assert not registry.write_is_full_word("mmio:cfg_rmw")
    assert not registry.write_is_atomic_masked("mmio:cfg_rmw")
    # Tensix, state scope: RMWCIB of the field's own bits.
    fb = lowered(program(hal(HF, 10, W, issue(word("RMWCIB0", 0xF0, "v", 1)))))
    (c,) = hal_facts(fb, "call")
    assert registry.resolve_write_mask("x", c["text"], {}) == 0xF0, c
    # Tensix, thread scope: SETC16, which is ThreadConfig, not the Config word 1.
    fb = lowered(program(hal(HF, 10, W, issue(word("SETC16", 1, 5)))))
    assert hal_texts(fb)[0].startswith("TTI_SETC16("), hal_texts(fb)
    assert CfgWordOverlap().run(fb) == []
    # An unresolved word is surfaced, never guessed.
    fb = lowered(program(hal(HF, 10, W, issue(word("RMWCIB0", 0xF, 5, "F")))))
    assert coverage(fb) == [(UNRESOLVED, W)]


@case
def test_hal_cross_thread_word_safety():
    """Two threads' RMWCIBs on disjoint bits are safe; an MMIO read-modify-write on
    the same word is not."""

    def safety(*second):
        out = CfgWordOverlap().run(
            lowered(
                program(hal(HF, 10, W, issue(word("RMWCIB0", 0xF, "v", 1))))
                + program(hal(MF, 10, W, *second))
            )
        )
        assert [f.hint for f in out] == ["CROSS_THREAD_SHARED_WORD"], out
        return out[0].safety

    assert safety(issue(word("RMWCIB0", 0xF0, "v", 1))) == "SAFE_BY_MASKING"
    kept = value(0, ("read back", 0xFFFFFF0F), ("v", 0xF0))
    read = {"k": "load", "addr": store(cfg(1))["addr"]}
    assert safety(read, store(cfg(1), kept)) == "POTENTIAL_CLOBBER"


@case
def test_hal_grouped_write_and_from_gpr():
    """Fields that one RMWCIB writes together are told apart again."""
    fb = lowered(
        program(
            hal(HF, 10, W, issue(word("RMWCIB0", 0xFF, "v", 1))),
            hal(HF, 20, W, issue(word("WRCFG", 12, 1, 76))),
            hal(HF, 30, W, issue(word("RMWCIB1", 0xFF, 0, "mystery"))),
        )
    )
    assert sorted(f["text"].split("_ADDR32")[0] for f in hal_facts(fb, "call")) == [
        "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA",
        "cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcB",
    ]
    (w,) = hal_texts(fb)
    assert w == (
        "TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_128b, "
        "THCON_SEC0_REG3_Base_address_ADDR32)"
    )
    assert registry.wrcfg_word_count(w) == 4
    assert coverage(fb) == [(UNRESOLVED, W)]


@case
def test_hal_array_write_covers_every_word():
    # Words 1.. of the array carry the first word's name, so none is taken for a write
    # of whatever field happens to be defined there.
    fb = lowered(program(hal(HF, 10, W, store(cfg(76)), store(cfg(77)))))
    assert [f["index_text"] for f in hal_facts(fb, "pointer_write")] == [
        "THCON_SEC0_REG3_Base_address_ADDR32",
        "THCON_SEC0_REG3_Base_address_ADDR32 + 1",
    ]
    # A count that did not resolve keeps the unknown span visible.
    addr = value(CFG_BASE + 4 * 76, ("i", 0xFC))
    fb = lowered(program(hal(HF, 10, W, store(addr))))
    (f,) = hal_facts(fb, "pointer_write")
    assert registry.has_runtime_word_offset(f["index_text"]), f
    assert coverage(fb) == [(UNRESOLVED, W)]


@case
def test_hal_tensix_write_then_risc_store():
    """tensix-risc-order across the HAL: a WRCFG issued before a RISC store of the same
    register, with and without a thread_idle() between them."""

    def run(*between):
        return TensixRiscOrder().run(
            lowered(
                program(
                    hal(HF, 10, W, issue(word("WRCFG", 12, 0, 76))),
                    *between,
                    hal(HF, 30, "hal::cfg::StateBank::write", store(cfg(76))),
                )
            )
        )

    assert [f.hint for f in run()] == ["TENSIX_WRITE_SAME_FN"]
    idle = store(at("ckernel::pc_buf_base", 1))
    assert run(hal(HF, 20, "hal::sync::wait::thread_idle", idle)) == []


@case
def test_hal_semaphores():
    pc_buf = lambda i: at("ckernel::pc_buf_base", 8 + i)
    S, SEMW = "hal::sync::semaphore::", "hal::sync::wait::semaphore"
    read = {"k": "load", "addr": [pc_buf(5)]}
    fb = lowered(
        program(
            hal(HF, 10, S + "post", issue(word("SEMPOST", 1 << 1 | 1 << 2))),
            hal(HF, 20, S + "get", store(pc_buf(5), value(1))),
            hal(HF, 30, S + "get", issue(word("SEMGET", 1 << 5))),
            hal(HF, 40, S + "read", read),
            hal(HF, 50, SEMW, issue(word("SEMWAIT", T_SYNC, 1 << 2, 2))),
            hal(HF, 60, S + "init", issue(word("SEMINIT", 1, 0, 1 << 1))),
            hal(HF, 70, S + "post", store(pc_buf(5), value(0))),
        )
    )
    got = [(f["name"], f["arg0"]) for f in hal_facts(fb, "call")]
    assert got == [
        ("t6_semaphore_post", "semaphore::MATH_PACK"),
        ("t6_semaphore_post", "semaphore::UNPACK_TO_DEST"),
        ("semaphore_get", "semaphore::UNPACK_SYNC"),  # RISC access: no Tensix release
        ("t6_semaphore_get", "semaphore::UNPACK_SYNC"),
        ("semaphore_read", "semaphore::UNPACK_SYNC"),
        ("t6_semaphore_wait_on_max", "semaphore::UNPACK_TO_DEST"),
        ("t6_semaphore_init", "semaphore::MATH_PACK"),
        ("semaphore_post", "semaphore::UNPACK_SYNC"),
    ], got
    out = SemaphoreHandshake().run(fb)
    assert [f.hint for f in out] == ["WAIT_WITHOUT_INIT"], out
    # A semaphore given by a parameter, or one of several, is surfaced.
    for semaphores in (["S"], [1 << 1, 1 << 2]):
        waits = [word("SEMWAIT", T_SYNC, s, 1) for s in semaphores]
        fb = lowered(program(hal(HF, 10, SEMW, issue(*waits))))
        assert coverage(fb) == [(UNRESOLVED, SEMW)], semaphores
    index = value(32, ("ckernel::pc_buf_base", 0xFFFFFFFF), ("index", 0x1C))
    fb = lowered(program(hal(HF, 10, S + "read", dict(read, addr=[index]))))
    assert coverage(fb) == [(UNRESOLVED, S + "read")]


@case
def test_hal_mutex_imbalance():
    acquire = hal(HF, 10, "hal::sync::mutex::acquire", issue(word("ATGETM", 0)))
    release = hal(HF, 20, "hal::sync::mutex::release", issue(word("ATRELM", 0)))
    out = SemaphoreHandshake().run(lowered(program(acquire)))
    assert [f.hint for f in out] == ["MUTEX_IMBALANCE"]
    assert SemaphoreHandshake().run(lowered(program(acquire, release))) == []


@case
def test_hal_mailbox_pairs_a_channel():
    box = lambda byte: value(0, (f"ckernel::mailbox_base[{byte}]", 0xFFFFFFFF))
    M = "hal::sync::mailbox::"
    facts = program(hal(MF, 10, M + "write", store(box(4))))
    facts += program(hal(HF, 10, M + "read", {"k": "load", "addr": [box(8)]}))
    out = MailboxSync().run(lowered(facts))
    assert [f.hint for f in out] == ["PAIRED_CHANNEL"] * 2, out
    assert "MATH->UNPACK" in out[0].detail
    # A mailbox chosen at run time leaves the endpoint unresolved, but there.
    fb = lowered(program(hal(MF, 10, M + "write", store(box("?")))))
    assert [f.hint for f in MailboxSync().run(fb)] == ["UNRESOLVED_ENDPOINT"]


@case
def test_hal_dest_to_src_gate():
    T = "hal::fpu::Fpu::transfer"

    def hints(cond, move="MOVD2A"):
        facts = program(
            hal(MF, 10, STALL, issue(word("STALLWAIT", T_MATH, cond))),
            hal(MF, 20, T, issue(word(move, 0, 0, 0, 0, 0))),
        )
        return [f.hint for f in SrcRegBank().run(lowered(facts))]

    assert hints(C_MATH | C_SRCA_VLD) == []
    assert hints(C_SRCA_VLD) == ["DEST2SRC_NO_MATH_DRAIN"]
    assert hints(C_MATH | C_SRCB_VLD) == ["DEST2SRC_WRONG_SRC_GATE"]
    assert hints(C_MATH | C_SRCB_VLD, "MOVD2B") == []
    # Src -> Dest is the other direction and needs no gate.
    assert hints(C_SFPU, "MOVA2D") == []
    # A move that did not resolve is shown.
    unknown = issue(value(0, ("Options", 0xFFFFFFFF)))
    fb = lowered(program(hal(MF, 20, "hal_lib::move", unknown)))
    assert coverage(fb) == [(UNRESOLVED, "hal_lib::move")]


@case
def test_hal_flip_rearms_the_gate_through_a_helper():
    """hal_lib::mvmul<Release>() issues its MVMUL with the caller's release: seen at the
    call, where it re-arms the drain; in the helper the release is a parameter."""
    M = "hal::fpu::Fpu::matmul"
    gate = issue(word("STALLWAIT", T_MATH, C_MATH | C_SRCA_VLD))
    move = issue(word("MOVD2A", 0, 0, 0, 0, 0))
    helper = program(
        hal(MF, 5010, M, issue(word("MVMUL", "Release")), func="mvmul"), func="mvmul"
    )

    def hints(release):
        # The caller has the helper inlined: its effect was reached through two calls.
        inlined = issue(word("MVMUL", release))
        site, _ = hal(MF, 20, "hal_lib::mvmul")
        inlined["at"] = [[MF, 5010, 5010, "mvmul", True], [MF, 20, 20, "f", False]]
        fb = lowered(
            helper
            + program(
                hal(MF, 10, STALL, gate),
                (site, [inlined]),
                hal(MF, 30, "hal::fpu::Fpu::transfer", move),
            )
        )
        assert coverage(fb) == [(UNRESOLVED, M)]
        return [f.hint for f in SrcRegBank().run(fb) if f.function == "f"]

    assert hints(1) == ["DEST2SRC_DRAIN_REARMED"]
    assert hints(0) == []


@case
def test_hal_source_release_and_dummy_publication():
    Q = "hal::tensix_registers::SourceRegister::release"
    fb = lowered(program(hal(MF, 5, Q, issue(word("CLEARDVALID", 3, 0)))))
    assert hal_texts(fb) == ["TTI_CLEARDVALID(p_setrwc::CLR_AB, 0)"]
    assert [f.hint for f in SrcRegBank().run(fb)] == ["DVALID_CLEAR"]

    def hints(wait):
        F = "f_dummy_valid_"
        clear = issue(word("UNPACR_NOP", 0, 0, 0, 1, 0, wait, 0, 0, 1))
        call_ = hal(HF, 9, "hal::unpack::Unpacker::clear", clear, func=F)
        return [f.hint for f in SrcRegBank().run(lowered(program(call_, func=F)))]

    assert hints(1) == []  # waits for the unpacker's bank, like UNPACR
    assert hints(0) == ["DUMMY_PUBLISH_SERIALIZING"]


ADD, FLIP_A, FLIP_AB = (word("ELWADD", c, 0, 0, 0, 0) for c in (0, 1, 3))


@case
def test_hal_mop_slots():
    P = "hal::mop::program"
    slots = lambda *effects: [
        (f.kind, f.hint)
        for f in MopReplay().run(lowered(program(hal(MF, 10, P, *effects))))
    ]
    out = slots(*mop(START_OP=ADD, END_OP0=FLIP_A, END_OP1=ADD))
    assert sorted(out) == [
        ("END_OP0 then END_OP1", "MOP_SLOTTED_SRC_FLIP"),
        ("END_OP1", "MOP_SLOTTED_WORD"),
        ("START_OP", "MOP_SLOTTED_WORD"),
    ], out
    # A body op is reported only when it flips (or is a sync op); the last-iteration ops
    # only when they are not the body's own.
    out = slots(*mop(LOOP_OP0=ADD, LOOP_OP1=FLIP_AB))
    assert out == [("LOOP_OP1", "MOP_SLOTTED_SRC_FLIP")], out
    out = slots(*mop(LOOP_OP0=ADD, LOOP0_LAST=FLIP_A))
    assert out == [("LOOP0_LAST", "MOP_SLOTTED_SRC_FLIP")], out
    # Template 0 has other slots at the same words: it writes InsnA0 but no OuterCount.
    t0 = {1: value(1), 2: FLIP_A, 3: ADD, 7: word("NOP"), 8: word("NOP")}
    out = slots(*(store(MOP_BASE + 4 * i, w) for i, w in t0.items()))
    assert out == [("INSN_B", "MOP_SLOTTED_SRC_FLIP")], out
    # Replacing words of the live program names them too, and is recalled as a store; a
    # count is not an instruction.
    for word_, new, want in ((7, FLIP_A, ["LOOP0_LAST"]), (0, value(2), [])):
        fb = lowered(
            program(hal(MF, 10, "hal::mop::update", store(MOP_BASE + 4 * word_, new)))
        )
        assert [f.kind for f in MopReplay().run(fb)] == want
        assert coverage(fb) == []
        assert [f.kind for f in MmioRace().run(fb)] == ["mmio_ptr"]
    # A word given at run time is still slotted.
    out = slots(*mop(START_OP=value(0, ("op", 0xFFFFFFFF))))
    assert out == [("START_OP", "MOP_SLOTTED_WORD")], out


@case
def test_hal_word_is_a_value_until_run():
    """An encoder does nothing by itself; hal::run issues the word, a MOP slot holds it."""
    E, post = "hal::sync::semaphore::post_operation", word("SEMPOST", 1 << 1)
    fb = lowered(program(hal(MF, 10, E)))
    assert hal_facts(fb, "call") == [] and coverage(fb) == []
    fb = lowered(program(hal(MF, 5, "hal::run", issue(post)), hal(MF, 10, E)))
    assert [f["name"] for f in hal_facts(fb, "call")] == ["t6_semaphore_post"]
    fb = lowered(program(hal(MF, 5, "hal::mop::program", *mop(END_OP0=post))))
    assert [f.kind for f in MopReplay().run(fb)] == ["END_OP0"]
    assert [f for f in hal_facts(fb, "call") if "semaphore" in f["name"]] == []
    unknown = issue(value(0, ("table[?]", 0xFFFFFFFF)))
    fb = lowered(program(hal(MF, 5, "hal::run", unknown)))
    assert coverage(fb) == [(UNRESOLVED, "hal::run")]


@case
def test_hal_constant_word_is_decoded():
    """A word is read from its bits with the arch's own encodings."""
    stall = word("STALLWAIT", T_MATH, C_MATH | C_SRCA_VLD)
    fb = lowered(program(hal(MF, 5, "hal::run", issue(stall))))
    assert hal_texts(fb) == [
        "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)"
    ]
    fb = lowered(program(hal(MF, 5, "hal::run", issue(word("NOP")))))
    assert hal_texts(fb) == ["TTI_NOP"]
    assert hal_mod.decode((0x77 << 24, ()), HW) is None
    # An operand without a known bound belongs to the field it starts in.
    op = hal_mod.decode((0x26 << 24, (("x", 0xFFFFC000),)), HW)
    assert op.mnemonic == "MVMUL"
    assert [bool(v[0][1]) for v in op.operands] == [False, False, True, False]


@case
def test_hal_headers_that_cannot_be_read_are_reported():
    facts = program(hal(MF, 5, "hal::run", issue(word("NOP"))))
    assert "not decoded" in hal_mod.lower(FactBase("blackhole", facts), "/nonexistent")
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as fh:
        json.dump({"arch": "blackhole", "parse_errors": 0, "facts": facts}, fh)
        fh.flush()
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            cli_main(
                "--arch blackhole --checks mmio-race --metal-root /nonexistent "
                f"--facts {fh.name}".split()
            )
        (note,) = json.loads(buf.getvalue())["degraded"]
        assert "HAL calls not decoded" in note, note


@case
def test_hal_replay():
    replay = lambda *a: {
        "k": "replay",
        "args": [[value(0, (x, 1)) if x == "ex" else value(x)] for x in a],
    }
    R = "hal::replay::record"
    fb = lowered(
        program(
            hal(MF, 10, R, replay(16, 4, 0, 1)),
            hal(MF, 20, R, replay(16, 4, 1, 1)),
            hal(MF, 30, R, replay(0, 4, 0, 1)),
            hal(MF, 40, "hal::replay::run", issue(word("REPLAY", 16, 4, 0, 0))),
            hal(MF, 50, R, replay(0, 4, "ex", 1)),
        )
    )
    assert hal_texts(fb)[:4] == [
        "TTI_REPLAY(16, 4, 0, 1)",
        "TTI_REPLAY(16, 4, 1, 1)",
        "TTI_REPLAY(0, 4, 0, 1)",
        "TTI_REPLAY(16, 4, 0, 0)",
    ]
    out = [(f.line, f.hint) for f in MopReplay().run(fb)]
    assert out == [
        (10, "REPLAY_RECORD_NOEXEC"),
        (30, "REPLAY_RECORD_NOEXEC"),
        (50, "REPLAY_RECORD_EXEC_UNRESOLVED"),
    ], out


@case
def test_hal_scalar_and_counters():
    PF = "tt_llk_blackhole/llk_lib/llk_pack_X.h"
    gpr = at("ckernel::regfile", 17)
    halves = [issue(word("SETDMAREG", 0, "v", 0, 2 * 17 + h)) for h in (0, 1)]
    SET = "hal::scalar::set"
    fb = lowered(
        program(
            hal(PF, 10, SET, store(gpr), {"k": "load", "addr": [gpr]}),
            hal(PF, 20, SET, *halves),
        )
    )
    out = MmioRace().run(fb)
    assert [(f.kind, f.hint) for f in out] == [("regfile_gpr", "LOCALLY_ORDERED")], out
    assert hal_texts(fb) == [
        f"TTI_SETDMAREG(0, v, 0, {h}_16(p_gpr_pack::TILE_HEADER + 1))"
        for h in ("LO", "HI")
    ]
    names = lambda *words: [
        x["name"]
        for x in hal_facts(
            lowered(program(hal(HF, 1, "hal::counters::set", *map(issue, words)))),
            "macro",
        )
    ]
    assert names(word("SETADC", 1, 0, 2, 0)) == ["TTI_SETADC"]
    # An increment is not a SETADC, which reconfig-stall counts as a config write.
    (inc,) = names(word("INCADCXY", 1, 0, 1))
    assert registry.classify_macro(inc) is None, inc
    both = names(word("SETRWC", 0, 0, 0, 1), word("INCRWC", 0, 2, 0, 0))
    assert both == ["TTI_SETRWC", "TTI_INCRWC"]
    fb = lowered(
        program(hal(MF, 1, "hal::counters::set", issue(word("SETRWC", 3, 0, 0, 0))))
    )
    assert registry.is_bank_flip_macro(hal_texts(fb)[0])


@case
def test_hal_unknown_call_is_surfaced_never_silent():
    Q = "hal::sync::wait::brand_new"
    # Compiled, but in no instance is it called.
    unseen = lambda file: [
        dict(f, instances=[{"effects": []}]) if f["family"] == "hal_effects" else f
        for f in program(hal(file, 10, Q))
    ]
    assert coverage(lowered(unseen(HF))) == [("HAL_CALL_UNMODELED", Q)]
    # Compiled and without an effect: nothing to report.
    assert coverage(lowered(program(hal(HF, 10, "hal::cfg::state_bank")))) == []
    # Anything the extractor or the decoder does not understand is.
    for effect in (
        {"k": "opaque", "text": "asm: fancy"},
        issue(value(0x77 << 24)),
        store(at("mystery", 0)),
        issue(word("NOP"), at=[]),
    ):
        c, effects = hal(HF, 10, Q, effect)
        if "at" in effect:
            effects = [effect]
        fb = lowered(program((c, effects)))
        assert [h for h, _ in coverage(fb)] == [UNRESOLVED], effect


@case
def test_hal_effects_of_the_llk_source_itself():
    """An effect at a place in LLK code is the LLK source's own, which has raw facts, unless
    the HAL is what runs there or the source hides the HAL's part in it."""

    def run(effect, by_hal, *raw):
        frame = [HF, 40, 40, "f", by_hal]
        # A call that is not of the HAL, so that the function has nothing else to report.
        facts = program(hal(HF, 10, "hal::cfg::state_bank"))
        facts[1]["instances"][0]["effects"].append(dict(effect, at=[frame]))
        fb = lowered(facts + list(raw))
        return hal_texts(fb), coverage(fb)

    opaque = {"k": "opaque", "text": "call of hal::x()"}
    assert run(opaque, True) == ([], [(UNRESOLVED, "f")])
    assert run(opaque, False) == ([], [])
    nop, tti = issue(word("NOP")), macro(HF, 40, "TTI_NOP", "TTI_NOP", "f")
    assert run(nop, False, tti) == ([], [])
    # No raw fact accounts for it: a word of the HAL that the LLK pushes itself.
    assert run(nop, False) == (["TTI_NOP"], [])


@case
def test_hal_template_parameters():
    """Facts are the union over the instances. A difference that an open parameter makes is
    reported, since its other values were not tried; one that a closed one makes is not.
    """
    M = "hal::fpu::Fpu::matmul"
    mvmul = lambda release, dst=0: [
        hal(MF, 10, M, issue(word("MVMUL", release, 0, 0, dst)))
    ]

    def run(*instances):
        fb = lowered(program(instances=list(instances)))
        return hal_texts(fb), coverage(fb)

    either = "TTI_MVMUL(p_setrwc::CLR_NONE /* or */ p_setrwc::CLR_A, 0, 0, 0)"
    assert run(("", mvmul(0)), ("", mvmul(1))) == ([either], [])
    got = run(("N = 1", mvmul(0)), ("N = 2", mvmul(1)))
    assert got == ([either], [(UNRESOLVED, M)])
    # Not when only an operand that no check reads depends on it.
    assert run(("N = 1", mvmul(1, 1)), ("N = 2", mvmul(1, 2)))[1] == []
    write = lambda reg: [hal(MF, 10, W, issue(word("RMWCIB0", 0xF, 0, reg)))]
    fb = lowered(program(instances=[("N = 1", write(1)), ("N = 2", write(2))]))
    assert len(hal_facts(fb, "call")) == 2 and coverage(fb) == [(UNRESOLVED, W)]


@case
def test_hal_argument_is_resolved_by_the_callers():
    """A register that is an argument of the function is taken from its callers, and the
    finding stays, since the parsed code need not have them all."""
    Q = "hal::cfg::StateBank::write"
    inner = hal(HF, 5010, Q, store(value(4 * 76, ("bank", 0xFFFFFFFF))), func="g")
    seen = store(cfg(76), at=[[HF, 5010, 5010, "g", True], [HF, 20, 20, "f", False]])
    caller = (hal(HF, 20, "g")[0], [seen])
    fb = lowered(program(inner, func="g") + program(caller))
    (f,) = hal_facts(fb, "pointer_write")
    assert (f["off"], f["index_text"]) == (5010, "THCON_SEC0_REG3_Base_address_ADDR32")
    assert coverage(fb) == [(UNRESOLVED, Q)]


@case
def test_hal_generic_function_belongs_to_its_callers():
    """A template over types has no instance of its own: its effects are facts of the call
    that names it."""
    move = issue(word("MOVD2A", 0, 0, 0, 0, 0))
    move["at"] = [[MF, 5010, 5010, "move", True], [MF, 20, 20, "f", False]]
    generic = program(
        hal(MF, 5010, "hal::fpu::Fpu::transfer", func="move"), func="move", generic=True
    )
    generic[1]["instances"] = []
    fb = lowered(generic + program((hal(MF, 20, "hal_lib::move")[0], [move, move])))
    assert {(f["name"], f["off"]) for f in hal_facts(fb, "macro")} == {
        ("TTI_MOVD2A", 20)
    }


@case
def test_hal_unparsed_expression_is_surfaced_once():
    lost = lambda off, text: {
        "family": hal_mod.UNPARSED_FAMILY,
        "file": MF,
        "off": off,
        "line": off,
        "text": text,
    }
    facts = [lost(5, "hal_lib::move<x>()")]
    assert coverage(lowered(facts)) == [("HAL_CALL_UNPARSED", "unparsed")]
    # Another translation unit resolved the same site.
    facts += program(hal(MF, 5, "hal_lib::move", issue(word("NOP"))))
    assert coverage(lowered(facts)) == []


@case
def test_hal_lowering_leaves_other_arches_alone():
    facts = [macro("tt_llk_wormhole_b0/llk_lib/llk_math_X.h", 1, "TTI_NOP", "TTI_NOP")]
    fb = FactBase("wormhole", facts)
    assert hal_mod.lower(fb) == "" and fb.facts == facts


@case
def test_hal_names_are_found_in_the_arch_headers():
    """The names the checks match on, read from the real headers (skipped outside a
    checkout). A renamed or reformatted table must not leave the decoder without names.
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
    paths = hal_mod.HEADERS["blackhole"].values()
    if not all(os.path.exists(os.path.join(root, p)) for p in paths):
        return
    hw = hal_mod.Hardware.load("blackhole", root)
    assert set(hal_mod.DECIDING) <= {name for name, _ in hw.opcodes.values()}
    assert set(hal_mod._CFG_OPERAND) <= {name for name, _ in hw.opcodes.values()}
    assert (hw.targets[T_MATH], hw.targets[0x80]) == ("STALL_MATH", "STALL_CFG")
    assert hw.conditions[C_TRISC] == "TRISC_CFG"
    assert hw.conditions[C_SRCA_VLD] == "SRCA_VLD"
    assert hw.sem_conditions == {1: "STALL_ON_ZERO", 2: "STALL_ON_MAX"}
    assert hw.semaphores[1] == "MATH_PACK" and len(hw.semaphores) == 8
    assert hw.mutexes[0] == "REG_RMW"
    assert hw.gpr(0, "PACK") == "p_gpr::ZERO"
    assert hw.gpr(13, "UNPACK").startswith("p_gpr_unpack::")
    assert hw.cfg_words == 224


# --- raw REPLAY macros (Wormhole issues them directly) --------------------------


@case
def test_raw_replay_macro_recalled_per_arch_operands():
    def hints(arch, text, func="f"):
        name = text.split("(")[0]
        return [
            f.hint
            for f in MopReplay().run(
                FactBase(arch, [macro("a.h", 1, name, text, func)])
            )
        ]

    WH, QSR = "wormhole", "quasar"
    assert hints(WH, "TTI_REPLAY(0, 16, 0, 1)") == ["REPLAY_RECORD_NOEXEC"]
    assert hints(WH, "TTI_REPLAY(0, 16, 1, 1)") == []
    assert hints(WH, "TTI_REPLAY(0, 16, 0, 0)") == []
    assert hints(WH, "TT_REPLAY(0, len, ex, 1)") == ["REPLAY_RECORD_EXEC_UNRESOLVED"]
    assert hints(WH, "TTI_REPLAY(0, len, 0, load)") == []
    assert hints(WH, "TTI_REPLAY(offset, 16, 0, 0)") == ["REPLAY_INDEX_UNRESOLVED"]
    # Quasar has `last` and `set_mutex` before them.
    assert hints(QSR, "TTI_REPLAY(0, 1, 1, 0, 0, 1)") == ["REPLAY_RECORD_NOEXEC"]
    assert hints(QSR, "TTI_REPLAY(0, 1, 1, 1, 0 /*exec*/, 0 /*load*/)") == []
    # A wrapper's own REPLAY is recalled at the wrapper's call sites.
    assert hints(WH, "TT_REPLAY(start, len, Exec, 1)", "load_replay_buf") == []


# --- stores through a member pointer; files that share a basename -----------------


@case
def test_member_pointer_store_is_classified_or_surfaced():
    f = pw(HF, 10, "StateBank::words_", "addr", prov="member")
    assert registry.classify_write(f)[0] == "cfg32"
    assert [x.hint for x in CfgWordOverlap().run(FactBase("blackhole", [f]))] == [
        "UNRESOLVED"
    ]
    f = pw(HF, 10, "Thing::regs_", "addr", prov="member")
    fb = FactBase("blackhole", [f])
    assert MmioRace().run(fb) == []
    assert [x.hint for x in HalCoverage().run(fb)] == ["MMIO_MEMBER_UNCLASSIFIED"]


@case
def test_duplicate_basenames_are_told_apart():
    a, b = "/r/x/llk_lib/hal/pack.h", "/r/x/llk_lib/hal/cfg/pack.h"
    other = "/r/x/llk_lib/llk_pack.h"
    facts = [pw(p, 10, "get_cfg_pointer", "i", func="g") for p in (a, b, other)]
    fb = FactBase("blackhole", [fn("g", a, 0, 50), *facts])
    assert fb.labels == {a: "hal/pack.h", b: "cfg/pack.h", other: "llk_pack.h"}
    assert [ev_name(f) for f in fb.facts[1:]] == [
        "hal/pack.h",
        "cfg/pack.h",
        "llk_pack.h",
    ]
    findings = [
        {"file": a, "evidence": ["hal/pack.h:10: w"]},
        {"file": b, "evidence": ["cfg/pack.h:10: w"]},
        {"file": other, "evidence": ["llk_pack.h:1: w", "cfg/pack.h:10: w"]},
    ]
    kept = scope_to_changed(findings, ["x/llk_lib/hal/cfg/pack.h"], fb.labels)
    assert [f["file"] for f in kept] == [b, other], kept
    # A changed file with no facts matches nothing, whatever shares its basename.
    assert scope_to_changed(findings, ["x/llk_lib/new/pack.h"], fb.labels) == []


@case
def test_changed_file_without_facts_is_degraded_despite_namesake():
    facts = [macro("/r/x/hal/pack.h", 1, "TTI_NOP", "TTI_NOP")]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as fh:
        json.dump({"arch": "blackhole", "parse_errors": 0, "facts": facts}, fh)
        fh.flush()
        for changed, bad in (
            ("x/hal/pack.h", False),
            ("x/hal/cfg/pack.h", True),
            # A HAL header is judged at its call sites, which the scope leaves out.
            ("r/x/llk_lib/hal/pack.h", True),
        ):
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                cli_main(
                    "--arch blackhole --checks mmio-race --metal-root /nonexistent "
                    f"--facts {fh.name} --changed-files {changed}".split()
                )
            notes = json.loads(buf.getvalue()).get("degraded", [])
            assert any(changed in x for x in notes) is bad, (changed, notes)


@case
def test_one_file_through_two_include_spellings_is_one_fact():
    f = macro("/r/hal/pack.h", 1, "TTI_NOP", "TTI_NOP")
    g = dict(f, file="/r/hal/cfg/../pack.h")
    fb = FactBase.from_objects("blackhole", [{"facts": [f]}, {"facts": [g]}])
    assert len(fb.facts) == 1 and fb.facts[0]["file"] == "/r/hal/pack.h"


def main():
    failed = 0
    for c in CASES:
        try:
            c()
            print(f"PASS {c.__name__}")
        except Exception as e:  # not just AssertionError: a KeyError etc. in one
            failed += 1  # case must not abort the loop and skip the rest / summary
            print(f"FAIL {c.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(CASES)-failed}/{len(CASES)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
