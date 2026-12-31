# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Declarative pattern registry — the single place that maps LLK *names/signatures*
to their *meaning* for the race-audit checkers.

============================  EDIT HERE WHEN SIGNATURES CHANGE  ================
The C++ extractor is deliberately semantics-free: it reports raw names (the
function that produced a pointer, the macro that was expanded, the callee of a
call). ALL knowledge of "get_cfg_pointer() yields a CONFIG pointer" or
"TTI_UNPACR is a consumer" lives in the tables below. So when an LLK function is
renamed, a macro is added, or a new cfg-pointer accessor appears, you update one
table here — never the C++ and rarely a checker. The Blackhole HAL's functions need no
table: hal.py takes what a `hal::` call does from the HAL source.
================================================================================

Everything is matched case-insensitively unless noted. Where a rule is a
substring test it is documented as such (macros come in families like
TTI_UNPACR / TTI_UNPACR_NOP / TT_UNPACR_VALID, so substring matching is the
robust choice for them).
"""

from __future__ import annotations

import re

# --- Thread attribution -------------------------------------------------------
# A CONFIG/GPR write's owning Tensix thread is inferred from the file it lives in
# (the LLK convention). Order matters: first substring hit wins.
THREAD_BY_FILE = [
    ("cunpack", "UNPACK"),
    ("llk_unpack", "UNPACK"),
    ("unpack", "UNPACK"),
    ("cmath", "MATH"),
    ("llk_math", "MATH"),
    ("math", "MATH"),
    ("cpack", "PACK"),
    ("llk_pack", "PACK"),
    ("pack", "PACK"),
    # SFPU (the vector unit) runs on the MATH thread; its files carry no
    # unpack/math/pack token, so without this they resolve to UNKNOWN and their
    # (real, MATH-side) config writes drop out of the cross-thread analysis.
    # Checked last so a "math_..._sfpu" file still hits MATH via "math" first.
    ("sfpu", "MATH"),
]


def thread_of(path: str) -> str:
    p = path.lower()
    for sub, thr in THREAD_BY_FILE:
        if sub in p:
            return thr
    return "UNKNOWN"


def thread_of_fact(fact: dict) -> str:
    """Thread for a write fact: the FILE's thread, else (token-less file) fall back
    to the FUNCTION name. Quasar common/lib headers (ckernel_trisc_common.h,
    llk_srcs.h, ...) carry no unpack/math/pack token so their config writers resolve
    UNKNOWN by file alone and drop out of the cross-thread / intra-thread-clobber
    analysis — but the WRITING FUNCTION usually does carry it (_set_packer_dest_
    registers_<PACK1>, _llk_pack_srcs_config_). WH/BH files resolve by path, so the
    fallback only ever fires for a token-less file and never changes their result."""
    t = thread_of(fact.get("file", ""))
    return t if t != "UNKNOWN" else thread_of(fact.get("function", "") or "")


# --- CONFIG/GPR MMIO write provenance ----------------------------------------
# A pointer_write fact carries provenance (how its base pointer was produced).
# Map the producer name -> the register space written. These are the UNSAFE
# (RISC-MMIO) write producers.
#: Producer name hal.py gives a HAL store of a field narrower than its word: a RISC
#: load, modify and store, which keeps the sibling bits but is not atomic.
CFG_RMW_STORE_PRODUCER = "hal_cfg_rmw_store"
CFG_POINTER_PRODUCERS = {
    "get_cfg_pointer": "cfg32",
    "get_cfg16_pointer": "cfg16",
    "get_regfile_pointer": "regfile_gpr",
    "state_cfg_bank": "cfg32",  # BH hal::cfg::detail::state_cfg_bank()
    CFG_RMW_STORE_PRODUCER: "cfg_rmw",
}
# Pointer-to-volatile DATA MEMBERS a store goes through ("Class::member"). One that is
# not listed is surfaced (is_unclassified_member_store), never dropped.
CFG_MEMBER_POINTERS = {
    "StateBank::words_": "cfg32",  # BH hal/cfg/access.h: detail::state_cfg_bank()
}
# MMIO writes expressed as a direct call (callee name -> write kind).
MMIO_WRITE_CALLS = {
    "reg_write": "reg_write",
    "cfg_rmw": "cfg_rmw",
    "cfg_rmw_gpr": "cfg_rmw",
}
# Variable-name substrings that identify a raw MMIO pointer when provenance is
# only a variable (lower-confidence "name-fallback").
CFG_VAR_NAME_HINTS = {
    "regfile": "regfile_gpr",
    "gpr": "regfile_gpr",
    "mop_cfg": "mmio_ptr",
    "cfg": "cfg_ptr",
}
# Cast-target substrings that identify the MMIO REGION a `reinterpret_cast<…>(BASE)`
# points at. Grounded in the ISA + the address map (WH/BH/QSR — purposes are arch-invariant):
#   TENSIX_CFG_BASE / THCON_CFGREG_BASE / *_MOP_CFG_BASE  -> config register file (mmio_ptr, cfg/mop)
#   RISCV_TDMA_REG_XMOV_L1_BASE_ADDR (Mover config the XMOV samples — ISA TDMA-RISC.md: "config/MMIO
#     registers written by RISC-V and consumed by the Mover") -> mmio_ptr, matched via the "base" hint.
#     NB the sibling RISCV_TDMA_REG_* param/command registers in ckernel_xmov.h (SRC/DST/SIZE/DIRECTION/
#     COMMAND/STATUS) lack "base" and are NOT recalled — a pre-existing recall gap, see KNOWN_GAPS L8.
#   REGFILE_BASE / GPRS_BASE                        -> GPR register file (regfile_gpr, via regfile/gpr)
#   INSTRN_BUF_BASE (instruction-issue FIFO — ISA PushTensixInstruction.md: "a separate
#     instruction-issue mechanism, NOT a configuration register file") and PC_BUF_BASE
#     (sync/command FIFO — ISA PCBufs.md: "PCBufs are NOT configuration registers")
#                                                   -> EXCLUDED (they match bare "base" but are not cfg)
CFG_CAST_HINTS = ("cfg", "mop", "base")
GPR_CAST_HINTS = ("regfile", "gpr")
# Non-config MMIO FIFOs that a bare-"base" match would wrongly treat as config writes.
NONCFG_CAST_EXCLUDE = ("instrn_buf", "ibuffer", "pc_buf", "pcbuffer")


def classify_write(pw: dict):
    """Return (kind, detected_by) for a pointer_write fact, or (None, None)."""
    prov, prod = pw.get("provenance_kind"), pw.get("producer", "")
    if prov == "call":
        k = CFG_POINTER_PRODUCERS.get(prod)
        if k:
            return k, "ast-provenance"
        # a producer call we don't recognize as cfg — not an MMIO cfg/gpr write
        return None, None
    if prov == "member":
        k = CFG_MEMBER_POINTERS.get(prod)
        return (k, "ast-provenance") if k else (None, None)
    if prov == "cast":
        t = prod.lower()
        if "volatile" in t:
            # By region/purpose: GPR file -> GPR write; config file -> config write.
            # The instruction-issue (INSTRN_BUF) and sync (PC_BUF) FIFOs are MMIO but
            # NOT config (ISA PushTensixInstruction.md / PCBufs.md) — a `*_BASE` cast to
            # one matches the bare "base" hint, so exclude it explicitly and recall nothing.
            if any(h in t for h in NONCFG_CAST_EXCLUDE):
                return None, None
            if any(h in t for h in GPR_CAST_HINTS):
                return "regfile_gpr", "ast-provenance"
            if any(h in t for h in CFG_CAST_HINTS):
                return "mmio_ptr", "ast-provenance"
        return None, None
    if prov == "var":
        vn = prod.lower()
        for sub, kind in CFG_VAR_NAME_HINTS.items():
            if sub in vn:
                return kind, "name-fallback"
    return None, None


# Producer-name tokens that mark a pointer accessor as CONFIG-space. Used ONLY to
# detect signature DRIFT: a producer whose name carries one of these but is not an
# exact match in CFG_POINTER_PRODUCERS / CFG_VAR_NAME_HINTS (e.g. a renamed
# get_cfg_pointer_v2, or a new get_cfg32_ptr) — surfaced UNRESOLVED instead of being
# silently dropped, so a renamed/added cfg accessor can't hide (the tool's job is to
# EXPOSE drift). Kept tight (the tokens in the RECOGNIZED accessor names) so an
# ordinary data-pointer write is never mislabeled a cfg write.
CFG_PRODUCER_NAME_HINTS = ("cfg", "regfile")


def is_cfg_looking_unrecognized(pw: dict) -> bool:
    """True iff classify_write did NOT recognize this pointer_write, but its producer
    NAME looks like a CONFIG-space accessor — a signature-drift candidate to surface
    UNRESOLVED rather than drop. False for a recognized write (already handled) and
    for a producer with no cfg-ish token (an ordinary data write, correctly dropped)."""
    if classify_write(pw)[0] is not None:
        return False  # already recognized -> not a drift candidate
    if pw.get("provenance_kind") not in ("call", "var", "cast"):
        return False  # no named producer to judge (e.g. 'unresolved' base)
    prod = (pw.get("producer", "") or "").lower()
    return any(h in prod for h in CFG_PRODUCER_NAME_HINTS)


def is_unclassified_member_store(pw: dict) -> bool:
    """True for a store through a pointer-to-volatile data member that
    CFG_MEMBER_POINTERS does not list: MMIO of unknown kind."""
    return pw.get("provenance_kind") == "member" and classify_write(pw)[0] is None


def write_call_kind(callee: str):
    return MMIO_WRITE_CALLS.get(callee)


CFG_WRITE_KINDS = {"cfg32", "cfg16", "cfg_ptr", "mmio_ptr", "reg_write", "cfg_rmw"}
GPR_WRITE_KINDS = {"regfile_gpr"}


# --- Tensix instruction / primitive macros -----------------------------------
# Consumers must be genuine instruction macros; require a TTI_/TT_ prefix so that
# address macros (TENSIX_MOP_CFG_BASE) are never mistaken for a MOP run.
INSTR_PREFIXES = ("TTI_", "TT_")  # a genuine Tensix instruction macro
#: An opcode VALUE, not an issued instruction — it shares the `TT_` prefix but is
#: destined for a MOP slot / replay buffer and executes where the expander issues
#: it. It must never earn an instruction ROLE (stall / ordered_write / consumer_*),
#: because every consumer of those roles reasons about the fact's own LINE.
OPCODE_VALUE_PREFIX = "TT_OP_"
#: Extractor fact family carrying those words. Kept OUT of the "macro" family so
#: the instruction-consuming checks cannot see one at all; only mop-replay reads
#: it. Must match `f.family` in extractor/llk_extract.cpp's MacroPass.
OPCODE_VALUE_FAMILY = "opcode_value"


def _instr(name: str) -> bool:
    return name.startswith(INSTR_PREFIXES) and not is_mop_word(name)


def is_thread_config_write(macro_name: str) -> bool:
    """SETC16 targets the per-thread ThreadConfig array (namespace THREAD), not the
    shared Config space — the one ordered-write macro that is NOT Config-namespace."""
    return "SETC16" in (macro_name or "").upper()


def is_gpr_source_write(macro_name: str) -> bool:
    """SETDMAREG writes a GPR source VALUE, not a sampled cfg word — so it is
    excluded from the cfg-word shared-word map (centralized here, not in the check)."""
    return "SETDMAREG" in (macro_name or "").upper()


# Ordered in-stream cfg/GPR writes (SAFE — Tensix instructions through the config
# unit). Substrings, must be instruction macros.
ORDERED_WRITE_MACRO_SUBSTR = (
    "REG2FLOP",
    "WRCFG",
    "SETC16",
    "RMWCIB",
    "SETADC",
    "SETDMAREG",
    "CFGSHIFTMASK",  # BH/Quasar: TTI_CFGSHIFTMASK(CfgRegAddr, ...) — a config RMW write
)
# Calls that are ordered cfg writes.
ORDERED_WRITE_CALLS = ("cfg_reg_rmw_tensix",)  # substring match on callee text

# The config-RMW helper calls that take a FIELD (cfg_reg_rmw_tensix carries it in
# the template text `<FIELD_RMW>`; cfg_rmw / cfg_rmw_gpr carry it in arg0). These
# names were duplicated verbatim in cfg_word_overlap + reconfig_stall; centralized
# here (the single name→meaning table) so a rename touches one place.
CFG_RMW_TEMPLATE_CALL = "cfg_reg_rmw_tensix"  # matched as a substring of callee text
CFG_RMW_ARG0_CALLS = (
    "cfg_rmw",
    "cfg_rmw_gpr",
)  # matched on callee name (FIELD in arg0)


def is_cfg_rmw_helper(fact: dict) -> bool:
    """True if a call fact is a config-RMW helper (cfg_reg_rmw_tensix / cfg_rmw[_gpr])."""
    return (
        CFG_RMW_TEMPLATE_CALL in fact.get("text", "")
        or fact.get("name", "") in CFG_RMW_ARG0_CALLS
    )


STALL_MACRO_SUBSTR = ("STALLWAIT",)
# The STALLWAIT condition that orders a RISC cfg/GPR write. Matched by NAME, not
# value, because the encoding is PER-ARCH (WH = condition C13; BH = bit 10 / 0x400;
# Quasar = index 21) — the token spelling `TRISC_CFG` is stable across archs.
TRISC_CFG_TOKEN = "TRISC_CFG"

CONSUMER_UNPACK_SUBSTR = ("UNPACR",)
CONSUMER_PACK_SUBSTR = ("PACR",)  # checked after UNPACR
CONSUMER_MOP_SUBSTR = ("MOP", "REPLAY")  # excluding CFG/BASE address macros
# Matrix / FPU instruction macros that CONSUME config the RISC just wrote (ALU
# format, DEST, accumulation control). Best-effort CURATED set — SFPU vector ops
# and less-common matrix ops are a known partial (see mmio-race blind_spots).
# Deliberately excludes NOP-like macros (TTI_NOP / TTI_SFPNOP do NOT consume
# config), which now reach the fact base as object-like macros.
CONSUMER_MATH_SUBSTR = (
    "MVMUL",
    "GMPOOL",
    "GAPOOL",
    "DOTPV",
    "ELWADD",
    "ELWSUB",
    "ELWMUL",
    "GATESRCRST",
)
CONSUMER_CALLS = ("mop_run",)  # substring match on callee

# RISC-blocking drains / fences (functions).
DRAIN_CALLS = {
    "sync_regfile_write": "sync_regfile_write",  # drains GPR (regfile) writes
    "mop_sync": "mop_sync",  # drains in-flight MOPs
    "tensix_sync": "tensix_sync",  # drains the whole Tensix thread
}

# --- MOP Expander / Replay Expander: a word's SLOT, not its line --------------
# A `TT_OP_*` value is an opcode VALUE installed into a MOP slot or a replay
# buffer and issued by an expander, so its execution position, its repeat count
# and its neighbours come from the MOP/replay program, never from source order.
# Both expanders sit in the frontend (MOP first, then Replay, then the Wait
# Gate): a MOP may emit REPLAY, but a REPLAY expansion may not contain MOP.

#: Replay buffer depth per Tensix thread, in instructions. The expander indexes
#: it as `(Index + i) % REPLAY_BUF_SIZE`, so an over-long load wraps and
#: overwrites its own earlier entries (see ckernel_structs.h REPLAY_BUF_SIZE).
REPLAY_BUF_SIZE = 32

#: ckernel_template (MOP template 1) slot setters -> the expander slot filled.
#: Per outer iteration the expander issues START_OP, then the inner loop, then
#: END_OP0, then END_OP1 — the latter only when END_OP0 is not a plain NOP. So
#: whichever of those is the last live word is immediately followed by the NEXT
#: outer iteration's START_OP, an adjacency that exists nowhere in the source
#: text. set_end_op installs a plain-NOP END_OP1, leaving END_OP0 that word.
#: LOOP0_LAST / LOOP1_LAST override the LAST inner iteration (LOOP0_LAST when it
#: is also the last outer iteration, LOOP1_LAST when it is not), so the executed
#: stream is not uniform across iterations.
MOP_SLOT_SETTERS = {
    "set_start_op": "START_OP",
    "set_end_op": "END_OP0",
    "set_end_ops": "END_OP0/END_OP1",
    "set_loop_op0": "LOOP_OP0",
    "set_loop_op1": "LOOP_OP1",
    "set_last_inner_loop_instr": "LOOP1_LAST",
    "set_last_outer_loop_instr": "LOOP0_LAST",
}

#: Replay Expander entry points. A record LOADS the following `Count`
#: instructions into the buffer and issues them only when Exec is set; both
#: `lltt::record` and `load_replay_buf` default to NoExec, i.e. the instructions
#: written after the call do NOT execute there.
REPLAY_RECORD_CALLS = ("record", "load_replay_buf")
#: `replay` issues an expansion inline; `replay_insn` BUILDS the REPLAY word for
#: a MOP slot, so its expansion happens wherever that slot is issued.
REPLAY_EXPAND_CALLS = ("replay", "replay_insn")
#: A bare `record` / `replay` is too generic to match on the callee name alone
#: (cf. KNOWN_GAPS X4); require the lltt namespace or the ckernel wrapper name.
_REPLAY_CALL_QUALIFIERS = ("lltt", "load_replay_buf")

#: Matrix-Unit ops whose clear/CLR operand hands a Src bank back to the
#: unpackers (`MatrixUnit.Src?Bank ^= 1`), per CLEARDVALID's functional model.
SRC_FLIP_OP_SUBSTR = (
    "SETRWC",
    "MVMUL",
    "ELWADD",
    "ELWSUB",
    "ELWMUL",
    "GAPOOL",
    "GMPOOL",
    "DOTPV",
)
#: A clear selector that hands a Src bank back, matched on word boundaries. The
#: in-tree alias `CLR_SRC` resolves to `CLR_A` or `CLR_AB` and must match; the
#: longer `CLR_SRC_*` / `CLR_SRC?_VLD` spellings name a clear VALUE or a dvalid
#: clear, not a bank hand-back, and must not. `CLR_NONE` flips nothing.
SRC_FLIP_CLR_RE = re.compile(r"\bCLR_(?:A|B|AB|SRC)\b")

#: Opcode-value words whose SLOT changes another audit's verdict: a Src bank
#: flip, an inter-thread sync op (balance is per MOP ITERATION, not per source
#: line), or a wait. Deliberately NOT every `TT_OP_*` — an arithmetic word only
#: matters to instruction-latency, which widens its own enumeration instead.
MOP_WORD_SYNC_SUBSTR = (
    "SEMPOST",
    "SEMWAIT",
    "SEMGET",
    "SEMINIT",
    "ATGETM",
    "ATRELM",
    "STALLWAIT",
)


def mop_slot_of(fact: dict):
    """Return (slot, word_text) for a MOP slot-setter call, else (None, None).

    `word_text` is the instruction word being installed (arg0 source text); it
    is what executes at `slot`, not at this call's line.
    """
    if fact.get("family") != "call":
        return None, None
    # hal.py names the slot itself: one hal::mop::program(...) fills them all.
    slot = fact.get("mop_slot") or MOP_SLOT_SETTERS.get(fact.get("name", ""))
    if not slot:
        return None, None
    return slot, fact.get("arg0", "")


def replay_op_of(fact: dict):
    """Return (op, exec_mode) for a Replay Expander call, else (None, None).

    `op` is "record" (Load=1) or "expand" (Load=0). `exec_mode` applies to a
    record only: "NOEXEC" (the default — the following instructions are captured
    but not issued here), "EXEC", or "UNRESOLVED" when the Exec template
    argument is itself dependent (`lltt::ExecBool(Exec)` inside a wrapper).
    """
    if fact.get("family") != "call":
        return None, None
    name = fact.get("name", "")
    text = fact.get("text", "") or ""
    if not any(q in text for q in _REPLAY_CALL_QUALIFIERS):
        return None, None
    if name in REPLAY_RECORD_CALLS:
        return "record", _record_exec_mode(text)
    if name in REPLAY_EXPAND_CALLS:
        return "expand", ""
    return None, None


#: Operand index of (execute_while_loading, load_mode) in a raw REPLAY macro. The
#: start index is operand 0 on every arch (ckernel_ops.h).
_REPLAY_MODE_IDX = {"wormhole": (2, 3), "blackhole": (2, 3), "quasar": (4, 5)}
REPLAY_MACROS = ("TTI_REPLAY", "TT_REPLAY")


def replay_macro_op(fact: dict, arch: str):
    """(op, exec_mode, start) of a raw TTI_REPLAY/TT_REPLAY, else (None, None, "").

    `op` is "record" (Load=1), "expand" (Load=0) or "unresolved" (Load is not a
    literal); `exec_mode` is as in replay_op_of."""
    if fact.get("family") != "macro" or fact.get("name", "") not in REPLAY_MACROS:
        return None, None, ""
    args = [operand_value(a) for a in macro_args(fact.get("text", ""))]
    ex_i, load_i = _REPLAY_MODE_IDX[arch]
    if len(args) <= load_i:
        return "unresolved", "UNRESOLVED", args[0] if args else ""
    op = {"1": "record", "0": "expand"}.get(args[load_i], "unresolved")
    if op == "expand":
        return op, "", args[0]
    return op, {"1": "EXEC", "0": "NOEXEC"}.get(args[ex_i], "UNRESOLVED"), args[0]


#: Functions whose own REPLAY implements a call replay_op_of() recalls at its sites.
_REPLAY_WRAPPER_FNS = REPLAY_RECORD_CALLS + REPLAY_EXPAND_CALLS


def is_replay_wrapper_def(fn_name: str) -> bool:
    return fn_name in _REPLAY_WRAPPER_FNS


def _record_exec_mode(text: str) -> str:
    """Exec mode of a record call from its callee source text.

    Order matters: "NoExec" CONTAINS "Exec", so the negative form is tested
    first, and a dependent `ExecBool(...)` argument is unresolvable either way.
    """
    if "NoExec" in text:
        return "NOEXEC"
    if "ExecBool" in text:
        return "UNRESOLVED"
    if "Exec" in text:
        return "EXEC"
    if "<" not in text:
        return "NOEXEC"  # no explicit template argument -> lltt/ckernel default
    return "UNRESOLVED"


def is_mop_word(macro_name: str) -> bool:
    """True if `macro_name` is an opcode-VALUE macro (`TT_OP_*`) rather than an
    issued instruction — the form that gets slotted into a MOP or a replay
    buffer. Anchored, not a substring test.

    This is the Python half of a contract with the extractor: it selects the same
    prefix the C++ MacroPass files under `OPCODE_VALUE_FAMILY`. If one side stops
    matching what the other emits, the hint goes silently dead — enforced by a
    test, since a name-level tool/skill sync check cannot see it.
    """
    return (macro_name or "").startswith(OPCODE_VALUE_PREFIX)


def mop_word_flips_src(text: str) -> bool:
    """True if a slotted word hands a Src bank back / flips the bank pointer.

    A flip in the last live END slot lands immediately before the next outer
    iteration's START_OP, which is what makes a textual reading of the flip's
    position wrong.
    """
    up = (text or "").upper()
    if "CLEARDVALID" in up:
        return True
    if not any(t in up for t in SRC_FLIP_OP_SUBSTR):
        return False
    return bool(SRC_FLIP_CLR_RE.search(up))


def classify_macro(name: str):
    """Return a role string for a macro name, or None if not of interest.
    Roles: stall | ordered_write | consumer_unpack | consumer_pack | consumer_mop
    | consumer_math (matrix/FPU issue that consumes config — used by mmio-race and
    reconfig_stall.reissues_unit)
    """
    up = name.upper()
    has = lambda s: s in up
    if _instr(name) and any(has(s) for s in STALL_MACRO_SUBSTR):
        return "stall"
    if _instr(name) and any(has(s) for s in ORDERED_WRITE_MACRO_SUBSTR):
        return "ordered_write"
    if not _instr(name):
        return None
    if any(has(s) for s in CONSUMER_UNPACK_SUBSTR):
        return "consumer_unpack"
    if any(has(s) for s in CONSUMER_PACK_SUBSTR):
        return "consumer_pack"
    if any(has(s) for s in CONSUMER_MOP_SUBSTR) and not has("CFG") and not has("BASE"):
        return "consumer_mop"
    if any(has(s) for s in CONSUMER_MATH_SUBSTR):
        return "consumer_math"
    return None


def classify_call(callee: str, callee_text: str):
    """Return a role for a call, or None. Roles: drain:<what> | ordered_write |
    consumer_mop."""
    if callee in DRAIN_CALLS:
        return f"drain:{DRAIN_CALLS[callee]}"
    if any(s in callee_text for s in ORDERED_WRITE_CALLS):
        return "ordered_write"
    if any(s in callee for s in CONSUMER_CALLS):
        return "consumer_mop"
    return None


def is_consumer(role: str) -> bool:
    return role is not None and role.startswith("consumer")


# CFGSHIFTMASK is classified `ordered_write` above (it writes a config word back), and
# cfg-word-overlap + reconfig-stall RELY on that role — it must NOT change. But it is ALSO
# a config-RMW CONSUMER: the ISA (BlackholeA0/.../CFGSHIFTMASK.md; also Quasar) shows it
# READS the target config word (Config[StateID][CfgIndex]) AND a SCRATCH_SEC register as
# sources, combines them via a masked/rotated ALU op, then writes the result back. For
# mmio-race ONLY, treat it as a consumer so a guard placed AFTER it is not mis-credited
# (a RISC MMIO write to SCRATCH_SEC / the config word that a later CFGSHIFTMASK consumes is
# a real write->consume race). Deliberately NOT a classify_macro consumer role — scoping it
# here keeps the shared ordered_write classification (and cfg-word/reconfig counts) intact.
MMIO_ORDERED_WRITE_CONSUMERS = ("CFGSHIFTMASK",)  # instruction-macro substrings


def is_mmio_config_rmw_consumer(fact: dict) -> bool:
    """mmio-race-ONLY: True for an `ordered_write` macro that ALSO reads config state as a
    source (CFGSHIFTMASK), so it consumes a prior RISC MMIO write. Used only to set the
    consumer_after marker; does not affect classify_macro / cfg-word / reconfig."""
    if fact.get("family") != "macro":
        return False
    name = fact.get("name", "")
    return _instr(name) and any(s in name.upper() for s in MMIO_ORDERED_WRITE_CONSUMERS)


# --- Semaphore / mutex protocol (semaphore-handshake checker) ------------------
# Wrapper functions (callee name -> op). RISC-MMIO wrappers + t6 in-stream ones.
SEMAPHORE_CALLS = {
    "semaphore_post": "post",
    "semaphore_get": "get",
    "semaphore_read": "read",
    "t6_semaphore_post": "post",
    "t6_semaphore_get": "get",
    "t6_semaphore_wait_on_max": "wait",
    "t6_semaphore_wait_on_zero": "wait",
    "t6_semaphore_init": "init",
    "t6_mutex_acquire": "mutex_acquire",
    "t6_mutex_release": "mutex_release",
}
# Raw ISA macros (substring, instruction-prefixed).
SEMAPHORE_MACRO_SUBSTR = {
    "SEMINIT": "init",
    "SEMPOST": "post",
    "SEMGET": "get",
    "SEMWAIT": "wait",
    "ATGETM": "mutex_acquire",
    "ATRELM": "mutex_release",
}


def classify_semaphore_call(callee: str):
    return SEMAPHORE_CALLS.get(callee)


def classify_semaphore_macro(name: str):
    if not _instr(name):
        return None
    up = name.upper()
    for sub, op in SEMAPHORE_MACRO_SUBSTR.items():
        if sub in up:
            return op
    return None


def is_semaphore_wrapper_def(fn_name: str) -> bool:
    """True if fn_name is the DEFINITION of a semaphore/mutex wrapper (its body
    contains the primitive by definition) — not a use site."""
    return fn_name in SEMAPHORE_CALLS


def is_ctor_or_dtor(fn_name: str) -> bool:
    """RAII acquire-in-ctor / release-in-dtor is balanced at the object level,
    not per-function, so those are skipped. A destructor's name starts with '~';
    a constructor's captured name is its (CamelCase) TYPE name. Match a CamelCase
    type-like name (leading uppercase AND no underscore). This still classifies a
    bare no-underscore `Capitalized` helper as a ctor/dtor (accepted — LLK funcs
    are snake_case/`_llk_*`, so this is vanishingly unlikely); it does NOT swallow
    a `Capitalized_snake` name (it has an underscore). It is tighter than the
    earlier bare `fn_name[0].isupper()` test, which dropped EVERY capitalized-named
    function (incl. capitalized_snake) from the balance check."""
    if not fn_name:
        return False
    if fn_name.startswith("~"):
        return True
    return fn_name[0].isupper() and "_" not in fn_name


# Semaphore identity. Waits name the semaphore as `semaphore::NAME`; SEMINIT
# names it as `p_stall::SEMAPHORE_n`; the generic wrapper uses a parameterized
# `t6_sem(index)`. These vocabularies do not reconcile statically, so identity
# matching is best-effort and a *parameterized* (generic) init is treated as a
# wildcard that inits any semaphore (see the semaphore-handshake checker).
_SEM_NAME_RE = re.compile(r"semaphore::\s*([A-Za-z_][A-Za-z0-9_]*)")
_SEM_PSTALL_RE = re.compile(r"p_stall::\s*(SEM[A-Za-z0-9_]*)")


def semaphore_target(fact: dict):
    """Return (semaphore_id | None, is_parameterized). `is_parameterized` marks
    a generic init/wait over an index variable (e.g. t6_sem(index))."""
    text = (
        fact.get("arg0", "") if fact.get("family") == "call" else fact.get("text", "")
    )
    # A parameterized/generic op is the `t6_sem(index)` wrapper form ONLY. A bare
    # `"index" in text` test was over-broad: a concrete op like
    # `wait(semaphore::MATH_PACK, tile_index)` would be misread as a wildcard and
    # its real identity discarded.
    if "t6_sem(" in text:
        return None, True
    m = _SEM_NAME_RE.search(text)
    if m:
        return m.group(1), False
    m = _SEM_PSTALL_RE.search(text)  # e.g. p_stall::SEMAPHORE_1 (NOT p_stall::STALL_*)
    if m:
        return m.group(1), False
    return None, False


def condition_drains_unit(operand: str, tokens) -> bool:
    """True if the STALLWAIT condition `operand` waits on any of `tokens`,
    matched at WORD boundaries. Substring matching would be wrong: 'PACK' is a
    substring of 'UNPACK', so `p_stall::UNPACK` (unpacker drain, C1/C2) would be
    misread as a packer drain (C3-C6)."""
    return any(re.search(rf"\b{re.escape(t)}\b", operand) for t in tokens)


def stallwait_wait_operand(text: str) -> str:
    """The DRAIN condition of a STALLWAIT is its wait_res operand(s); the FIRST
    operand (stall_res, e.g. STALL_UNPACK) names the block being held, not the unit
    being drained. Return every top-level argument AFTER the first, joined — WH/BH
    have a single wait_res (2-operand macro), but Quasar's macro is 4-operand
    (`TTI_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0)`) and
    splits the wait condition across the last three, so returning only operand 2
    (which is often `0` on Quasar) would miss the real drain tokens."""
    lp = text.find("(")
    rp = text.rfind(")")
    if lp < 0 or rp <= lp:
        return ""
    inner = text[lp + 1 : rp]
    # Track (), [], <> and {} nesting so a comma inside a template-arg / brace-init
    # (e.g. STALLWAIT(foo<a, b>, cond)) does not split an argument. STALLWAIT
    # operands are plain p_stall:: enums today, so this is hardening, not a live
    # fix.
    depth, start, args = 0, 0, []
    for i, ch in enumerate(inner):
        if ch in "([<{":
            depth += 1
        elif ch in ")]>}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i])
            start = i + 1
    args.append(inner[start:])
    # Join operands 2..N (all wait_res, skipping stall_res at index 0) so the token
    # match sees the Quasar 4-operand condition (idx_2/idx_1/idx_0), not just one.
    return " ".join(a.strip() for a in args[1:]) if len(args) >= 2 else ""


# --- cfg-word-overlap: cfg_defines.h resolution -------------------------------
# The register field written is named in a pointer_write's index_text (e.g.
# THCON_SEC0_REG1_Row_start_section_size_ADDR32) or a cfg_reg_rmw_tensix<FIELD>.
# We resolve those to their 32-bit ADDR32 word via the arch cfg_defines.h — see
# resolve_word (below), which uses _WORD_OFFSET_RE / _RMW_ALIAS_RE.

# Relative path (from the metal repo root) to each arch's cfg_defines.h.
CFG_DEFINES_REL = {
    "wormhole": "tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines/cfg_defines.h",
    "blackhole": "tt_metal/hw/inc/internal/tt-1xx/blackhole/cfg_defines.h",
    "quasar": "tt_metal/tt-llk/tt_llk_quasar/common/inc/cfg_defines.h",
}

# NAME -> integer literal (decimal OR hex), tolerating an integer-suffix
# (U/L/UL/…) and a trailing // comment. Captures _ADDR32 (decimal word index),
# _SHAMT (decimal), and _MASK (hex, pre-positioned 32-bit field mask).
_DEFINE_RE = re.compile(
    r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+"
    r"(0[xX][0-9a-fA-F]+|\d+)[uUlL]*\s*(?://.*)?$"
)


def load_addr32(cfg_defines_path: str) -> dict:
    """Parse `#define NAME <int|hex>` lines from a cfg_defines.h into {name: int}.
    Includes the *_ADDR32 word indices (used by resolve_word) and the *_MASK
    field masks (used by field_bitmask for the masking annotation). A value that
    does not parse as base-0 (e.g. a leading-zero octal) is skipped, not fatal."""
    out = {}
    try:
        with open(cfg_defines_path) as fh:
            for ln in fh:
                m = _DEFINE_RE.match(ln)
                if m:
                    try:
                        out[m.group(1)] = int(m.group(2), 0)  # base 0 -> dec/hex
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def load_thread_fields(cfg_defines_path: str) -> list:
    """The fields of the `// Registers for THREAD` section of a cfg_defines.h: the
    ThreadConfig ones, whose word numbers overlap Config's."""
    out, thread = [], False
    try:
        with open(cfg_defines_path) as fh:
            for ln in fh:
                sec = re.match(r"\s*//\s*Registers for (\w+)", ln)
                if sec:
                    thread = sec.group(1) == "THREAD"
                m = re.match(r"#define\s+(\w+)_ADDR32\s", ln) if thread else None
                if m:
                    out.append(m.group(1))
    except OSError:
        pass
    return out


def wrcfg_word_count(text: str) -> int:
    """A TTI_WRCFG(..., WRCFG_128b, ...) overwrites FOUR consecutive 32-bit config
    words (base..base+3); WRCFG_32b (and everything else) writes one. Returns the
    number of words the write spans so the overlap checker can enumerate them."""
    return 4 if "WRCFG_128B" in (text or "").upper() else 1


def field_bitmask(field_token: str, defines: dict):
    """The pre-positioned 32-bit mask of the bits a field occupies, from its
    sibling *_MASK define. `field_token` is the *_ADDR32 token (e.g.
    STACC_RELU_ApplyRelu_ADDR32). Returns int mask, or None if unresolved."""
    if not field_token:
        return None
    _S = "_ADDR32"
    base = field_token[: -len(_S)] if field_token.endswith(_S) else field_token
    return defines.get(base + "_MASK")


# The EXPLICIT-operand RMW form cfg_reg_rmw_tensix<ADDR32, SHAMT, MASK> carries the
# written mask as its 3rd template operand — which can be WIDER than the anchor
# field's canonical _MASK (e.g. `<Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>` is a
# full-word clobber; `<..._Ystride_ADDR32, ..._SHAMT, ..._Ystride_MASK>` names a mask
# define). The composite alias form cfg_reg_rmw_tensix<FIELD_RMW> has no comma and its
# mask IS the field's _MASK. Matched off the callee text.
_RMW_TEMPLATE_ARGS_RE = re.compile(r"cfg_reg_rmw_tensix\s*<([^>]*)>")


def resolve_write_mask(field_token: str, text: str, defines: dict):
    """The 32-bit mask a cfg RMW write actually modifies. For the EXPLICIT-operand
    form cfg_reg_rmw_tensix<ADDR32, SHAMT, MASK> the 3rd operand is authoritative WHEN
    RESOLVABLE — a literal (e.g. 0xffffffff, a full-word clobber the narrow field
    _MASK would miss) or a *_MASK define (which can span more than the anchor field).
    That is the bug the field-only mask under-reported. For a RUNTIME-VARIABLE operand
    (e.g. hw_relu_mask) the width is unknowable, so KEEP the field's _MASK as a
    best-effort proxy — same basis as the composite <FIELD_RMW> form and as before this
    fix. (Returning None there would DISCARD the writer's bits and could erase an
    overlap the other writers prove, downgrading a real clobber to UNKNOWN.) Returns
    int, or None only when the field itself doesn't resolve (via field_bitmask)."""
    m = _RMW_TEMPLATE_ARGS_RE.search(text or "")
    if m and "," in m.group(1):
        args = [a.strip() for a in m.group(1).split(",")]
        if len(args) >= 3:
            mask_op = args[2]
            try:
                return int(mask_op, 0)  # a literal (0xffffffff / 0 / 42)
            except ValueError:
                pass
            if mask_op in defines:  # a resolvable *_MASK define (may be wider)
                return defines[mask_op]
            # a runtime variable -> unknowable width; fall through to the field _MASK
    return field_bitmask(field_token, defines)


def write_is_atomic_masked(how: str) -> bool:
    """True if the write is a byte-atomic masked RMW (cfg_reg_rmw_tensix / RMWCIB,
    which lower to TT_RMWCIB) — the only mechanism that both preserves sibling
    bits AND is atomic across threads. A full-word write clobbers siblings; a
    software cfg_rmw preserves them but is NOT atomic across threads (needs a
    mutex); REG2FLOP writes bytes without a preserving RMW."""
    h = how.lower()
    return "cfg_reg_rmw_tensix" in h or "rmwcib" in h


def write_is_full_word(how: str) -> bool:
    h = how.upper()
    return "CFG32" in h or "CFG_PTR" in h or "MMIO_PTR" in h or "WRCFG" in h


_WORD_OFFSET_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*_ADDR32)\s*(?:([+\-])\s*(0[xX][0-9a-fA-F]+|\d+))?"
)
# cfg_rmw / cfg_reg_rmw_tensix take a FIELD_RMW composite alias; the sibling
# word-address macro is FIELD_ADDR32.
_RMW_ALIAS_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)_RMW\b")
# An *_ADDR32 word index carrying a NON-LITERAL signed offset, e.g.
# `cfg[FIELD_ADDR32 + i]` in a loop (with a runtime stride). resolve_word resolves
# only the base word (its offset group is a literal), so the span base+1..+N is
# silently lost — has_runtime_word_offset lets the checker surface that as UNRESOLVED
# instead of reducing the write to the base word. The offset must START with an
# IDENTIFIER char (`[A-Za-z_]`) — an unambiguous non-literal (a variable / another
# field), distinguishing `+ i` / `- i` (runtime) from `+ 0x18` / `- 2` (SIGNED
# literal, resolved by resolve_word). A leading-`(?![0-9])` form is wrong: `\s*` can
# match zero and let the lookahead pass on the space before a literal.
_RUNTIME_WORD_OFFSET_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*_ADDR32\s*[+\-]\s*[A-Za-z_]"
)


def has_runtime_word_offset(text: str) -> bool:
    """True if an *_ADDR32 index has a non-literal signed offset (runtime/loop
    stride), so the write may span words beyond the resolved base — unknowable."""
    return bool(_RUNTIME_WORD_OFFSET_RE.search(text or ""))


def resolve_word(text: str, addr32: dict):
    """Resolve the 32-bit CONFIG word an expression writes: find the first
    *_ADDR32 token (+ optional SIGNED literal offset) and look it up. Falls back to
    a *_RMW alias (FIELD_RMW -> FIELD_ADDR32). Returns
    (word:int, field:str) or (None, field_or_None). A non-literal signed offset
    (`+ i` / `- i`) is left for has_runtime_word_offset to surface as UNRESOLVED."""
    m = _WORD_OFFSET_RE.search(text or "")
    if m:
        field = m.group(1)
        base = addr32.get(field)
        if base is None:
            return None, field
        try:  # a malformed offset (e.g. leading-zero '+ 08') must not abort the
            off = int(m.group(3), 0) if m.group(3) else 0  # whole audit (cli.py
        except ValueError:  # doesn't wrap chk.run) — treat as unresolved instead.
            return None, field
        if m.group(2) == "-":  # signed literal: `FIELD_ADDR32 - 2` -> base-2, not base
            off = -off
        return base + off, field
    a = _RMW_ALIAS_RE.search(text or "")
    if a:
        field = a.group(1) + "_ADDR32"
        base = addr32.get(field)
        return (base, field) if base is not None else (None, field)
    return None, None


# NOTE: the register-FILE separation (Config vs ThreadConfig) is decided by the
# WRITE INSTRUCTION, not the field-name prefix — see cfg_word_overlap.py. THCON
# is a sub-range of the Config array (per tt-isa-docs BackendConfiguration.md),
# NOT a separate file, so a field-name/THCON split would be wrong.


# --- Tensix write vs a later RISC store of the same register (tensix-risc-order) ---
# A RISC core that polls a semaphore (`while (semaphore_read(semaphore::X) > 0)`, the
# body of wait_for_idle / wait_for_next_context) and then stores to CONFIG over MMIO
# is ordered only against the Tensix instructions that come BEFORE the SEMGET that
# released X. A Tensix config write the same thread issued AFTER that SEMGET can
# still be queued (e.g. behind a STALLWAIT) when the RISC store lands, and then
# overwrites it.
RISC_POLL_CALLS = ("semaphore_read",)
# A poll wrapper that returns while `arg0 - 1` releases may still be pending:
# wait_for_next_context(n) spins on `count >= n`, so with n = 2 the SEMGET of the
# most recent call may not have executed. Only n = 1 waits for every release.
PARTIAL_POLL_CALLS = ("wait_for_next_context",)


def poll_is_full(call_fact: dict) -> bool:
    """True if a poll call waits until every release issued so far has executed."""
    if call_fact.get("name", "") not in PARTIAL_POLL_CALLS:
        return True
    return (call_fact.get("arg0", "") or "").strip() == "1"


# Config words that hold one unpacker context's state only. With two contexts that
# alternate per call, a wait_for_next_context(2) poll proves the release of the
# call that last used THIS context, so it orders writes to these words (and only
# these). The unprefixed Base_address is context 0's L1 base.
_CNTX_RE = re.compile(r"_cntx(\d+)_")
_BASE0_RE = re.compile(r"_REG\d+_Base_address_ADDR32$")


def _context_of_field(name: str):
    m = _CNTX_RE.search(name)
    if m:
        return int(m.group(1))
    return 0 if _BASE0_RE.search(name) else None


def is_per_context_word(tok: str, addr32: dict) -> bool:
    """True if the config word `tok` names holds fields of a single context only.
    With cfg_defines, every field on the word must belong to the same context
    (Dest_cntx0/1_address share one word, so that word is not per-context).
    Without it, only the full-word Base addresses count."""
    w, field = resolve_word(tok, addr32) if addr32 else (None, None)
    if w is None:
        name = re.sub(r"[+\-]\d+$", "", tok)
        return bool(re.search(r"_Base(_cntx\d+)?_address_ADDR32$", name))
    ctxs = {
        _context_of_field(n)
        for n, v in addr32.items()
        if n.endswith("_ADDR32") and v == w
    }
    return len(ctxs) == 1 and None not in ctxs


# Only the decrementing op releases a "wait until the count drops" poll — the
# context-release idiom. An `== 0` poll released by a SEMPOST is a blind spot.
RELEASE_SEMAPHORE_OPS = ("get",)
# Keeps a literal GPR offset (`p_gpr_pack::TILE_HEADER + 1` is the next GPR).
_GPR_TOKEN_RE = re.compile(
    r"p_gpr\w*::\s*[A-Za-z_]\w*(?:\s*[+\-]\s*(?:0[xX][0-9a-fA-F]+|\d+)\b)?"
)
_GPR_OFFSET_RE = re.compile(r"(p_gpr\w*::[A-Za-z_]\w*)([+\-])(0[xX][0-9a-fA-F]+|\d+)$")
# Keeps a literal word offset (`FIELD_ADDR32 + 2`), so the token resolves to the
# word actually written; a runtime offset (`+ i`) stays outside the token.
_ADDR32_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*_ADDR32\b(?:\s*[+\-]\s*(?:0[xX][0-9a-fA-F]+|\d+)\b)?"
)
# A register's name up to its REG index (THCON_SEC0_REG2_Out_data_format ->
# THCON_SEC0_REG2), to relate a `FIELD_ADDR32 + i` store to the words it spans.
_REG_PREFIX_RE = re.compile(r"^(.*?_REG_?\d+)_")


def _norm_tok(tok: str) -> str:
    """`F_ADDR32 + 0x2` / `F_ADDR32+2` -> `F_ADDR32+2`; `F_ADDR32 + 0` -> `F_ADDR32`."""
    m = _WORD_OFFSET_RE.match(tok)
    if not m or not m.group(3):
        return tok
    try:
        off = int(m.group(3), 0)
    except ValueError:
        return re.sub(r"\s+", "", tok)
    if off == 0:
        return m.group(1)
    return f"{m.group(1)}{m.group(2)}{off}"


def _norm_gpr(tok: str) -> str:
    """`p_gpr::X + 0x1` -> `p_gpr::X+1`; `p_gpr::X + 0` -> `p_gpr::X`."""
    tok = re.sub(r"\s+", "", tok)
    m = _GPR_OFFSET_RE.match(tok)
    if not m:
        return tok
    try:
        off = int(m.group(3), 0)
    except ValueError:
        return tok
    return m.group(1) if off == 0 else f"{m.group(1)}{m.group(2)}{off}"


def ordered_write_target(fact: dict):
    """(namespace, token) of the register an in-stream Tensix write targets:
    namespace "cfg" (Config), "thread" (ThreadConfig, written by SETC16) or "gpr";
    token is the *_ADDR32 word name (cfg/thread) or the p_gpr_*::NAME (gpr).
    (None, None) when it does not resolve (e.g. a SETADC address-counter write)."""
    name = fact.get("name", "")
    text = fact.get("text", "")
    if fact.get("family") == "call":
        if CFG_RMW_TEMPLATE_CALL not in text:
            return None, None
        m = _ADDR32_TOKEN_RE.search(text)
        if m:
            return "cfg", _norm_tok(m.group(0))
        a = _RMW_ALIAS_RE.search(text)
        return ("cfg", a.group(1) + "_ADDR32") if a else (None, None)
    if is_gpr_source_write(name):
        toks = _GPR_TOKEN_RE.findall(text)
        return ("gpr", _norm_gpr(toks[-1])) if toks else (None, None)
    m = _ADDR32_TOKEN_RE.search(text)
    if not m:
        return None, None
    return ("thread" if is_thread_config_write(name) else "cfg"), _norm_tok(m.group(0))


def risc_store_target(pw: dict):
    """(namespace, token, runtime_offset) of a RISC MMIO store (a pointer_write)."""
    idx = pw.get("index_text", "") or ""
    kind, _ = classify_write(pw)
    if kind in GPR_WRITE_KINDS:
        toks = _GPR_TOKEN_RE.findall(idx)
        return ("gpr", _norm_gpr(toks[-1]), False) if toks else (None, None, False)
    if kind in CFG_WRITE_KINDS:
        m = _ADDR32_TOKEN_RE.search(idx)
        return (
            ("cfg", _norm_tok(m.group(0)), has_runtime_word_offset(idx))
            if m
            else (None, None, False)
        )
    return None, None, False


# Direct config/GPR array stores (`cfg[...]`, `regfile[...]`) whose index names no
# register: a local holding the word (`cfg[upk0_reg]`) or a wrapper parameter.
# Generic MMIO pointers (MOP template, reg_write) are not config stores.
_DIRECT_STORE_NS = {
    "cfg32": "cfg",
    "cfg16": "cfg",
    "cfg_ptr": "cfg",
    "cfg_rmw": "cfg",  # as a pointer_write: CFG_RMW_STORE_PRODUCER only
    "regfile_gpr": "gpr",
}


def unresolved_store_ns(pw: dict):
    """The namespace of a direct cfg/GPR store whose target does not resolve to a
    named register, else None."""
    ns = _DIRECT_STORE_NS.get(classify_write(pw)[0])
    if ns is None or risc_store_target(pw)[0]:
        return None
    return ns


def same_register(
    write_tok: str, store_tok: str, store_runtime_off: bool, addr32: dict
) -> bool:
    """True if a Tensix write to `write_tok` can hit the word a RISC store to
    `store_tok` writes. Resolves both through cfg_defines when available; a store
    with a runtime offset (`FIELD_ADDR32 + i`) covers the words after its base that
    belong to the same REG (its span is not known statically)."""
    if write_tok == store_tok:
        return True
    w, _ = resolve_word(write_tok, addr32) if addr32 else (None, None)
    s, _ = resolve_word(store_tok, addr32) if addr32 else (None, None)
    if w is not None and s is not None and w == s:
        return True
    if store_runtime_off:
        wp, sp = _REG_PREFIX_RE.match(write_tok), _REG_PREFIX_RE.match(store_tok)
        if wp and sp and wp.group(1) == sp.group(1):
            return w is None or s is None or w >= s
    return False


# --- reconfig-stall -----------------------------------------------------------
# Candidate functions: names that rewrite config a running unit samples.
RECONFIG_FN_SUBSTR = (
    "reconfig",
    "_uninit",
    "set_packer_strides",
    "program_packer_destination",
    "configure_unpack",
    "configure_pack",
    "set_packer_config",
    "set_unpack_config",
)
# STALLWAIT condition tokens that actually DRAIN an execution unit (not THCON,
# which only orders the GPR->cfg write). Keyed by the writing thread. These are the
# per-sub-unit p_stall bits from ckernel_instr_params.h: the unpacker (WH/BH
# UNPACK0|UNPACK1, Quasar adds UNPACK2) and the packer (WH PACK0..PACK3; Quasar
# PACK0|PACK1; BH only PACK0 — on Quasar/BH the `PACK` alias is just PACK0) are
# DISTINCT drainable bits. This checker does NOT resolve which
# sub-unit a given reconfig targets, so ANY sub-unit drain token counts as a full
# drain of that thread's unit — a stall on the WRONG sub-unit (e.g. draining
# unpacker 0 before an unpacker-1 reconfig) is a semantic miss deliberately left to
# the LLM (see the ReconfigStall blind_spots), NOT a partial-drain state. PACK1..
# PACK3 / UNPACK2 are unused by today's LLK but listed so a future STALLWAIT on a
# bare sub-unit token is still recognized; word-boundary matched (see
# condition_drains_unit), so a listed token can never over-match.
DRAIN_UNIT_TOKENS = {
    "UNPACK": ("UNPACK", "UNPACK0", "UNPACK1", "UNPACK2"),
    "MATH": ("MATH", "WAIT_SFPU"),
    "PACK": ("PACK", "PACK0", "PACK1", "PACK2", "PACK3"),
}
# The MATH thread drives TWO independent engines: the FPU (matrix, `p_stall::MATH`)
# and the SFPU (vector, `p_stall::WAIT_SFPU` == `SFPU1`). Draining one does NOT drain
# the other, so a math reconfig fully drains only when it waits on BOTH — this is the
# ONE thread with a modeled partial-drain state. For UNPACK/PACK any sub-unit token
# counts as a full drain (see DRAIN_UNIT_TOKENS above).
MATH_FPU_TOKENS = ("MATH",)
# The SFPU (vector) DRAIN tokens, across all arches: WAIT_SFPU and its alias SFPU1 (WH
# 0x4000, BH 0x800, Quasar 22). Deliberately EXCLUDES Quasar's SFPU_SRCS_RDY (=19) —
# that is a SOURCES-READY wait (SFPU inputs valid), NOT a drain of the SFPU pipeline, so
# it must not clear a reconfig the SFPU samples. Matched at word boundaries (see
# condition_drains_unit): a bare `"SFPU" in operand` substring would wrongly count
# SFPU_SRCS_RDY (and the STALL_SFPU block-res mask) as a drain. No arch defines SFPU0.
MATH_SFPU_TOKENS = ("WAIT_SFPU", "SFPU1")


def unit_drain_state(operand: str, thread: str):
    """(drains_any, drains_full) for a STALLWAIT wait-condition wrt `thread`'s unit.
    For MATH: FPU + SFPU are separate engines (each matched at word boundaries via
    MATH_FPU_TOKENS / MATH_SFPU_TOKENS) — full drain needs BOTH, partial drains one.
    For UNPACK/PACK any sub-unit drain token counts as a full drain: the sub-units are
    distinct bits but the reconfig's target sub-unit is not resolved (see
    DRAIN_UNIT_TOKENS), so there is no partial state — a wrong-sub-unit stall is a
    semantic miss left to the LLM, not a partial drain."""
    if thread == "MATH":
        fpu = condition_drains_unit(operand, MATH_FPU_TOKENS)
        sfpu = condition_drains_unit(operand, MATH_SFPU_TOKENS)
        return (fpu or sfpu, fpu and sfpu)
    d = condition_drains_unit(operand, DRAIN_UNIT_TOKENS.get(thread, ()))
    return (d, d)


# Config-write macros that write the UNIT-SAMPLED CONFIG register file (the ones
# a reconfig must drain the unit before). Deliberately EXCLUDES SETDMAREG, which
# writes a GPR (a source value for a later REG2FLOP), not a sampled config reg —
# so it must not be mistaken for "the reconfig write".
RECONFIG_WRITE_MACRO_SUBSTR = (
    "REG2FLOP",
    "WRCFG",
    "SETC16",
    "RMWCIB",
    "SETADC",
    "CFGSHIFTMASK",
)

# Latched (not sampled) registers where a THCON-only order is correct and adding
# a unit drain was reverted as over-sync. Substring match on the field name.
LATCHED_FIELDS = ("L1_Dest_addr",)


def is_reconfig_fn(name: str) -> bool:
    n = name.lower()
    return any(s in n for s in RECONFIG_FN_SUBSTR)


# --- srcreg-bank: SrcA/SrcB data-valid handshake ------------------------------
# The dvalid flow-control primitives are the handshake CONTROL POINTS of the
# unpacker<->Matrix-Unit bank handoff. The tool RECALLS these sites (few, clean)
# and flags the one concrete ISA-grounded pattern — a *raw* SETDVALID on
# Blackhole (ISA-unsupported: it corrupts ImpliedSrcBFmt; the supported form is
# UNPACR_NOP(...,SET_DVALID,...)). The bank-flip lockstep, dvalid placement, and
# single-thread-ownership *verdicts* are semantic and stay with the LLM (see the
# SrcRegBank check's blind_spots).
SRCREG_DVALID_OPS = {
    "SETDVALID": "DVALID_SET",
    "CLEARDVALID": "DVALID_CLEAR",
}

# Dest->Src moves. These WRITE a Src bank from Dest, so the Wait Gate's automatic
# `AllowedClient == MatrixUnit` wait — which covers only Matrix Unit instructions
# that READ Src — does not apply to them (MOVD2A.md / MOVD2B.md say so explicitly
# and direct software to STALLWAIT). MOVA2D/MOVB2D are the opposite direction
# (Src->Dest, i.e. Src READERS) and are deliberately NOT listed.
DEST_TO_SRC_MOVE_SUBSTR = ("MOVD2A", "MOVD2B")

# STALLWAIT wait-condition tokens for "the target Src bank is owned by the Matrix
# Unit" (C10/C11 on WH; the same named constants encode different bit VALUES per
# arch, which is why this matches by NAME and never by number).
SRC_BANK_VLD_TOKENS = ("SRCA_VLD", "SRCB_VLD")


# STALLWAIT wait-condition tokens for "the UNPACKER owns the bank" (C8/C9 on WH):
# Src?[Unpackers[i].SrcBank].AllowedClient != Unpackers.
SRC_BANK_CLR_TOKENS = ("SRCA_CLR", "SRCB_CLR")

# Functions whose PURPOSE is publishing a dummy Src bank for a Dest->Src consumer.
# Scoping the unguarded-publication recall to these keeps it a worklist: unscoped,
# ~90% of ALL UNPACR_NOP publications in the tree lack the wait (most are ordinary
# tilize/untilize/matmul publications with no MOVD2A/MOVD2B consumer), which carries
# no signal.
# Both word orders and both nouns occur in-tree: the canonical helper is named
# dest_reuse_dummy_unpack() (llk_unpack_A.h), while the per-op publishers are
# *_dummy_valid_ / *_reuse_dest_*. Listing only one spelling of each left the
# reference implementation of this very fix outside the tool's scope.
DEST_REUSE_PUBLISHER_FN_SUBSTR = (
    "dummy_valid",
    "dummy_unpack",
    "switch_to_reduce",
    "reuse_dest",
    "dest_reuse",
)


def is_dest_reuse_publisher_fn(name: str) -> bool:
    low = name.lower()
    return any(t in low for t in DEST_REUSE_PUBLISHER_FN_SUBSTR)


def macro_args(text: str) -> list:
    """Top-level, comma-separated macro arguments, nesting-aware."""
    lp, rp = text.find("("), text.rfind(")")
    if lp < 0 or rp <= lp:
        return []
    inner, depth, start, args = text[lp + 1 : rp], 0, 0, []
    for i, ch in enumerate(inner):
        if ch in "([<{":
            depth += 1
        elif ch in ")]>}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i])
            start = i + 1
    args.append(inner[start:])
    return [a.strip() for a in args]


# UNPACR_NOP's first operand is Unpacker_Select on every arch, but it is spelled
# three different ways in-tree: the Src register (SrcA / SrcB), the unpacker that
# feeds it (UNP0 / UNP_A -> SrcA, UNP1 / UNP_B -> SrcB), or a bare 0 / 1. Quasar
# uses only the unpacker spelling and several WH/BH sites use UNP0, so keying on
# SrcA/SrcB alone left those publications unattributed - and an unattributed
# publication is silently skipped rather than reported. Anchored, not substring:
# UNP_AB (p_setadc) must not read as UNP_A.
_SRC_A_OPERAND_RE = re.compile(r"\b(?:SRCA|UNP0|UNP_A)\b")
_SRC_B_OPERAND_RE = re.compile(r"\b(?:SRCB|UNP1|UNP_B)\b")


def src_reg_of(text: str):
    """ "A" / "B" from a macro's first operand (e.g. TTI_UNPACR_NOP(SrcA, ...)), else None."""
    args = macro_args(text)
    if not args:
        return None
    a0 = args[0].upper()
    if _SRC_A_OPERAND_RE.search(a0):
        return "A"
    if _SRC_B_OPERAND_RE.search(a0):
        return "B"
    if a0 == "0":
        return "A"
    if a0 == "1":
        return "B"
    return None


# UNPACR_NOP's operand list is per-arch, and the wait-bank select does NOT sit at
# the same operand index on every arch, so the index cannot be applied blind:
#   Blackhole  9 operands: Stall_Clr_Cntrl at index 5, Bank_Clr_Ctrl at index 6.
#   Quasar     6 operands: Stall_Cntrl     at index 2, Bank_Clr_Ctrl at index 3.
#   Wormhole   2 operands: no such operands at all - both controls are packed into
#              the single NoOp immediate (WaitLikeUnpacr<<4, BothBanks<<3) and are
#              named only by the UNP_ZEROSRC_* constants.
# Blackhole's index 5 is Quasar's Nop_type, so reusing it there reads an unrelated
# operand. Both arches happen to place the two bits at <<5 and <<4 in the encoded
# word; it is the OPERAND POSITION that differs.
_UNPACR_NOP_OPERAND_IDX = {
    # arch: (wait-own-bank operand index, clear-both-banks operand index)
    "blackhole": (5, 6),
    "quasar": (2, 3),
}

# These packed constants are WORMHOLE-ONLY BY CONSTRUCTION: Wormhole's UNPACR_NOP takes
# one NoOp immediate, so its controls must be packed into a single value. Blackhole
# takes nine separate operands and Quasar six, and NEITHER header defines the packed
# constants - Blackhole's p_unpacr_nop did carry all three at their Wormhole values,
# under a "bits do not match for UNPACR_NOP" TODO, until the constants and that TODO
# were both dropped for an explicit per-operand contract; Quasar has no p_unpacr_nop at all (it uses p_unpacr).
# So a hit here does not compile today and the check is a RE-INTRODUCTION guard (a
# Wormhole kernel ported across, or Quasar growing a p_unpacr_nop). Were
# UNP_ZEROSRC_STALL_RESET_WR_RDY (0b10001) passed as Blackhole's Unpack_Pop it would
# put bit 0 and bit 4 = Bank_Clr_Ctrl into the word - an unintended BOTH-BANKS clear -
# while the wait bit (bit 5) stayed clear, and TT_UNPACR_NOP / TTI_UNPACR_NOP expand
# straight to TT_OP_UNPACR_NOP without calling TT_UNPACR_NOP_VALID (Quasar has no
# _VALID macro at all), so the overflow would be silent. Stays keyed on the
# operand-form arches rather than naming Blackhole, so Quasar is covered too.
_WH_PACKED_WAIT = "UNP_ZEROSRC_STALL_RESET_WR_RDY"
_WH_PACKED_BOTH = "UNP_ZEROSRC_RESET_ALL_BANKS"
# All three Wormhole-packed p_unpacr_nop constants, with what each WOULD encode if
# dropped into Blackhole's 2-bit Unpack_Pop slot - the natural slot, since the
# legitimate UNP_ZEROSRC lives there:
#   ..._RESET_ALL_BANKS    (0b1001)    -> Src_ClrVal_Ctrl=0b10, i.e. clear to ONE,
#                                         not "reset all banks" (that is Bank_Clr_Ctrl)
#   ..._STALL_RESET_WR_RDY (0b10001)   -> Bank_Clr_Ctrl=1, i.e. clear BOTH banks,
#                                         not "wait like UNPACR" (that is bit 5)
#   ..._SET_DVALID         (0b1000001) -> Clr_to1_fmt_Ctrl=0b01 and Set_Dvalid=0, i.e.
#                                         the DVALID is NEVER published (Set_Dvalid is
#                                         at <<8) - the worst of the three
# UNP_NEGINFSRC (0b101) is deliberately NOT listed: it would land as
# Src_ClrVal_Ctrl=CLR_SRC_NEGINF + Unpack_Pop=CLR_SRC, bit-identical to Blackhole's own
# idiomatic neginf clear, so it is harmless. Blackhole no longer defines it either.
_WH_PACKED_ANY = (
    _WH_PACKED_WAIT,
    _WH_PACKED_BOTH,
    "UNP_ZEROSRC_SET_DVALID",
)

_OPERAND_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def operand_value(arg: str) -> str:
    """An operand's value with inline comments and whitespace stripped.

    In-tree operands are routinely annotated - `1 /* wait like UNPACR */` is the
    canonical guarded form emitted by dest_reuse_dummy_unpack(), and
    `0 /* Stall_Clr_Cntrl */` the annotated default. A raw compare against "1"
    silently fails on the annotated forms, so it read the correct fix as unguarded."""
    return _OPERAND_COMMENT_RE.sub("", arg).strip()


# Set_Dvalid is a named operand on the arches that take separate operands, so a
# publication written with a bare literal (`1 /*Dvalid*/`, common on Quasar) is
# still detectable even though it carries no SET_DVALID token.
_UNPACR_NOP_DVALID_IDX = {"blackhole": 3, "quasar": 1}


def publication_sets_dvalid(text: str, arch: str) -> bool:
    """True if this UNPACR_NOP hands a bank over via a non-zero Set_Dvalid operand."""
    i = _UNPACR_NOP_DVALID_IDX.get(arch)
    if i is None:
        return False
    a = macro_args(text)
    if len(a) <= i:
        return False
    v = operand_value(a[i])
    return bool(v) and v != "0"


_CLEAR_TOKENS = ("ZEROSRC", "CLR_SRC", "CLRSRC", "NEGINFSRC")


def publication_clears_bank(text: str) -> bool:
    """True if this UNPACR_NOP writes the clear value into Unpackers[i].SrcBank.

    Only the ZEROSRC / CLR_SRC family clears data. SET_DVALID does NOT: per
    UNPACR_NOP_SETDVALID.md it sets AllowedClient = MatrixUnit, flips
    Unpackers[i].SrcBank and sets SrcRow, writing no data at all."""
    return any(t in text for t in _CLEAR_TOKENS)


def publication_is_bare_setdvalid(text: str) -> bool:
    """A hand-over with no clear in the same instruction.

    Per UNPACR_NOP_SETDVALID.md this form performs NO wait of its own, so the
    wait-like-UNPACR bit has nothing to select and the pipelined/serializing
    distinction does not apply to it. It must instead INHERIT a wait by sequencing,
    from a preceding real UNPACR or an UNPACR_NOP that does ZEROSRC (either form of
    the wait bit -- the ISA only requires that the predecessor performed a wait), or
    be preceded by an explicit STALLWAIT on the unpacker-owned-bank conditions."""
    return "SET_DVALID" in text and not publication_clears_bank(text)


def publication_bank_controls(text: str, arch: str):
    """(waits_own_bank, clears_both_banks) for one UNPACR_NOP publication.

    Either element is None when this arch or encoding is not modeled; callers must
    treat that as UNKNOWN, never as safe.

    waits_own_bank - the instruction gates on Unpackers[i].SrcBank (the bank it
    actually clears) instead of MatrixUnit.Src?Bank. This is the PIPELINED mode: it
    lets unpack prepare the next bank while math consumes the current one. The
    default (bit clear) waits until MatrixUnit.Src?Bank is back with the unpackers,
    which under the bank-pointer lockstep invariant means no bank is outstanding at
    all - a strictly STRONGER, serializing wait.

    clears_both_banks - the instruction clears BOTH banks of the register, so
    waiting on the unpacker's own bank alone is NOT sufficient: the other bank may
    still belong to the Matrix Unit. The two controls are a matched pair and must
    never both be set."""
    if arch == "wormhole":
        return (_WH_PACKED_WAIT in text, _WH_PACKED_BOTH in text)
    idx = _UNPACR_NOP_OPERAND_IDX.get(arch)
    if idx is None:
        return (None, None)
    wait_i, both_i = idx
    a = macro_args(text)
    if len(a) <= both_i:
        return (None, None)
    return (
        operand_value(a[wait_i]) == "1",
        operand_value(a[both_i]) == "1",
    )


def publication_misuses_packed_wait(text: str, arch: str) -> bool:
    """A Wormhole-shaped packed NoOp constant on an arch whose UNPACR_NOP takes the
    controls as separate operands - the value would land in the wrong bit field. Only
    Wormhole defines these constants today, so this is a re-introduction guard."""
    return arch in _UNPACR_NOP_OPERAND_IDX and any(c in text for c in _WH_PACKED_ANY)


def required_vld_token(name: str):
    """The bank-valid condition a Dest->Src move must be gated on: MOVD2A writes
    SrcA and needs SRCA_VLD; MOVD2B writes SrcB and needs SRCB_VLD. A stall naming
    only the OTHER register proves nothing about the bank being written."""
    up = name.upper()
    if "MOVD2A" in up:
        return "SRCA_VLD"
    if "MOVD2B" in up:
        return "SRCB_VLD"
    return None


# A Src bank flip re-arms the hazard the MATH drain was taken to settle: the drain
# proves the FPU pipe was empty AT THE STALL, so a flipping op issued after it
# re-introduces exactly the in-flight-epilogue race. SETRWC with CLR_A/CLR_B/CLR_AB
# (or the in-tree CLR_SRC alias for one of them) and a matrix op with clr_src both
# flip; CLR_NONE does not (and is the common case in-tree, so it must not be
# mistaken for one). Non-flipping FPU ops - including the MOVD2A/MOVD2B of the
# same burst - do NOT re-arm it.
def is_bank_flip_macro(text: str) -> bool:
    return bool(SRC_FLIP_CLR_RE.search(text))


def is_dest_to_src_move(name: str) -> bool:
    """True for an ISSUED Dest->Src move macro (TTI_MOVD2A / TT_MOVD2B / ...).

    Excludes ``TT_OP_*`` (opcode-VALUE constants, not an issued instruction) —
    consistent with classify_srcreg_macro."""
    if not (name.startswith("TTI_") or name.startswith("TT_")) or name.startswith(
        "TT_OP_"
    ):
        return False
    up = name.upper()
    return any(tok in up for tok in DEST_TO_SRC_MOVE_SUBSTR)


def classify_srcreg_macro(name: str):
    """Return (op_token, role) for a dvalid ISSUE macro, or (None, None).

    Excludes ``TT_OP_*`` (opcode-VALUE constants, not an issued instruction) and
    any ``UNPACR`` family macro — ``UNPACR_NOP(...,SET_DVALID,...)`` is the
    *supported* way to set data-valid, NOT a raw ``SETDVALID``, so it must never
    be mistaken for the raw form the Blackhole flag targets."""
    if not (name.startswith("TTI_") or name.startswith("TT_")) or name.startswith(
        "TT_OP_"
    ):
        return None, None
    up = name.upper()
    if "UNPACR" in up:
        return None, None
    for tok, role in SRCREG_DVALID_OPS.items():
        if tok in up:
            return tok, role
    return None, None


# --- mailbox-sync (lite): in-tree RISC<->RISC FIFO endpoints -------------------
# The functional mailbox surface INSIDE tt-llk is tiny (the T1->T0 dst_index
# hand-off + the debug halt/unhalt handshake); the large mailbox surface (the CB
# tile-address/value broadcast) lives in the compute API / kernels, OUTSIDE the
# headers this tool parses (the kernel/JIT tier — see run.sh --full-jit). So the
# tool RECALLS the in-tree endpoints and their pairing; the balance-over-
# iterations / ordering / deadlock verdict stays with the LLM.
#
# Convention (Mailboxes.md): a mailbox is a DIRECTED FIFO. `mailbox_write(dest)`
# is issued on the SOURCE core and names the DESTINATION thread; `mailbox_read`/
# `mailbox_not_empty(src)` are issued on the DESTINATION core and name the SOURCE
# thread. So a write and a read of the SAME physical FIFO carry DIFFERENT thread
# args — the pairing key is the resolved (source_thread -> dest_thread) channel.
MAILBOX_FIFO_CALLS = {
    "mailbox_write": "write",  # push  — arg0 = DEST thread, issued on SOURCE core
    "mailbox_read": "read",  # blocking pop — arg0 = SOURCE thread, on DEST core
    "mailbox_not_empty": "query",  # non-blocking — arg0 = SOURCE thread, on DEST core
}
# (record_mailbox_value / clear_mailbox_values / debug_mailbox are the L1 debug
# SCRATCH mailbox — a different thing; excluded by matching only the 3 names.)
_THREADID_RE = re.compile(r"ThreadId::\s*([A-Za-z_][A-Za-z0-9_]*)")


def mailbox_op(callee: str):
    return MAILBOX_FIFO_CALLS.get(callee)


# --- cb-sync (kernel tier): circular-buffer credit primitives ------------------
# These live in JIT-compiled kernels OUTSIDE tt-llk; the checker is deterministic
# and committed, but only produces findings when fed a KERNEL fact base (the
# on-request capture — see run.sh --full-jit). Over the tt-llk fact base there are
# no cb_* calls, so it is trivially empty there.
CB_CALLS = {
    "cb_reserve_back": "reserve",  # producer: claim space
    "cb_push_back": "push",  # producer: commit (hand a credit to the consumer)
    "cb_wait_front": "wait",  # consumer: wait for pages
    "cb_pop_front": "pop",  # consumer: release the pages
    # Remote/sharded CB family (asymmetric names — the push is fused with the
    # page write). Balance still pairs reserve<->push / wait<->pop by count.
    "remote_cb_reserve_back": "reserve",
    "remote_cb_push_back_and_write_pages": "push",
    "remote_cb_wait_front": "wait",
    "remote_cb_pop_front": "pop",
    # Thin CB-op wrappers seen in ttnn kernels (SDPA). Curated — non-canonical
    # wrappers are a known partial (see cb_sync blind_spots); add here as found.
    "cb_push_back_hold_wr_ptr": "push",
    "cb_wait_fronts": "wait",
}
# Modern ttnn kernels use the OBJECT/METHOD API: `CircularBuffer cb(id);
# cb.reserve_back(n)`. The callee is the METHOD name (no cb_ prefix) and the CB
# identity is the RECEIVER object, not arg0 (which is the page count). Gate on the
# receiver TYPE so `push_back` on a std::vector is NOT mistaken for a CB push.
CB_METHOD_CALLS = {
    "reserve_back": "reserve",
    "push_back": "push",
    "wait_front": "wait",
    "pop_front": "pop",
}
# CB flow-control object types, matched as a SUBSTRING of recv_type (so template/
# qualified forms resolve). Two API generations, each an OBJECT type + its INTERFACE:
#   - legacy:   CircularBuffer  / (Local)CBInterface
#   - Metal 2.0: DataflowBuffer / (Local)DFBInterface   (dataflow_buffer.h:61 — same
#     reserve_back/push_back/wait_front/pop_front credit quartet)
# The substring form over-matches host-only names (DataflowBufferConfig/Impl,
# LocalDFBInterfaceHost) but those live under tt_metal/impl/ and are path-excluded
# from the kernel fact base (capture.py is_host_path), so no live false-flag.
_CB_RECV_TYPES = ("CircularBuffer", "CBInterface", "DataflowBuffer", "DFBInterface")


def _is_cb_receiver(recv_type: str) -> bool:
    return any(t in (recv_type or "") for t in _CB_RECV_TYPES)


def cb_classify(fact: dict):
    """Return (op, cb_id_key) for a CB flow-control call, or (None, None).
    Free function `cb_reserve_back(cb, n)` -> cb id is arg0; method
    `cb_obj.reserve_back(n)` on a CircularBuffer -> cb id is the RECEIVER object."""
    name = fact.get("name", "")
    if name in CB_CALLS:
        return CB_CALLS[name], (fact.get("arg0", "") or "?").strip() or "?"
    if name in CB_METHOD_CALLS and _is_cb_receiver(fact.get("recv_type", "")):
        return CB_METHOD_CALLS[name], (fact.get("recv", "") or "?").strip() or "?"
    return None, None


# --- noc-sync (kernel tier): NoC semaphore + write-flush primitives ------------
# Remote CREDIT signals — a NoC write that posts a credit (the data-before-credit
# target). NOTE: plain `noc_semaphore_set` is DELIBERATELY EXCLUDED — it is a
# LOCAL store `(*sem_addr)=val` (reset/init of a local semaphore), NOT a remote
# signal, so flagging it would fire NOC_SIGNAL_NO_FLUSH on every local reset.
# `noc_semaphore_set_remote` is the remote (4-byte-write) form and IS a signal.
NOC_SIGNAL_CALLS = {
    "noc_semaphore_inc": "inc",
    "noc_semaphore_inc_multicast": "mcast",
    "noc_semaphore_set_remote": "set",
    "noc_semaphore_set_multicast": "mcast",
    "noc_semaphore_set_multicast_loopback_src": "mcast",
    # Raw remote atomic increments — the low-level form `noc_semaphore_inc` itself
    # lowers to. A kernel that calls these DIRECTLY (dispatch/prefetch fast paths)
    # posts the same remote credit and must land its data first, so they are signals
    # too. Kept unicast ("inc"); they are ATOMIC (see NOC_ATOMIC_SIGNALS).
    "noc_atomic_increment": "inc",
    "noc_fast_atomic_increment": "inc",
}
NOC_WAIT_CALLS = ("noc_semaphore_wait", "noc_semaphore_wait_min")
# A write is "landed" (safe to credit) only after one of these drains the NoC.
NOC_FLUSH_CALLS = (
    "noc_async_write_barrier",
    "noc_async_writes_flushed",
    "noc_async_write_barrier_with_trid",
    "noc_async_write_flushed_with_trid",
)
# The POSTED-writes flush is a SEPARATE, weaker primitive. NoC writes are tracked by
# TWO independent HW counters — posted (NIU_MST_POSTED_WR_REQ_SENT) and non-posted
# (NIU_MST_NONPOSTED_WR_REQ_SENT) — and `noc_async_posted_writes_flushed` polls ONLY
# the posted counter. If the preceding write/inc was issued NON-posted (the common
# default path, e.g. a remote_cb write/inc whose `posted` template arg is false), this
# flush waits on a counter that was never incremented -> it returns immediately and
# provides NO ordering. The tool cannot see a write's posted-ness (a constexpr/template
# property), so a posted-flush is recognized as a flush but classified DISTINCTLY
# ("posted"): it is NEVER placed in the clearing sets, and a credit whose only
# preceding flush is a posted-flush is surfaced with safety=POSTED_FLUSH_ONLY for the
# skill to confirm the write/credit posted-ness (a wrong-counter flush is a silent
# false-clear otherwise). See the dataflow-API posted/non-posted counter split.
NOC_POSTED_FLUSH_CALLS = ("noc_async_posted_writes_flushed",)

# noc_async_full_barrier (free fn) / .async_full_barrier (Noc method) drains ALL
# outstanding NoC transactions — reads AND non-posted writes AND non-posted atomics
# (dataflow_api.h: "all transaction queues will be empty for the current Tensix core").
# It is therefore a strict SUPERSET of every barrier below and satisfies a write-commit,
# an atomic drain, AND a read drain simultaneously — so it is recognized by each of the
# flush/barrier, atomic-barrier, and read-barrier predicates. Defined once here and
# referenced from those predicates (single source) rather than duplicated into each set.
NOC_FULL_BARRIERS = ("noc_async_full_barrier",)
NOC_METHOD_FULL_BARRIER = ("async_full_barrier",)


def noc_op(callee: str):
    """Return inc|set|mcast (a credit SIGNAL) | wait | flush | None."""
    if callee in NOC_SIGNAL_CALLS:
        return NOC_SIGNAL_CALLS[callee]
    if callee in NOC_WAIT_CALLS:
        return "wait"
    if (
        callee in NOC_FLUSH_CALLS
        or callee in NOC_POSTED_FLUSH_CALLS
        or callee in NOC_FULL_BARRIERS
    ):
        return "flush"
    return None


# The WRITE-flush methods on the `Noc` accessor object (noc.async_write_barrier()).
# Read barriers are excluded — they drain reads, not the writes a credit refers to.
NOC_METHOD_FLUSH = (
    "async_write_barrier",
    "async_writes_flushed",
    "async_write_barrier_with_trid",
    "async_write_flushed_with_trid",
)
# Object-method form of the posted-only flush (see NOC_POSTED_FLUSH_CALLS).
NOC_METHOD_POSTED_FLUSH = ("async_posted_writes_flushed",)
_NOC_RECV_TYPES = ("Noc",)

# The modern object API also has credit-SIGNAL methods on the `Semaphore` object
# (noc_semaphore.h) — the object-form parallel of NOC_SIGNAL_CALLS, NOT free
# functions. The multicast forms are unambiguously remote signals. `up` is
# OVERLOADED: `up(uint32_t value)` is a LOCAL increment (no NoC, needs no flush)
# while `up(const Noc&, x, y, value, vc)` is the REMOTE signal — distinguished by
# argument count (local=1, remote>=4), so `up` is a signal only when argc>=2.
# `set(value)` is likewise a LOCAL set (excluded); the remote set is the multicast
# form. Gated on the Semaphore receiver TYPE so an unrelated `.up()` can't match.
NOC_METHOD_SIGNAL_MCAST = (
    "set_multicast",
    "set_multicast_loopback_src",
    "relay_multicast",
    "inc_multicast",
)
# Object-method write credits that are NOT multicast: relay_unicast lowers to
# noc_semaphore_set_remote (a 4-byte remote WRITE) — the object twin of set_remote.
NOC_METHOD_SIGNAL_WRITE = ("relay_unicast",)
_NOC_SIGNAL_RECV_TYPES = ("Semaphore",)


def _is_noc_signal_receiver(recv_type: str) -> bool:
    return any(t in (recv_type or "") for t in _NOC_SIGNAL_RECV_TYPES)


def noc_op_of(fact: dict):
    """Fact-aware noc_op: free-function form, the Noc-method write-flush, OR the
    Semaphore-object credit signals (mcast / write / remote `up`)."""
    op = noc_op(fact.get("name", ""))
    if op:
        return op
    name = fact.get("name", "")
    if (
        name in NOC_METHOD_FLUSH
        or name in NOC_METHOD_POSTED_FLUSH
        or name in NOC_METHOD_FULL_BARRIER
    ) and any(t in (fact.get("recv_type", "") or "") for t in _NOC_RECV_TYPES):
        return "flush"
    if _is_noc_signal_receiver(fact.get("recv_type", "")):
        if name in NOC_METHOD_SIGNAL_MCAST:
            return "mcast"
        if name in NOC_METHOD_SIGNAL_WRITE:
            return "set"
        # `up` is a remote signal only in its NoC-carrying overload (argc>=2);
        # argc==-1 (unknown, pre-argc fact base) is treated as NOT a signal to
        # avoid false NOC_SIGNAL_NO_FLUSH on the local up(value) form.
        if name == "up" and fact.get("argc", -1) >= 2:
            return "inc"
    return None


# Which credit signals are ATOMIC increments vs write-based. `inc_multicast` /
# `noc_semaphore_inc_multicast` lower to a multicast ATOMIC increment, so they are
# atomic despite the "mcast" op label; set/set_multicast/relay_* are writes. The
# checker CLEARS an atomic credit only on a preceding ack BARRIER (the conservative
# choice — see NOC_WRITE_BARRIERS); it clears a write credit on any flush.
NOC_ATOMIC_SIGNALS = (
    "noc_semaphore_inc",
    "noc_semaphore_inc_multicast",
    "inc_multicast",  # Semaphore-object form
    "noc_atomic_increment",  # raw remote-atomic form (see NOC_SIGNAL_CALLS)
    "noc_fast_atomic_increment",
)


def noc_signal_is_atomic(fact: dict) -> bool:
    """True if this credit signal is an atomic increment (a remote atomic, not a
    plain write)."""
    name = fact.get("name", "")
    if name in NOC_ATOMIC_SIGNALS:
        return True
    # remote Semaphore::up(noc, x, y, v) is an atomic increment
    return (
        name == "up"
        and _is_noc_signal_receiver(fact.get("recv_type", ""))
        and fact.get("argc", -1) >= 2
    )


# The two write-completion primitives differ in what they WAIT FOR (see the
# dataflow-API headers under tt_metal/hw/inc/api/dataflow/ and the data-movement doc
# data_movement_doc/general/posted_writes.md): a *barrier* waits for the remote ACK
# (the data has LANDED / been COMMITTED at the destination); a *flushed* only drains
# the initiator's outgoing queue (the write has DEPARTED, not yet committed).
#
# The checker CLEARS an atomic credit only on a preceding barrier — the CONSERVATIVE
# choice, grounded in posted_writes.md: the data-before-credit race is the increment
# observed before the write is COMMITTED, and writes_flushed does not guarantee
# commit. Whether a same-NoC/VC UNICAST atomic is nonetheless safe with just a flush
# (in-issue-order delivery landing the payload first) is a doc-grounded VERDICT —
# the /noc-sync-audit skill decides it against <arch>/NoC/Ordering.md + posted_writes.md,
# the tool does NOT assume it. An ATOMIC MULTICAST (inc_multicast), or ANY credit that
# crosses separate command-buffer FIFOs / different NoCs / a different VC, needs the
# barrier. NOTE a same-VC WRITE multicast (set_multicast) is NOT special here: per
# Ordering.md's same-VC route rule it is transit-ordered PER-RECEIVER exactly like a
# unicast write, so the checker clears it on a flush like a unicast write — it is NOT
# forced to a barrier. (Whether the recipient's NON-overlapping write->write commit
# order holds — not in Ordering.md's guaranteed list — is a /noc-sync-audit skill verdict,
# same as for a unicast write; the checker asserts neither way.)
# So the tool keeps flagging a flush-but-no-barrier ATOMIC (never miss a real race)
# and TAGS it FLUSH_NOT_BARRIER for the skill to confirm, rather than clearing it.
NOC_WRITE_BARRIERS = (
    "noc_async_write_barrier",
    "noc_async_write_barrier_with_trid",
    "async_write_barrier",  # Noc-object method form
    "async_write_barrier_with_trid",
)


def noc_flush_kind(fact: dict):
    """For a fact noc_op_of classifies as 'flush', return the flush strength:
    'barrier' — waits for the remote ACK (data LANDED / committed at the dest)
    'flushed' — initiator's NON-posted queue drained (write DEPARTED, not committed)
    'posted'  — ONLY the posted-writes counter drained; a no-op for non-posted
                writes/incs (a wrong-counter flush). Never clears a credit — see
                NOC_POSTED_FLUSH_CALLS. Distinguished by name so the checker can tag
                a posted-only-cleared credit rather than silently treat it as safe."""
    if noc_op_of(fact) != "flush":
        return None
    name = fact.get("name", "")
    if (
        name in NOC_WRITE_BARRIERS
        or name in NOC_FULL_BARRIERS
        or name in NOC_METHOD_FULL_BARRIER
    ):
        return "barrier"
    if name in NOC_POSTED_FLUSH_CALLS or name in NOC_METHOD_POSTED_FLUSH:
        return "posted"
    return "flushed"


# --- noc-atomic-exit: the ATOMIC-drain barrier + kernel-entry recognition ------
# A non-posted NoC atomic (noc_semaphore_inc / remote Semaphore::up) is tracked by a
# SEPARATE HW counter from writes (noc_nonposted_atomics_acked / NIU_MST_ATOMIC_RESP_
# RECEIVED). A write barrier / writes_flushed does NOT drain it — ONLY these do. Used
# by the noc-atomic-exit check: if a kernel entry issues an atomic and returns without
# draining it, the atomic is in flight at exit — the post-kernel_main firmware epilogue
# does NOT drain atomics in release/Watcher-off builds (it only ASSERTs idle under
# DM_DEDICATED_NOC), so the kernel itself must, or the readiness signal is left pending
# across program teardown / noc_init.
NOC_ATOMIC_BARRIERS = ("noc_async_atomic_barrier",)
NOC_METHOD_ATOMIC_BARRIER = ("async_atomic_barrier",)  # Noc-object method form


def noc_is_atomic_barrier(fact: dict) -> bool:
    """True if the call drains the non-posted ATOMIC counter (free-fn or Noc method).
    noc_async_full_barrier / .async_full_barrier drain the atomic counter too."""
    name = fact.get("name", "")
    if name in NOC_ATOMIC_BARRIERS or name in NOC_FULL_BARRIERS:
        return True
    return (
        name in NOC_METHOD_ATOMIC_BARRIER or name in NOC_METHOD_FULL_BARRIER
    ) and any(t in (fact.get("recv_type", "") or "") for t in _NOC_RECV_TYPES)


# A data-movement kernel's outermost entry body. The NOC-idle-at-exit contract applies
# at the point this returns. (Compute kernels use MAIN/main and rarely issue raw NoC
# atomics; scoped to kernel_main to avoid flagging helper functions whose caller drains.)
KERNEL_ENTRY_NAMES = ("kernel_main",)


def is_kernel_entry(fn_name: str) -> bool:
    return (fn_name or "") in KERNEL_ENTRY_NAMES


# --- noc-read-barrier: inbound READ drained before it is consumed --------------
# An inbound async READ fills a local L1 buffer; its data is present only after a READ
# barrier drains it (noc_async_read_barrier also invalidates the L1 cache on BH). The
# barrier is a DIFFERENT primitive from the write flushes above and drains the read
# counter, not the write counter. Consuming the buffer before the read barrier reads
# stale/partial L1.
NOC_METHOD_READ_BARRIER = ("async_read_barrier", "async_read_barrier_with_trid")


def noc_is_read(fact: dict) -> bool:
    """A free-fn `noc_async_read*` (any variant) or Noc-method `async_read`, EXCLUDING
    the barrier/flush forms (noc_async_read_barrier / noc_async_reads_flushed)."""
    n = fact.get("name", "")
    if n.startswith("noc_async_read") and "barrier" not in n and "flush" not in n:
        return True
    return n == "async_read" and any(
        t in (fact.get("recv_type", "") or "") for t in _NOC_RECV_TYPES
    )


def noc_is_read_barrier(fact: dict) -> bool:
    """A read-drain barrier: free-fn noc_async_read_barrier[_with_trid] or the Noc
    method form. (A bare noc_async_reads_flushed is NOT treated as the drain — it does
    not invalidate the L1 cache, so the checker keeps flagging conservatively.)
    noc_async_full_barrier / .async_full_barrier drain the read counter too."""
    n = fact.get("name", "")
    if n.startswith("noc_async_read_barrier") or n in NOC_FULL_BARRIERS:
        return True
    return (n in NOC_METHOD_READ_BARRIER or n in NOC_METHOD_FULL_BARRIER) and any(
        t in (fact.get("recv_type", "") or "") for t in _NOC_RECV_TYPES
    )


# Ops that CONSUME/forward the just-read buffer downstream: a CB push hands it to the
# compute consumer; tt_memmove forwards it (its guaranteed-16B-aligned path is itself a
# NoC write whose SOURCE is the read buffer). A plain noc_async_write is deliberately
# NOT included — its source may be unrelated to the read (a miss documented in the
# check's blind_spots) — to keep the recall from firing on every read+write kernel.
READ_FORWARD_CALLS = ("tt_memmove",)


def is_read_consumer(fact: dict) -> bool:
    """True if the call consumes/forwards a just-read L1 buffer (CB push or tt_memmove)."""
    if fact.get("name", "") in READ_FORWARD_CALLS:
        return True
    op, _ = cb_classify(fact)
    return op == "push"


def mailbox_thread_arg(arg0: str):
    """Decode a `ThreadId::MathThreadId`-style arg0 to a short thread name
    (UNPACK/MATH/PACK), or None if it isn't a recognizable ThreadId literal
    (e.g. a runtime variable — then the channel end is unresolved)."""
    m = _THREADID_RE.search(arg0 or "")
    if not m:
        return None
    n = m.group(1).upper()
    for key in (
        "UNPACK",
        "MATH",
        "PACK",
    ):  # order-independent: none is a prefix of another
        if n.startswith(key):
            return key
    return None
