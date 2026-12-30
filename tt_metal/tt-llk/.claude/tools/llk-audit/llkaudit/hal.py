# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
The HAL half of the registry: what each Blackhole `hal::` call issues.

The Blackhole LLKs call a HAL (tt_llk_blackhole/llk_lib/hal/) instead of the
TTI_*/TT_* macros, cfg[] stores and t6_* wrappers the checks know. `lower()` adds,
for every HAL call in LLK code, the raw facts that call stands for, at the call's
own position: `hal::sync::wait::stall<Math, MathIdle | SrcAValid>()` becomes a
`TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)` macro fact.
Every check then works on HAL code unchanged, and there is one table to edit when
the HAL changes: this file.

======================  EDIT HERE WHEN THE HAL CHANGES  ========================
* a new HAL function that issues something -> a handler in HANDLERS;
* a new HAL function that issues nothing   -> NO_EFFECT (read its body first);
* a renumbered HAL enum                    -> the bit/value tables below.
A `hal::` call in neither table is NOT assumed harmless: it is reported by the
hal-coverage check (HAL_CALL_UNMODELED). So is a known call whose operand decides
the instruction and does not resolve (HAL_OPERAND_UNRESOLVED).
================================================================================

Operands come from the extractor as expression nodes (see Describer in
llk_extract.cpp). A node has `val` only when clang evaluated it to a constant; an
operand that depends on a template parameter has none and is never guessed.

HAL files are not lowered themselves (HAL_IMPL_RE): there a call is the
implementation of an operation, with the caller's operands still unknown.
"""

from __future__ import annotations

import os
import re

from . import registry

#: The HAL and hal_lib's one pure pass-through (its Transfers are a function of the
#: template parameter; `hal_lib::move<...>()` is lowered at its call sites instead).
HAL_IMPL_RE = re.compile(r"/llk_lib/hal/|/llk_lib/hal_lib/move\.h$")

#: Extractor / lowering fact families consumed by the hal-coverage check.
UNRESOLVED_FAMILY = "hal_unresolved"
UNPARSED_FAMILY = "unparsed"

# --- Enum values (hal/sync.h, hal/fpu.h, hal/counters/rwc.h, ckernel_structs.h) ---
# hal::sync::StallTarget / StallCondition are the STALLWAIT/SEMWAIT operand bits, so
# they equal the p_stall values of ckernel_instr_params.h. Bit -> the p_stall name
# the checks match on.
STALL_TARGET_BITS = {
    0x1: "STALL_TDMA",
    0x2: "STALL_SYNC",
    0x4: "STALL_PACK",
    0x8: "STALL_UNPACK",
    0x10: "STALL_XMOV",
    0x20: "STALL_THCON",
    0x40: "STALL_MATH",
    0x80: "STALL_CFG",
    0x100: "STALL_SFPU",
}
STALL_CONDITION_BITS = {
    0x1: "THCON",
    0x2: "UNPACK0",
    0x4: "UNPACK1",
    0x8: "PACK0",
    0x10: "MATH",
    0x20: "SRCA_CLR",
    0x40: "SRCB_CLR",
    0x80: "SRCA_VLD",
    0x100: "SRCB_VLD",
    0x200: "XMOV",
    0x400: "TRISC_CFG",
    0x800: "WAIT_SFPU",
    0x1000: "CFGEXU",
}
SEM_CONDITION_BITS = {0x1: "STALL_ON_ZERO", 0x2: "STALL_ON_MAX"}
#: Physical index -> the ckernel::semaphore name (BH ckernel_structs.h).
SEMAPHORES = {
    0: "FPU_SFPU",
    1: "MATH_PACK",
    2: "UNPACK_TO_DEST",
    3: "UNPACK_OPERAND_SYNC",
    4: "PACK_DONE",
    5: "UNPACK_SYNC",
    6: "UNPACK_MATH_DONE",
    7: "MATH_DONE",
}
MUTEXES = {0: "REG_RMW", 2: "M2", 3: "THREAD2_ADC", 4: "SFPU"}
RISCV_THREADS = {
    0: "BriscThreadId",
    1: "UnpackThreadId",
    2: "MathThreadId",
    3: "PackThreadId",
}
#: SETRWC/ELW*/MVMUL/GAPOOL/GMPOOL/CLEARDVALID bank-release selectors.
CLR = {0: "CLR_NONE", 1: "CLR_A", 2: "CLR_B", 3: "CLR_AB"}
ACCESS_MMIO, ACCESS_TENSIX_CFG = 0, 1  # hal::cfg::Access
SYNC_MMIO = 0  # hal::sync::Access
SCALAR_TENSIX, SCALAR_MMIO = 0, 1  # hal::scalar::Access
SCOPE_THREAD = 0  # hal::cfg::RegisterScope

# --- Calls that issue no instruction and store nothing -------------------------
# Matched on the qualified name without template arguments. Each was read in its
# definition; most only compute an operand of an enclosing call.
_TO_WORD = "hal::Operation::operator unsigned long"  # implicit conversion to the word
NO_EFFECT = {
    _TO_WORD,
    "hal::gpr",
    "hal::to_underlying",
    "hal::detail::require",  # LLK_ASSERT / constant-evaluation failure
    "hal::detail::make_operation",  # wraps an encoded word; see hal::run
    # cfg field selection, operand factories and RISC/RDCFG-free reads
    "hal::cfg::state_bank",
    "hal::cfg::extract",
    "hal::cfg::StateBank::read",  # RISC config load; loads are not in the fact base
    "hal::cfg::read_word",  # idem
    "hal::cfg::Field::addr32",
    "hal::cfg::Field::mask",
    "hal::cfg::Field::shamt",
    "hal::cfg::Field::has",
    "hal::cfg::Field::abs0",
    # descriptors and views
    "hal::counters::adc::AddrCounter::for_clients",
    "hal::fpu::Fpu::operation",
    "hal::pack::Packer::operation",
    "hal::unpack::Unpacker::operation",
    "hal::tensix_registers::SourceRegister::operation",
    "hal::tensix_registers::DestRegister::operation",
    "hal::unpack::Context::explicit_context",
    "hal::unpack::Context::thread_default",
    "hal::unpack::Context::counter",
    "hal::move::face",
    "hal::move::rows::faces",
    "hal::move::relative_row",
    "hal::move::FaceIndex::row",
    "hal::scalar::immediate",
    "hal::scalar::read",  # one RISC load of the GPR window
    "hal::fpu::Fpu::special_value_flags",  # one RISC load
    # Programs MopCfg over MMIO; those stores are facts of their own in hal/mop.h,
    # as ckernel_template::program()'s are in ckernel_template.h.
    "hal::mop::program",
}
_NO_EFFECT_RE = re.compile(
    r"^hal::(?:[\w:]+::)?(?:operator(?:\||&|\[\]|==|=)|is_valid)$|"
    r"^hal::(?:[\w:]+::)?forEach$"
)

# --- Instruction words ----------------------------------------------------------
_OP_DEFINE_RE = re.compile(r"^#define\s+TT_OP_(\w+?)(?:\(([^)]*)\))?\s+(.*)$")
_OPCODE_RE = re.compile(r"TT_OP\(\s*(0x[0-9a-fA-F]+)")
_FIELD_RE = re.compile(r"\(\((\w+)\)\s*<<\s*(\d+)\)")


def load_opcodes(ckernel_ops_path: str) -> dict:
    """{opcode: (mnemonic, [(operand, shift)])} from the TT_OP_* encodings in an
    arch's ckernel_ops.h, operands in macro order. {} when unreadable."""
    try:
        with open(ckernel_ops_path) as fh:
            text = fh.read().replace("\\\n", " ")
    except OSError:
        return {}
    out = {}
    for ln in text.split("\n"):
        m = _OP_DEFINE_RE.match(ln)
        oc = _OPCODE_RE.search(ln) if m else None
        if not oc:
            continue
        shifts = {n: int(s) for n, s in _FIELD_RE.findall(m.group(3))}
        params = [p.strip() for p in (m.group(2) or "").split(",") if p.strip()]
        if all(p in shifts for p in params):
            out.setdefault(
                int(oc.group(1), 16), (m.group(1), [(p, shifts[p]) for p in params])
            )
    return out


def _bits(value: int, table: dict) -> str:
    names = [f"p_stall::{n}" for b, n in table.items() if value & b]
    return " | ".join(names) or "0"


def _sems(mask: int) -> str:
    return " | ".join(f"semaphore::{n}" for i, n in SEMAPHORES.items() if mask >> i & 1)


def _clr(value: int) -> str:
    return f"p_setrwc::{CLR[value]}" if value in CLR else str(value)


def _src(value: int) -> str:
    return {0: "SrcA", 1: "SrcB"}.get(value, str(value))


#: mnemonic -> {operand index: value -> the token the checks match}. Every other
#: operand is written as its number.
_SYMBOLIC = {
    "STALLWAIT": {
        0: lambda v: _bits(v, STALL_TARGET_BITS),
        1: lambda v: _bits(v, STALL_CONDITION_BITS),
    },
    "SEMWAIT": {
        0: lambda v: _bits(v, STALL_TARGET_BITS),
        1: _sems,
        2: lambda v: _bits(v, SEM_CONDITION_BITS),
    },
    "SEMPOST": {0: _sems},
    "SEMGET": {0: _sems},
    "SEMINIT": {2: _sems},
    "ATGETM": {0: lambda v: f"mutex::{MUTEXES.get(v, v)}"},
    "ATRELM": {0: lambda v: f"mutex::{MUTEXES.get(v, v)}"},
    "UNPACR": {0: _src, 6: lambda v: "p_unpacr::SET_DVALID" if v else "0"},
    "UNPACR_NOP": {
        0: _src,
        3: lambda v: "p_unpacr_nop::SET_DVALID" if v else "0",
        8: lambda v: {1: "p_unpacr_nop::CLR_SRC", 2: "p_unpacr_nop::UNP_NOP"}.get(
            v, str(v)
        ),
    },
    **{
        m: {0: _clr}
        for m in (
            "SETRWC",
            "ELWADD",
            "ELWSUB",
            "ELWMUL",
            "MVMUL",
            "GAPOOL",
            "GMPOOL",
            "CLEARDVALID",
        )
    },
}


class Op:
    """One instruction: a mnemonic and its operands in ckernel_ops.h macro order. An
    operand is an int (known), or text (an expression that did not resolve). `others`
    are the mnemonics it can be instead, when a run-time value selects among
    instructions with the same roles."""

    def __init__(self, mnemonic: str, *operands, unresolved=(), others=()):
        self.mnemonic = mnemonic
        self.others = sorted(set(others) - {mnemonic})
        self.operands = list(operands)
        self.unresolved = [u for u in unresolved if u]

    def args(self) -> str:
        sym = _SYMBOLIC.get(self.mnemonic, {})
        return ", ".join(
            sym[i](v) if isinstance(v, int) and i in sym else str(v)
            for i, v in enumerate(self.operands)
        ) + (f" /* or {', '.join(self.others)} */" if self.others else "")

    def text(self, prefix: str) -> str:
        # An argless instruction is an object-like macro (TTI_NOP).
        return f"{prefix}{self.mnemonic}" + (
            f"({self.args()})" if self.operands else ""
        )


def decode_word(word: int, opcodes: dict):
    """The Op a 32-bit instruction word encodes, or None if the opcode is unknown."""
    got = opcodes.get((word >> 24) & 0xFF)
    if got is None:
        return None
    mnemonic, params = got
    word &= 0xFFFFFF
    ops = []
    for name, shift in params:
        above = [s for _, s in params if s > shift]
        width = (min(above) if above else 24) - shift
        ops.append(word >> shift & ((1 << width) - 1))
    return Op(mnemonic, *ops)


# --- Node helpers ----------------------------------------------------------------
def _val(node):
    return node.get("val") if isinstance(node, dict) else None


def _int(node):
    """The constant a node is, also when every choice of a conditional is the same."""
    v = _val(node)
    if v is None and isinstance(node, dict) and node.get("alts"):
        vals = {_int(a) for a in node["alts"]}
        v = vals.pop() if len(vals) == 1 else None
    return v if isinstance(v, int) else None


def _text(node) -> str:
    """The expression behind a node: a constant's initializer, else its own text."""
    if not isinstance(node, dict):
        return ""
    return re.sub(r"\s+", " ", node.get("init") or node.get("text") or "")


def _member(node, name):
    """Node of a descriptor's member: from its constant value or its initializer."""
    if not isinstance(node, dict):
        return {}
    v = _val(node)
    if isinstance(v, dict):
        return {"val": v[name], "text": str(v[name])} if name in v else {}
    if name in node.get("fields", {}):
        return node["fields"][name]
    if node.get("alts"):
        got = [_member(a, name) for a in node["alts"]]
        return {"alts": got, "text": _text(node)} if all(got) else {}
    if (node.get("call") or {}).get("qual", "").endswith("AddrCounter::for_clients"):
        return _member(node["call"].get("recv_node"), name)
    return {}


def _choices(node) -> list:
    """The leaves of nested conditionals: what the operand can be."""
    if isinstance(node, dict) and node.get("alts"):
        return [x for a in node["alts"] for x in _choices(a)]
    return [node]


def _flags(node):
    """(bits certainly set, complete) of a flag-enum operand. An OR with an unresolved
    side keeps the bits of the other; a conditional keeps those of every choice."""
    v = _int(node)
    if v is not None:
        return v, True
    if isinstance(node, dict) and node.get("alts"):
        alts = [_flags(a) for a in _choices(node)]
        bits = alts[0][0]
        for b, _ in alts[1:]:
            bits &= b
        return bits, all(c for _, c in alts)
    call = node.get("call") if isinstance(node, dict) else None
    if call and call.get("qual", "").endswith("operator|"):
        a, b = (_flags(x) for x in call["args"][:2])
        return a[0] | b[0], a[1] and b[1]
    return 0, False


def _release(node, defaults=0):
    """(operand, unresolved text) of a bank-release selector. A conditional is written
    with every selector it can take, so a possible flip counts as one."""
    if not node:
        return defaults, ""
    vals = [_int(c) for c in _choices(node)]
    if None not in vals:
        if len(set(vals)) == 1:
            return vals[0], ""
        return " /* or */ ".join(_clr(v) for v in vals), ""
    return _text(node), f"bank release {_text(node)}"


def _num(node, default=0):
    if not node:
        return default
    v = _int(node)
    return v if v is not None else (_text(node) or default)


def _expand(node, env=None, depth=0):
    """`node` with every helper it goes through expanded: a hal_lib function by what it
    returns, a variable template by its initializer, their parameters by the caller's
    operands. A parameter with no known operand stays as it is (unresolved)."""
    if not isinstance(node, dict) or depth > 12:
        return node
    env = env or {}
    if node.get("param") in env:
        return env[node["param"]]
    if "val" in node:
        return node
    if node.get("bind"):
        env = _binding(node["bind"], node["bind"]["tparams"], [], env, depth)
    out = {
        k: v
        for k, v in node.items()
        if k not in ("fields", "alts", "call", "ctor", "bind")
    }
    if "fields" in node:
        out["fields"] = {
            k: _expand(v, env, depth + 1) for k, v in node["fields"].items()
        }
    if "alts" in node:
        out["alts"] = [_expand(a, env, depth + 1) for a in node["alts"]]
    if "ctor" in node:
        ctor = dict(node["ctor"])
        ctor["targs"] = [_expand(t, env, depth + 1) for t in ctor.get("targs", [])]
        out["ctor"] = ctor
    if "call" in node:
        call = _expand_call(node["call"], env, depth)
        returns = (call.get("def") or {}).get("returns")
        if returns:
            inner = _binding(
                call, call["def"].get("tparams", []), call["def"]["params"], {}, depth
            )
            got = [_expand(x, inner, depth + 1) for x in returns]
            got = got[0] if len(got) == 1 else {"alts": got}
            # The caller's spelling, the callee's meaning.
            return {**got, "text": node.get("text", ""), "init": _text(node)}
        out["call"] = call
    return out


def _expand_call(call, env=None, depth=0):
    out = dict(call)
    for k in ("targs", "args"):
        out[k] = [_expand(n, env, depth + 1) for n in call.get(k, [])]
    if call.get("recv_node"):
        out["recv_node"] = _expand(call["recv_node"], env, depth + 1)
    return out


def _binding(use, tparams, params, env, depth) -> dict:
    """Parameter name -> operand node of one use of a template or function."""
    out = {}
    for ps, given in ((tparams, use.get("targs", [])), (params, use.get("args", []))):
        for i, p in enumerate(ps):
            n = given[i] if i < len(given) else p.get("default")
            if n is not None:
                out[p["name"]] = _expand(n, env, depth + 1)
    return out


# --- cfg fields --------------------------------------------------------------------
class CfgNames:
    """Names for (scope, word, bits), so a HAL Field is reported and matched as the
    cfg_defines.h field at the same bits. Bits with no define get a HAL_* name, added
    to `defines` so the checks resolve it like any other."""

    def __init__(self, defines: dict, thread_names=()):
        self.defines = defines
        thread = set(thread_names)
        self.by_bits, self.by_word = {}, {}
        for n, addr in list(defines.items()):
            if not n.endswith("_ADDR32") or n.endswith("CFGREG_BASE_ADDR32"):
                continue
            base = n[: -len("_ADDR32")]
            scope = "THREAD" if base in thread else "STATE"
            self.by_bits.setdefault((scope, addr, defines.get(base + "_MASK")), base)
            self.by_word.setdefault((scope, addr), base)

    def field(self, scope, addr, shamt, mask, whole=False) -> str:
        """`whole`: a store of the entire word, named by any field in it when no field
        covers all of it (a 128-bit register, a word of small fields)."""
        got = self.by_bits.get((scope, addr, mask))
        if got is None and whole:
            got = self.by_word.get((scope, addr))
        if got is None:
            got = f"HAL_{scope}_WORD{addr}_MASK{mask:08x}"
            self.by_bits[(scope, addr, mask)] = got
            self.by_word.setdefault((scope, addr), got)
            self.defines[got + "_ADDR32"] = addr
            self.defines[got + "_SHAMT"] = shamt
            self.defines[got + "_MASK"] = mask
        return got


class Field:
    """A resolved hal::cfg::Field descriptor (hal/cfg/field.h)."""

    def __init__(self, v: dict, text: str):
        self.v, self.text = v, text
        self.thread = v["scope"] == SCOPE_THREAD

    @staticmethod
    def of(node, anchor=False):
        """The Field a template argument names. For a whole-word access (`anchor`), a
        field group stands for its Raw member (detail::word_anchor)."""
        v = _val(node)
        if anchor and isinstance(v, dict) and "Raw" in v:
            v = v["Raw"]
        return (
            Field(v, _text(node)) if isinstance(v, dict) and "sec_bits" in v else None
        )

    def at(self, sec: int):
        """(word address, shift, mask) in section `sec`."""
        v, size = self.v, self.v["word_size"]
        bit = (v["base"] + v["word"]) * size + v["shamt0"] + sec * v["sec_bits"]
        shamt, width = bit % size, v["width"]
        mask = 0xFFFFFFFF if width >= 32 else ((1 << width) - 1) << shamt
        return bit // size, shamt, mask


# --- The lowering --------------------------------------------------------------------
class Lowering:
    def __init__(self, fb, opcodes=None, thread_names=()):
        self.fb = fb
        self.opcodes = opcodes or {}
        self.names = CfgNames(fb.addr32, thread_names)
        self.out: list = []
        self.issued: list = []  # (file, begin, end) of hal::run arguments
        self.slotted: list = []  # (file, begin, end) of MOP-building calls
        self.c: dict = {}

    # -- emission -------------------------------------------------------------------
    def _fact(self, family: str, **kw):
        c = self.c
        f = {
            "family": family,
            "file": c["file"],
            "line": c.get("line", 0),
            "off": c["off"],
            "function": c.get("function", ""),
            "hal": self.qual,
        }
        f.update(kw)
        self.out.append(f)

    def macro(self, name, text):
        self._fact("macro", name=name, text=text)

    def call(self, name, arg0="", targs="", **kw):
        self._fact("call", name=name, text=name + targs, arg0=arg0, **kw)

    def store(self, producer, index, kind="call"):
        self._fact(
            "pointer_write",
            op="=",
            provenance_kind=kind,
            producer=producer,
            index_text=index,
        )

    def unresolved(self, reason):
        self._fact(
            UNRESOLVED_FAMILY,
            name=self.qual,
            text=self.c.get("text", ""),
            reason=reason,
        )

    def issue(self, op: Op, why=True):
        """An instruction this call pushes to the thread's stream."""
        if why:
            for u in op.unresolved:
                self.unresolved(u)
        m, args = op.mnemonic, op.operands
        if m in ("SEMPOST", "SEMGET", "SEMINIT", "SEMWAIT") and isinstance(
            args[{"SEMINIT": 2, "SEMWAIT": 1}.get(m, 0)], int
        ):
            return self._semaphore(m, args)
        if m in ("ATGETM", "ATRELM") and isinstance(args[0], int):
            name = "t6_mutex_acquire" if m == "ATGETM" else "t6_mutex_release"
            return self.call(name, op.args())
        self.macro(f"TTI_{m}", op.text("TTI_"))

    def _semaphore(self, m, args):
        """One t6_* wrapper call per semaphore the instruction selects."""
        mask = args[{"SEMINIT": 2, "SEMWAIT": 1}.get(m, 0)]
        for i, sem in SEMAPHORES.items():
            if not mask >> i & 1:
                continue
            arg0 = f"semaphore::{sem}"
            if m == "SEMWAIT":
                targs = (
                    f"<{_bits(args[0], STALL_TARGET_BITS)}>"
                    if isinstance(args[0], int)
                    else ""
                )
                for bit, cond in ((1, "zero"), (2, "max")):
                    if args[2] & bit:
                        self.call(f"t6_semaphore_wait_on_{cond}", arg0, targs)
            else:
                name = {"SEMPOST": "post", "SEMGET": "get", "SEMINIT": "init"}[m]
                self.call(f"t6_semaphore_{name}", arg0)

    def word(self, op: Op):
        """An instruction word this call only encodes: a MOP slot, a replay entry or
        an operand of hal::run (which issues it; then the encoding is not a fact)."""
        at = lambda spans: any(
            f == self.c["file"] and b <= self.c["off"] <= e for f, b, e in spans
        )
        if at(self.issued):
            return
        for u in op.unresolved:
            self.unresolved(u)
        self._fact(
            registry.OPCODE_VALUE_FAMILY,
            name=f"TT_OP_{op.mnemonic}",
            text=op.text("TT_OP_"),
            slotted=at(self.slotted),
        )

    # -- words behind an expression ---------------------------------------------------
    def ops_of(self, node) -> list:
        """The Ops an instruction-word expression can be ([] when unknown)."""
        out = []
        for n in _choices(node):
            if _bare((n.get("call") or {}).get("qual", "")) == _TO_WORD:
                got = self.ops_of(n["call"].get("recv_node") or {})
                if not got:
                    return []
                out += got
                continue
            v = _val(n)
            if isinstance(v, dict):
                v = v.get("word_")
            op = decode_word(v, self.opcodes) if isinstance(v, int) else None
            if op is None:
                call = n.get("call") or {}
                enc = ENCODERS.get(_bare(call.get("qual", "")))
                op = enc(self, call) if enc else None
            if op is None:
                return []
            out.append(op)
        return out

    def slot(self, slot, node):
        """`node` is installed into MOP slot `slot`. A word of the loop body is reported
        only when its slot matters to a check (a flip, a sync op or a wait) or it did not
        resolve, as a TT_OP_* word passed to ckernel_template's constructor is."""
        ops = self.ops_of(node)
        if slot in _BODY_SLOTS:
            matters = lambda o: registry.mop_word_flips_src(o.text("")) or any(
                t in o.mnemonic for t in registry.MOP_WORD_SYNC_SUBSTR
            )
            if ops and not any(map(matters, ops)):
                return
        for text in [o.text("TT_OP_") for o in ops] or [_text(node)]:
            self.call(self.c.get("name", ""), text, mop_slot=slot)

    # -- driver -----------------------------------------------------------------------
    def run(self):
        calls = [
            f
            for f in self.fb.facts
            if f["family"] == "call"
            and f.get("qual", "").lstrip("?").startswith(("hal::", "hal_lib::"))
            and not HAL_IMPL_RE.search(f["file"])
        ]
        for f in calls:
            q = _bare(f["qual"])
            span = (f["file"], f["off"], f.get("end_off", f["off"]))
            if q in ("hal::run", "hal::misc::run"):
                self.issued.append(span)
            elif q in MOP_BUILDERS:
                self.slotted.append(span)
        for f in calls:
            f = _inlined(_expand_call(f))
            self.c, self.qual = f, _bare(f["qual"])
            if self.qual.startswith("hal_lib::") and self.qual not in HANDLERS:
                continue  # LLK code: its own HAL calls are lowered where it is defined
            if self.qual in NO_EFFECT or _NO_EFFECT_RE.match(self.qual):
                continue
            handler = HANDLERS.get(self.qual)
            if handler:
                handler(self, f)
            elif self.qual in ENCODERS:
                self.word(self._encode(f))
            elif self.qual in ISSUERS:
                for op in ISSUERS[self.qual](self, f):
                    self.issue(op)
            else:
                self._fact(
                    UNRESOLVED_FAMILY,
                    name=self.qual,
                    text=f.get("text", ""),
                    reason="",
                )
        self.fb.add_facts(self.out)
        return self.fb

    def _encode(self, call):
        """The word an encoder call returns; clang's own value of it when constant."""
        v = call.get("value")
        if isinstance(v, dict) and isinstance(v.get("word_"), int):
            op = decode_word(v["word_"], self.opcodes)
            if op:
                return op
        return ENCODERS[self.qual](self, call)


def _inlined(call):
    """A call of a hal_lib helper that only issues one instruction, as the HAL call it
    makes with the caller's operands (`hal_lib::matmul_mvmul<AddrMod0, SrcA>()` releases
    SrcA; in the helper itself the release is a parameter). Limited to instruction
    issue and waits: a config, GPR or semaphore write stays one fact, in the helper."""
    seen = 0
    while _bare(call["qual"]) not in HANDLERS and seen < 4:
        d = call.get("def") or {}
        if "body" not in d:
            return call
        env = _binding(call, d.get("tparams", []), d["params"], {}, 0)
        body = _expand_call(d["body"], env)
        body = {**call, "def": None, **body}
        q = _bare(body["qual"])
        if q == _SYNC + "wait::semaphore":
            # Which semaphore is the caller's operand: the helper alone cannot tell.
            named = d["body"].get("targs", []) + d["body"].get("args", [])
            return body if any("param" in n for n in named) else call
        if q in ISSUERS or q in _INLINED_HANDLERS:
            return body
        if not q.startswith("hal_lib::"):
            return call
        call, seen = body, seen + 1
    return call


_INLINED_HANDLERS = ("hal::run", "hal_lib::move")


def is_hal_text(text: str) -> bool:
    """True if an expression clang could not resolve looks like a HAL call."""
    return bool(
        re.search(
            r"\b(?:hal(?:_lib)?|cfg|sync|scalar|replay|mop|rwc|adc|fpu|move|nop)::|"
            r"\b(?:MatrixUnit|Unpacker[01]|Packer0|bank)\.",
            text,
        )
    )


def _bare(qual: str) -> str:
    """A qualified name without template arguments. A member called on an expression
    whose type clang left open is named `?<what produced it>::<member>`; only the
    members in _OPEN_MEMBERS are recognized from that."""
    out, depth = [], 0
    for ch in re.sub(r"operator(<<|>>|<=|>=|<|>)", "operator?", qual):
        depth += (ch == "<") - (ch == ">")
        if depth == 0 and ch != ">":
            out.append(ch)
    q = "".join(out)
    if not q.startswith("?"):
        return q
    root, _, member = q[1:].rpartition("::")
    return _OPEN_MEMBERS.get((root, member), q)


_OPEN_MEMBERS = {
    ("hal::mop::loop", "patch"): "hal::mop::cfg::patch",
    ("hal::mop::cfg::patch", "patch"): "hal::mop::cfg::patch",
    ("hal_lib::reduce_for_unpacker", "operation"): (
        "hal::counters::adc::AddrCounter::operation"
    ),
}


def _arg(call, i=0):
    """Operand i of a call that takes it as a template or a function argument."""
    both = call.get("targs", []) + call.get("args", [])
    return both[i] if i < len(both) else {}


# --- Encoders: a call -> the Op it encodes -------------------------------------------
def _engine(call):
    """(operand 0 of UNPACR*, unresolved) from the Unpacker / Operations receiver."""
    node = call.get("recv_node") or {}
    e = _member(node, "engine")
    if not e and (node.get("call") or {}).get("recv_node"):
        e = _member(node["call"]["recv_node"], "engine")
    v = _int(e)
    return (v, "") if v is not None else (_text(node), f"unpacker {_text(node)}")


def _unpack_transfer(_, c):
    o = _arg(c)
    eng, u = _engine(c)
    handoff = _int(_member(o, "handoff"))
    dv = handoff if handoff is not None else _text(_member(o, "handoff")) or _text(o)
    # No check reads the handoff of a data transfer, so it is not reported.
    return Op(*("UNPACR", eng, 0, 0, 0, 0, 1, dv, 0, 0, 0, 0, 0, 1), unresolved=(u,))


def _clear(eng, u, o, banks=0):
    dv = _int(_member(o, "handoff"))
    wait = _num(_member(o, "wait"), 1)
    return Op(
        "UNPACR_NOP",
        eng,
        0,
        0,
        dv if dv is not None else _text(_member(o, "handoff")) or _text(o),
        0,
        wait,
        banks,
        _num(_member(o, "value")),
        1,
        unresolved=(
            u,
            "" if dv is not None else "source handoff of a clear",
            "" if isinstance(wait, int) else f"clear wait {wait}",
        ),
    )


def _unpack_clear(_, c):
    return _clear(*_engine(c), _arg(c))


def _unpacker_arg(c, i):
    e = _int(_member(c["args"][i], "engine"))
    t = _text(c["args"][i])
    return (e, "") if e is not None else (t, f"unpacker {t}")


def _experimental_clear(_, c):
    o = c["targs"][0] if c.get("targs") else c["args"][1]
    return _clear(*_unpacker_arg(c, 0), o)


def _clear_both_banks(_, c):
    o = c["targs"][0] if c.get("targs") else c["args"][1]
    eng, u = _unpacker_arg(c, 0)
    return Op(
        "UNPACR_NOP",
        eng,
        0,
        0,
        0,
        0,
        0,
        1,
        _num(_member(o, "value")),
        1,
        unresolved=(u,),
    )


def _kinds(node, names):
    """The mnemonics an operation selector can take; all of them when unresolved."""
    vals = [_int(k) for k in _choices(node)]
    return list(names) if None in vals else [names[v] for v in vals]


def _eltwise(_, c):
    o = _arg(c)
    rel, u = _release(_member(o, "release") or o)
    kinds = _kinds(_member(o, "operation"), ("ELWADD", "ELWSUB", "ELWMUL"))
    return Op(
        kinds[0],
        rel,
        _num(_member(o, "dest_write")),
        _num(_member(o, "broadcast")),
        _num(_member(o, "address_modifier")),
        _num(_member(o, "dest_row_offset")),
        unresolved=(u,),
        others=kinds,
    )


def _matmul(_, c):
    o = _arg(c)
    rel, u = _release(_member(o, "release") or o)
    return Op(
        "MVMUL",
        rel,
        _num(_member(o, "broadcast")),
        _num(_member(o, "address_modifier")),
        _num(_member(o, "dest_row_offset")),
        unresolved=(u,),
    )


def _pool(_, c):
    o = _arg(c)
    rel, u = _release(_member(o, "release") or o)
    kinds = _kinds(_member(o, "function"), ("GAPOOL", "GMPOOL"))
    return Op(
        kinds[0],
        rel,
        1,
        _num(_member(o, "address_modifier")),
        0,
        _num(_member(o, "dest_row_offset")),
        unresolved=(u,),
        others=kinds,
    )


_MOVE_RE = re.compile(r"(?:Transfer|Span|Strided)<\s*([\w:]+)\s*,\s*([\w:]+)\s*>")
_MOVES = {
    ("SrcA", "Dst"): "MOVA2D",
    ("SrcB", "Dst"): "MOVB2D",
    ("Dst", "SrcA"): "MOVD2A",
    ("Dst", "SrcB"): "MOVD2B",
    ("SrcB", "SrcA"): "MOVB2A",
}


def _move_op(o):
    """The row-move instruction of a move::Transfer/Span or hal_lib::Strided: the
    register pair is in its type. A Span is a run of that one instruction."""
    first = _member(o, "first")  # hal_lib::Strided {.first = Transfer, ...}
    m = next(
        filter(
            None,
            (
                _MOVE_RE.search(t)
                for t in (o.get("type", ""), first.get("type", ""), _text(o))
            ),
        ),
        None,
    )
    pair = tuple(p.split("::")[-1] for p in m.groups()) if m else ()
    if pair not in _MOVES:
        return None
    at = first if first else o
    a, b = _num(_member(at, "from_row")), _num(_member(at, "to_row"))
    am = _num(_member(at, "address_modifier"))
    rows = _member(_member(at, "number_of_rows") or _member(at, "rows"), "value")
    # The mode operand, written as the rows it (or the whole Span) moves.
    mode = f"{_num(rows, '?')} /* rows */"
    if pair == ("SrcB", "SrcA"):
        return Op("MOVB2A", b, am, mode, a)
    src, dst = (b, a) if pair[0] == "Dst" else (a, b)
    return Op(_MOVES[pair], 0, src, am, mode, dst)


def _move(self, c):
    op = _move_op(_arg(c))
    return op or Op("MOV_UNRESOLVED", unresolved=(f"row move {_text(_arg(c))}",))


def _rwc(o):
    """[SETRWC and/or INCRWC] of a rwc::MathCounter, as detail::plan() selects them."""
    ops = {k: _member(o, k) for k in ("src_a", "src_b", "dest")}
    kinds = [_int(_member(v, "op")) if v else 0 for v in ops.values()]
    for i, v in enumerate(ops.values()):
        if kinds[i] is None:
            # A non-constant update still names its operation by its type.
            m = re.search(
                r"\b(Set|IncrementAndSave|Increment|AdvanceAndReset)\b", _text(v)
            )
            kinds[i] = (
                {"Set": 1, "Increment": 2, "AdvanceAndReset": 3, "IncrementAndSave": 4}[
                    m[1]
                ]
                if m
                else None
            )
    flip, u = _release(_member(o, "flip"))
    fidelity = _int(_member(o, "clear_fidelity"))
    set_ = flip != 0 or fidelity != 0 or 1 in kinds or 4 in kinds or None in kinds
    inc = 2 in kinds
    if not set_ and not inc and 3 in kinds:
        inc = _int(_member(o, "flexible")) == 1
        set_ = not inc
    known = "val" in o or "fields" in o
    out = []
    if set_ or not known:
        why = u if known else f"counter update {_text(o)}"
        out.append(
            Op("SETRWC", flip if known else _text(o), 0, 0, 0, 0, 0, unresolved=(why,))
        )
    if inc:
        out.append(Op("INCRWC", 0, 0, 0, 0))
    return out


def _rwc_operation(_, c):
    return _rwc(c.get("recv_node") or {})[0]


def _adc(o):
    """The address-counter instruction family of an adc::AddrCounter (detail::plan):
    SETADC*, INCADC* or ADDRCR*. One Op stands for the one to four instructions of it an
    update takes; the checks only tell SETADC* from the rest, so XY/ZW is not decided.
    """
    a = _int(_member(o, "action"))
    if a is None:
        return Op(
            "ADC_UNRESOLVED", unresolved=(f"address-counter action of {_text(o)}",)
        )
    return Op({0: "SETADC", 1: "INCADCXY", 2: "ADDRCRXY"}[a], _text(o))


def _pacr(_, c):
    o = _arg(c)
    f = lambda n, d=0: _num(_member(o, n), d)
    return Op(
        "PACR",
        0,
        0,
        f("dest_access"),
        f("address_modifier"),
        0,
        f("datum_override"),
        f("interfaces"),
        0,
        f("concatenation"),
        0,
        0,
        f("boundary"),
    )


def _range(node):
    s, n = _member(node, "start"), _member(node, "count")
    return (_num(s), _num(n)) if s or n else (_text(node), _text(node))


def _sources(c):
    """Selection of a SourceRegister (1 SrcA, 2 SrcB, 3 both) from its type."""
    node = c.get("recv_node") or {}
    t = " ".join(
        (
            node.get("type", ""),
            (node.get("call") or {}).get("recv_node", {}).get("type", ""),
        )
    )
    m = re.search(r"SourceRegister<[\w:]*Sources::(A|B|Both)>", t)
    if m:
        return {"A": 1, "B": 2, "Both": 3}[m.group(1)], ""
    return _text(node), f"source registers {_text(node)}"


def _cleardvalid(_, c):
    sel, u = _sources(c)
    return Op("CLEARDVALID", sel, 0, unresolved=(u,))


def _sem_mask(nodes):
    """(mask, unresolved) of a semaphore selection."""
    mask = 0
    for n in nodes:
        v = _int(n)
        if v is None:
            return _text(n), f"semaphore {_text(n)}"
        mask |= 1 << v
    return mask, ""


def _sem_set(node):
    """A runtime SemaphoreSet operand: one Semaphore or a braced list."""
    v = _val(node)
    if isinstance(v, dict) and "mask_" in v:
        return v["mask_"], ""
    return _sem_mask([node])


def _sem_op(mnemonic):
    def enc(_, c):
        t = c.get("targs", [])
        mask, u = _sem_mask(t) if t else _sem_set(_arg(c))
        return Op(mnemonic, mask, unresolved=(u,))

    return enc


def _sem_init(_, c):
    t, a = c.get("targs", []), c.get("args", [])
    if t:
        (mask, u), lo, hi = _sem_mask(t[2:]), t[0], t[1]
    else:
        (mask, u), lo, hi = _sem_set(a[0]), a[1], a[2]
    return Op("SEMINIT", _num(hi), _num(lo), mask, unresolved=(u,))


def _sem_wait(_, c):
    t, a = c.get("targs", []), c.get("args", [])
    if t:
        target, cond, (mask, u) = t[0], t[1], _sem_mask(t[2:])
    else:
        target, cond, (mask, u) = a[0], a[2], _sem_set(a[1])
    bits, ok = _flags(target)
    cbits, cok = _flags(cond)
    return Op(
        "SEMWAIT",
        bits,
        mask,
        cbits,
        unresolved=(
            u,
            "" if ok else f"stall target {_text(target)}",
            "" if cok else f"semaphore condition {_text(cond)}",
        ),
    )


def _stall(_, c):
    target, cond = _arg(c, 0), _arg(c, 1)
    bits, ok = _flags(target)
    cbits, cok = _flags(cond)
    # Only the bits that are certain are written: an unresolved wait condition is
    # never credited as a drain.
    return Op(
        "STALLWAIT",
        bits,
        cbits,
        unresolved=(
            "" if ok else f"stall target {_text(target)}",
            "" if cok else f"wait condition {_text(cond)}",
        ),
    )


def _mutex(mnemonic):
    def enc(_, c):
        v = _int(_arg(c))
        t = _text(_arg(c))
        return Op(
            mnemonic,
            v if v is not None else t,
            unresolved=("" if v is not None else f"mutex {t}",),
        )

    return enc


def _fixed(mnemonic, *operands):
    return lambda _, c: Op(mnemonic, *operands)


def _texts(mnemonic):
    """An instruction no check reads operands of: they are kept as text."""
    return lambda _, c: Op(
        mnemonic, *[_text(n) for n in c.get("targs", []) + c.get("args", [])] or [0]
    )


_SYNC = "hal::sync::"
_FPU = "hal::fpu::Fpu::"
_UNP = "hal::unpack::Unpacker::"
_TR = "hal::tensix_registers::"

#: Issuing function -> its encoder. The HAL defines each as run(<encoder>), so both
#: forms share one entry; the encoding form's name is derived below.
_PAIRS = {
    _SYNC + "mutex::acquire": _mutex("ATGETM"),
    _SYNC + "mutex::release": _mutex("ATRELM"),
    _SYNC + "semaphore::init": _sem_init,
    _SYNC + "wait::stall": _stall,
    _SYNC + "wait::semaphore": _sem_wait,
    _FPU + "eltwise": _eltwise,
    _FPU + "matmul": _matmul,
    _FPU + "pool": _pool,
    _FPU + "transfer": _move,
    "hal::fpu::experimental::transfer": _move,
    _UNP + "transfer": _unpack_transfer,
    _UNP + "clear": _unpack_clear,
    _UNP + "increment_context_counter": _texts("UNPACR"),
    _UNP + "flush_row_start_cache": _texts("UNPACR"),
    "hal::unpack::experimental::clear": _experimental_clear,
    "hal::unpack::experimental::clear_both_banks": _clear_both_banks,
    "hal::pack::Packer::transfer": _pacr,
    _TR + "SourceRegister::release": _cleardvalid,
    _TR + "SourceRegister::zero_out": _fixed("ZEROSRC", 0, 1, 0, 0),
    _TR + "SourceRegister::transpose": _fixed("TRNSPSRCB"),
    _TR + "SourceRegister::reset_gate_control": _fixed("GATESRCRST", 1, 1),
    _TR + "DestRegister::mark_invalid": _texts("ZEROACC"),
    _TR + "DestRegister::mark_valid": _texts("ZEROACC"),
    "hal::nop::thread": _fixed("NOP"),
    "hal::nop::scalar": _fixed("DMANOP"),
    "hal::nop::vector": _fixed("SFPNOP"),
    "hal::misc::flush_tdma": _texts("FLUSHDMA"),
    "hal::misc::reset_tdma": _fixed("RSTDMA"),
    "hal::misc::tbuf_command": _fixed("TBUFCMD"),
}


def _encoder_name(q: str) -> str:
    """`Fpu::eltwise` -> `Fpu::Operations::eltwise`; `wait::stall` -> `..._operation`."""
    head, _, tail = q.rpartition("::")
    if head.split("::")[-1] in (
        "Fpu",
        "Unpacker",
        "Packer",
        "SourceRegister",
        "DestRegister",
    ):
        return f"{head}::Operations::{tail}"
    return q + "_operation"


ENCODERS = {
    **{_encoder_name(q): e for q, e in _PAIRS.items()},
    _SYNC + "semaphore::post_operation": _sem_op("SEMPOST"),
    _SYNC + "semaphore::get_operation": _sem_op("SEMGET"),
    "hal::counters::rwc::MathCounter::operation": _rwc_operation,
    "hal::counters::adc::AddrCounter::operation": lambda _, c: _adc(
        c.get("recv_node") or {}
    ),
    "hal::replay::get_operation": lambda _, c: Op("REPLAY", *_range(_arg(c)), 0, 0),
    "hal::mop::Runner::operation": _fixed("MOP", 0, 0, 0),
}
ISSUERS = {q: (lambda e: lambda s, c: [e(s, c)])(e) for q, e in _PAIRS.items()}


def _issues(mnemonic):
    return lambda s, c: [_texts(mnemonic)(s, c)]


ISSUERS.update(
    {
        "hal::counters::rwc::set": lambda s, c: _rwc(_arg(c)),
        "hal::counters::adc::set": lambda s, c: [_adc(_arg(c))],
        "hal::replay::run": lambda s, c: [Op("REPLAY", *_range(_arg(c)), 0, 0)],
        "hal::mop::Runner::run": _issues("MOP"),
        "hal::mop::Runner::run_with_runtime_count": _issues("MOP"),
        "hal::mop::Runner::run_with_runtime_mask": _issues("MOP"),
        "hal::mop::Runner::configure_mask_high": _issues("MOP_CFG"),
        "hal::scalar::add": _issues("ADDDMAREG"),
        "hal::scalar::subtract": _issues("SUBDMAREG"),
        "hal::scalar::multiply_low_u16": _issues("MULDMAREG"),
        "hal::scalar::bit_and": _issues("BITWOPDMAREG"),
        "hal::scalar::bit_or": _issues("BITWOPDMAREG"),
        "hal::scalar::bit_xor": _issues("BITWOPDMAREG"),
        "hal::scalar::shift_left": _issues("SHIFTDMAREG"),
        "hal::scalar::shift_right": _issues("SHIFTDMAREG"),
        "hal::scalar::compare": _issues("CMPDMAREG"),
        "hal::scalar::store_stream": _issues("STOREREG"),
    }
)


# --- Handlers: calls that do more than issue one word -------------------------------
def _h_run(self, c):
    """hal::run(word): the word is issued here, wherever it was encoded."""
    node = _arg(c)
    ops = self.ops_of(node)
    for op in ops:
        self.issue(op)
    if not ops:
        self.unresolved(f"issues the instruction word {_text(node)}")


def _h_record(self, c):
    """replay::record<Range[, Behavior]>(callable) / record<[Behavior]>(range, callable):
    REPLAY with Load=1. The recorded instructions are facts of the callable's body."""
    t = c.get("targs", [])
    is_range = lambda n: "BufferRange" in n.get("type", "") + _text(n)
    if t and is_range(t[0]):
        rng, behavior = t[0], t[1:]
    else:
        rng, behavior = c["args"][0], t
    ex = _num(behavior[0]) if behavior else 0  # RecordOnly
    start, count = _range(rng)
    self.issue(Op("REPLAY", start, count, ex, 1))


def _h_mailbox(op):
    def h(self, c):
        v = _int(_arg(c))
        # An unresolved RISC leaves the endpoint UNRESOLVED_ENDPOINT in mailbox-sync.
        name = f"ThreadId::{RISCV_THREADS[v]}" if v in RISCV_THREADS else _text(_arg(c))
        self.call(op, name)

    return h


def _h_sem(name, mnemonic):
    """semaphore::post/get: <S...>() or (set) through Tensix; <Access, S>() or
    <Access>(s) through the selected path."""

    def h(self, c):
        t, a = c.get("targs", []), c.get("args", [])
        nodes = t + a
        if t and t[0].get("type", "").endswith("sync::Access"):
            access, nodes = _int(t[0]), nodes[1:]
            if access is None:
                return self.unresolved(f"semaphore access {_text(t[0])}")
            if access == SYNC_MMIO:
                v = _int(nodes[0])
                if v is None:
                    self.unresolved(f"semaphore {_text(nodes[0])}")
                sem = (
                    f"semaphore::{SEMAPHORES[v]}" if v is not None else _text(nodes[0])
                )
                return self.call(f"semaphore_{name}", sem)
        mask, u = _sem_set(a[0]) if not t else _sem_mask(nodes)
        self.issue(Op(mnemonic, mask, unresolved=(u,)))

    return h


def _h_sem_read(self, c):
    v = _int(_arg(c))
    if v is None:
        self.unresolved(f"semaphore {_text(_arg(c))}")
    self.call(
        "semaphore_read",
        f"semaphore::{SEMAPHORES[v]}" if v is not None else _text(_arg(c)),
    )


def _gpr(node) -> str:
    """The register a hal::gpr<...>() operand names, with its p_gpr_* spelling."""
    t = _text(node)
    m = registry._GPR_TOKEN_RE.search(t)
    if m:
        return m.group(0)
    v = _member(node, "index")
    return f"gpr[{v['text']}]" if v else t


def _h_scalar_set(self, c):
    """scalar::set: two SETDMAREGs, or with Access::MMIO one store to the GPR window
    (Completion::Wait then reads the GPR back, as sync_regfile_write does)."""
    t, a = c.get("targs", []), c.get("args", [])
    gpr = _gpr(a[0])
    if t and t[0].get("type", "").endswith("scalar::Access"):
        access = _int(t[0])
        if access is None:
            return self.unresolved(f"GPR access {_text(t[0])}")
        if access == SCALAR_MMIO:
            self.store("get_regfile_pointer", gpr)
            if len(t) > 1 and _int(t[1]) == 1:
                self.call("sync_regfile_write", gpr, off=c.get("end_off", c["off"]))
            return
    _setdmareg(self, gpr, "LO_16")
    _setdmareg(self, gpr, "HI_16")


def _setdmareg(self, gpr, half):
    self.macro("TTI_SETDMAREG", f"TTI_SETDMAREG(0, 0, 0, {half}({gpr}))")


def _h_half(half):
    return lambda self, c: _setdmareg(self, _gpr(c["args"][0]), half)


def _h_fence(name):
    return lambda self, c: self.call(name)


_BODY_SLOTS = (
    "LOOP_OP0",
    "LOOP_OP1",
    "INSN_A0",
    "INSN_A1",
    "INSN_A2",
    "INSN_A3",
    "INSN_B",
    "SKIP_A0",
    "SKIP_B",
)


def _slot_nodes(c):
    """[(slot, node)] of a mop::loop call (hal/mop.h): the InnerLoop argument splits
    the start op from the end ops; without one the call builds the InnerLoop."""
    a = c["args"]
    inner = [
        i
        for i, n in enumerate(a)
        if n.get("type") == "hal::mop::InnerLoop"
        or _bare((n.get("call") or {}).get("qual", "")) == "hal::mop::loop"
    ]
    if not inner:
        return list(zip(("LOOP_OP0", "LOOP_OP1"), a[1:]))
    k, ends = inner[0], a[inner[0] + 1 :]
    out = [("START_OP", a[1])] if k == 2 else []
    if len(ends) == 2:
        return out + [("END_OP0 then END_OP1", ends[0]), ("END_OP1", ends[1])]
    return out + [("END_OP0", n) for n in ends]


def _h_loop(self, c):
    for slot, node in _slot_nodes(c):
        self.slot(slot, node)


def _h_if_clear(self, c):
    n = len(c["args"])
    slots = {2: ("INSN_A0", "INSN_B")}.get(
        n, ("INSN_A0", "INSN_A1", "INSN_A2", "INSN_A3", "INSN_B")
    )
    for slot, node in zip(slots, c["args"]):
        self.slot(slot, node)


def _h_otherwise(self, c):
    for slot, node in zip(("SKIP_A0", "SKIP_B"), c["args"]):
        self.slot(slot, node)


def _patched_slot(node):
    t = node.get("type", "") + " " + _text(node)
    if "last_outer" in t or "Field<7>" in t:
        return "LOOP0_LAST"
    if "last_inner" in t or "Field<8>" in t:
        return "LOOP1_LAST"
    return None  # outer_count / inner_count: a count, not an instruction


def _h_patch(self, c):
    """cfg.patch(last_outer|last_inner, op), update(field, op), last_outer(op)."""
    a = c["args"]
    if len(a) < 2:
        return  # update(last_outer(op), ...): each argument is a call of its own
    slot = _patched_slot(a[0])
    if slot:
        self.slot(slot, a[1])
    elif not re.search(
        r"(outer|inner)_count|Field<[01]>", a[0].get("type", "") + _text(a[0])
    ):
        if "Update<" not in a[0].get("type", ""):
            self.unresolved(f"MOP word {_text(a[0])}")


def _h_update(self, c):
    """mop::update: waits for the expander, then stores the MopCfg words named by its
    arguments (hal/mop.h). Unlike mop::program, which is ckernel_template::program(),
    this is what LLK code did by hand (`mop_cfg[7] = op`), so the stores are recalled
    at the call."""
    self.call("mop_sync")
    fields = c["args"][:1] if "Field<" in c["args"][0].get("type", "") else c["args"]
    for f in fields:
        self.store("mop_cfg", _text(f), kind="var")
    _h_patch(self, c)


MOP_BUILDERS = {
    "hal::mop::loop": _h_loop,
    "hal::mop::if_clear": _h_if_clear,
    "hal::mop::otherwise": _h_otherwise,
    "hal::mop::cfg::patch": _h_patch,
    "hal::mop::Field::operator()": _h_patch,
    "hal::mop::update": _h_update,
}


# cfg writes. State CFG is the shared Config space, thread CFG the per-thread one.
def _sections(field: Field, node):
    """([section], unresolved text): every section when the operand is unresolved."""
    v = _int(node)
    if v is not None:
        return [v], ""
    return list(range(field.v["count"])), f"section {_text(node)} of {field.text}"


def _write_field(self, access, fnode, snode, count=None, producer_text=""):
    """A value write of one Field. MMIO: a store of the word, a read-modify-write when
    the field is narrower than it (kind cfg_rmw: not atomic). TensixCfgUnit: RMWCIB of
    the field's bytes (state) or SETC16 of the whole 16-bit word (thread)."""
    field = Field.of(fnode, anchor=count is not None)
    if access is None or field is None:
        why = "access path" if access is None else f"field {_text(fnode)}"
        self.unresolved(f"config write: {why} not resolved")
        if access == ACCESS_MMIO:
            self.store("get_cfg_pointer", _text(fnode))
        return
    secs, u = _sections(field, snode)
    if u and not field.thread:
        self.unresolved(f"config write: {u}")
    for sec in secs:
        addr, shamt, mask = field.at(sec)
        scope = "THREAD" if field.thread else "STATE"
        name = self.names.field(scope, addr, shamt, mask, whole=count is not None)
        if access == ACCESS_MMIO:
            if count is None:
                kind = "get_cfg_pointer" if mask == 0xFFFFFFFF else CFG_RMW_STORE
                self.store(kind, f"{name}_ADDR32")
            elif isinstance(count, int):
                for i in range(count):
                    self.store(
                        "get_cfg_pointer", f"{name}_ADDR32" + (f" + {i}" if i else "")
                    )
            else:
                self.store(
                    "get_cfg_pointer",
                    f"{name}_ADDR32 + ({count})".replace("(", "").replace(")", ""),
                )
        elif field.thread:
            self.macro("TTI_SETC16", f"TTI_SETC16({name}_ADDR32, 0)")
        else:
            self.call(
                registry.CFG_RMW_TEMPLATE_CALL,
                targs=f"<{name}_ADDR32, {name}_SHAMT, {mask:#x}>",
            )


#: Producer name of a RISC read-modify-write store of a config word (cfg_rmw kind).
CFG_RMW_STORE = registry.CFG_RMW_STORE_PRODUCER


def _write_from_gpr(self, anchor, snode, targs, gnode):
    """WRCFG of one whole word, or four with GprTransferSize::Bits128."""
    field = Field.of(anchor, anchor=True)
    if field is None or _int(snode) is None:
        return self.unresolved(f"WRCFG destination {_text(anchor)}, {_text(snode)}")
    size = next(
        (n for n in targs if n.get("type", "").endswith("GprTransferSize")), None
    )
    wide = 0 if size is None else _int(size)
    if wide is None:
        self.unresolved(f"WRCFG size {_text(size)}")
    addr, shamt, mask = field.at(_int(snode))
    name = self.names.field("STATE", addr, shamt, mask, whole=True)
    width = "WRCFG_32b" if wide == 0 else "WRCFG_128b"
    self.macro("TTI_WRCFG", f"TTI_WRCFG({_gpr(gnode)}, p_cfg::{width}, {name}_ADDR32)")


def _h_cfg_write(self, c):
    """hal::cfg::write (hal/cfg/access.h), by overload:
    <A, F, S>(value) / <A, F, S, Value>()   one field
    <A, F>(section, value)                  one whole thread word
    <A, F, S[, Size, Completion]>(gpr)      WRCFG
    <MMIO, F, S, Count>(array)              Count whole words
    <A>(set<...>(...) | from_gpr<...>(...), ...)
    """
    t, a = c.get("targs", []), c.get("args", [])
    access = _int(t[0]) if t else None
    if len(t) == 1:
        for node in a:
            ctor = node.get("ctor") or {}
            call = node.get("call") or {}
            if (
                ctor.get("qual", "").startswith("hal::cfg::set")
                and len(ctor.get("targs", [])) >= 2
            ):
                _write_field(self, access, ctor["targs"][0], ctor["targs"][1])
            elif _bare(
                call.get("qual", "")
            ) != "hal::cfg::from_gpr" and "from_gpr" not in _text(node):
                self.unresolved(f"config write operand {_text(node)}")
        return
    if len(t) == 2 and len(a) == 2:
        return _write_field(self, access, t[1], a[0])
    if len(t) < 3:
        return self.unresolved("config write overload")
    if a and ("hal::Gpr<" in a[0].get("type", "") or "gpr" in _text(a[0])):
        return _write_from_gpr(self, t[1], t[2], t[3:], a[0])
    if a and len(t) == 4:
        return _write_field(self, access, t[1], t[2], count=_num(t[3]))
    _write_field(self, access, t[1], t[2])


def _h_from_gpr(self, c):
    t = c["targs"]
    _write_from_gpr(self, t[0], t[1], t[2:], c["args"][0])


def _h_bank_write(self, c):
    _write_field(self, ACCESS_MMIO, c["targs"][0], c["targs"][1])


def _h_bank_write_indexed(self, c):
    """write_indexed<S, F...>(index, value): a branch to one store per field."""
    for f in c["targs"][1:]:
        _write_field(self, ACCESS_MMIO, f, c["targs"][0])


def _h_cfg_read(self, c):
    """read<TensixCfgUnit, F, S>(gpr) is RDCFG; read<MMIO, ...>() a RISC load."""
    access = _int(c["targs"][0])
    if access is None:
        self.unresolved(f"config read access {_text(c['targs'][0])}")
    elif access == ACCESS_TENSIX_CFG:
        self.macro(
            "TTI_RDCFG", f"TTI_RDCFG({_gpr(_arg(c, 3))}, {_text(c['targs'][1])})"
        )


def _h_add_scratch(self, c):
    """CFGSHIFTMASK: adds a Scratch section to a whole state word, in place."""
    t = c["targs"]
    field = Field.of(t[0], anchor=True)
    if field is None or _int(t[1]) is None:
        return self.unresolved(f"CFGSHIFTMASK destination {_text(t[0])}")
    name = self.names.field("STATE", *field.at(_int(t[1])))
    self.macro(
        "TTI_CFGSHIFTMASK",
        f"TTI_CFGSHIFTMASK(1, 0b011, 31, 0, {_num(t[2])}, {name}_ADDR32)",
    )


HANDLERS = {
    **MOP_BUILDERS,
    "hal::run": _h_run,
    "hal::misc::run": _h_run,
    "hal::mop::foreach_mask_bit": lambda self, c: None,  # joins if_clear/otherwise
    "hal::replay::record": _h_record,
    "hal::sync::mailbox::write": _h_mailbox("mailbox_write"),
    "hal::sync::mailbox::read": _h_mailbox("mailbox_read"),
    "hal::sync::mailbox::has_data": _h_mailbox("mailbox_not_empty"),
    "hal::sync::semaphore::post": _h_sem("post", "SEMPOST"),
    "hal::sync::semaphore::get": _h_sem("get", "SEMGET"),
    "hal::sync::semaphore::read": _h_sem_read,
    # The same store_blocking to pc_buf_base[1] / [2] as in ckernel.h.
    "hal::sync::wait::thread_idle": _h_fence("tensix_sync"),
    "hal::sync::wait::mop_expander_idle": _h_fence("mop_sync"),
    "hal::scalar::set": _h_scalar_set,
    "hal::scalar::set_low": _h_half("LO_16"),
    "hal::scalar::set_high": _h_half("HI_16"),
    "hal::cfg::write": _h_cfg_write,
    "hal::cfg::from_gpr": _h_from_gpr,
    "hal::cfg::read": _h_cfg_read,
    "hal::cfg::add_scratch": _h_add_scratch,
    "hal::cfg::StateBank::write": _h_bank_write,
    "hal::cfg::StateBank::write_indexed": _h_bank_write_indexed,
    # One RISC store to a debug register: neither config nor GPR space.
    "hal::fpu::Fpu::clear_special_value_flags": lambda self, c: self.call(
        "reg_write", "RISCV_DEBUG_REG_FPU_STICKY_BITS"
    ),
    "hal_lib::move": lambda self, c: self.issue(_move(self, c)),
}


#: Each arch's instruction encodings, relative to the repo root.
CKERNEL_OPS_REL = {
    "blackhole": "tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel_ops.h",
}


def lower(fb, metal_root=None):
    """Add the raw facts the HAL calls in `fb` stand for (no-op without HAL calls).
    Call after fb.addr32 is set; without `metal_root` no word is decoded and thread
    and state fields are not told apart by name."""
    if not any(f.get("qual") for f in fb.facts):
        return fb
    opcodes, thread = {}, ()
    rel = CKERNEL_OPS_REL.get(fb.arch)
    if metal_root and rel:
        opcodes = load_opcodes(os.path.join(metal_root, rel))
        thread = registry.load_thread_fields(
            os.path.join(metal_root, registry.CFG_DEFINES_REL[fb.arch])
        )
    return Lowering(fb, opcodes, thread).run()
