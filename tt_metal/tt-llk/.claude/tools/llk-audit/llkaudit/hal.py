# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
What the HAL calls in Blackhole LLK code do, as facts the checks know.

The extractor compiles the LLK functions with the HAL inlined and lists what is left of
each call (extractor/hal_effects.h): instruction words, and RISC stores and loads at
device addresses. `lower()` decodes those and adds, at the call's own position, the raw
facts they stand for: the word 0xa2404010 issued by `hal::sync::wait::stall<...>()` is a
`TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | ...)` macro fact. Every check then
works on HAL code unchanged.

Nothing here names a HAL function: a call means what its body does today. What this file
knows is the hardware's side, and the names and encodings of that come from the arch
headers in HEADERS: the TT_OP_* encodings, the p_stall bits, the semaphore, mutex and GPR
numbers, the cfg_defines.h words and the device address map.

An effect that is not known reaches the checks as a finding of hal-coverage, never as
silence: a call that no compiled instance makes, an operand in DECIDING that did not
resolve, an access to an unknown address, code that hal_effects.h does not understand.
That goes for effects whose place is LLK code too (RawFacts): they are the LLK source's own
only when a raw fact accounts for them.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict

from . import registry

#: The HAL headers: facts there describe an implementation, not a use.
HAL_IMPL_RE = re.compile(r"/llk_lib/hal/")
#: Fact families read by the hal-coverage check.
UNRESOLVED_FAMILY = "hal_unresolved"
UNPARSED_FAMILY = "unparsed"

_LLK = "tt_metal/tt-llk/tt_llk_blackhole/common/inc/"
HEADERS = {
    "blackhole": {
        "ops": _LLK + "ckernel_ops.h",
        "stall": _LLK + "ckernel_instr_params.h",
        "sync": _LLK + "ckernel_structs.h",
        "gpr": _LLK + "ckernel_gpr_map.h",
        "map": "tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix.h",
        "cfg": registry.CFG_DEFINES_REL["blackhole"],
    },
}

_OP_DEFINE_RE = re.compile(r"^#define\s+TT_OP_(\w+?)(?:\(([^)]*)\))?\s+(.*)$", re.M)
_CONSTANT_RE = re.compile(r"^\s*constexpr static \S+ (\w+)\s*=\s*(\w+)\s*;", re.M)


class Hardware:
    """The names and encodings of an arch, read from its headers."""

    def __init__(self, texts: dict):
        #: opcode -> (mnemonic, [(shift, width of the operand)]) in macro order
        self.opcodes = {}
        for name, params, body in _OP_DEFINE_RE.findall(
            texts["ops"].replace("\\\n", " ")
        ):
            opcode = re.search(r"TT_OP\(\s*(0x[0-9a-fA-F]+)", body)
            at = {n: int(s) for n, s in re.findall(r"\(\((\w+)\)\s*<<\s*(\d+)\)", body)}
            shifts = [at.get(p.strip()) for p in params.split(",") if p.strip()]
            if opcode and None not in shifts:
                ends = sorted(shifts) + [24]
                self.opcodes.setdefault(
                    int(opcode.group(1), 16),
                    (name, [(s, ends[ends.index(s) + 1] - s) for s in shifts]),
                )
        # p_stall holds the bits of three operands, told apart by their names.
        self.targets, self.conditions, self.sem_conditions = {}, {}, {}
        for n, v in self._struct(texts["stall"], "p_stall"):
            if not v or v & (v - 1):
                continue
            if n.startswith("STALL_ON_"):
                self.sem_conditions[v] = n
            elif n.startswith("STALL_"):
                self.targets[v] = n
            elif not n.startswith("SEMAPHORE_"):
                self.conditions[v] = n
        self.semaphores = {
            v: n
            for n, v in self._struct(texts["sync"], "semaphore")
            if not n.startswith(("NUM_", "SEMAPHORE_"))
        }
        self.mutexes = {v: n for n, v in self._struct(texts["sync"], "mutex")}
        self.gprs = {
            thread: {v: f"{s}::{n}" for n, v in self._struct(texts["gpr"], s)}
            for thread, s in (
                ("", "p_gpr"),
                ("UNPACK", "p_gpr_unpack"),
                ("MATH", "p_gpr_math"),
                ("PACK", "p_gpr_pack"),
            )
        }
        base = dict(re.findall(r"^#define\s+(\w+_BASE)\s+(0x\w+)", texts["map"], re.M))
        self.cfg_base = int(base["TENSIX_CFG_BASE"], 16)
        self.mop_base = int(base["TENSIX_MOP_CFG_BASE"], 16)
        size = re.search(r"#define\s+CFG_STATE_SIZE\s+(\d+)", texts["cfg"])
        self.cfg_words = int(size.group(1)) * 4  # of one of the two state banks

    @staticmethod
    def _struct(text: str, name: str) -> list:
        body = re.search(rf"^struct {name}\b[^{{]*{{(.*?)^}}", text, re.M | re.S)
        found = _CONSTANT_RE.findall(body.group(1)) if body else []
        return [(n, int(v, 0)) for n, v in found if re.fullmatch(r"0x\w+|\d+", v)]

    @classmethod
    def load(cls, arch: str, metal_root: str) -> "Hardware":
        texts = {}
        for key, rel in HEADERS[arch].items():
            with open(os.path.join(metal_root, rel)) as fh:
                texts[key] = fh.read()
        hw = cls(texts)
        # A table that no longer parses must not turn into operands without a name.
        lost = (set(DECIDING) | set(_CFG_OPERAND)) - {m for m, _ in hw.opcodes.values()}
        tables = ("targets", "conditions", "sem_conditions", "semaphores", "mutexes")
        lost |= {t for t in tables if not getattr(hw, t)}
        if lost:
            raise KeyError(
                f"not found in the {arch} headers: {', '.join(sorted(lost))}"
            )
        return hw

    def gpr(self, index: int, thread: str) -> str:
        """The name of a GPR; a thread's map names the first of a group."""
        for names in (self.gprs.get(thread, {}), self.gprs[""]):
            for n in range(4):
                if index - n in names:
                    return names[index - n] + (f" + {n}" if n else "")
        return f"p_gpr::GPR{index}"


# --- Operands --------------------------------------------------------------------------
# A value is (known bits, ((name, bits it can set), ...)); an operand of an instruction is
# the list of the values it can have.
def _values(node) -> list:
    return [(x["v"], tuple(map(tuple, x.get("t", ())))) for x in node]


def _field(value, shift: int, width: int):
    known, terms = value
    mask = (1 << width) - 1
    return (known >> shift) & mask, tuple(
        (name, bits >> shift & mask) for name, bits in terms if bits >> shift & mask
    )


def _names(value) -> str:
    return " and ".join(dict.fromkeys(n for n, _ in value[1]))


def _show(value) -> str:
    known, terms = value
    return " + ".join(
        [_names(value)] * bool(terms) + [str(known)] * bool(known or not terms)
    )


class Op:
    """An instruction and, for each operand, the values it can have."""

    def __init__(self, mnemonic: str, operands):
        self.mnemonic = mnemonic
        self.operands = [list(o) for o in operands]

    def join(self, other: "Op"):
        for mine, new in zip(self.operands, other.operands):
            mine += [v for v in new if v not in mine]

    def number(self, i: int):
        """Operand `i` when it is one known number, else None."""
        o = self.operands[i]
        return o[0][0] if len(o) == 1 and not o[0][1] else None


def decode(value, hw: Hardware):
    """The Op of an instruction word, or None when its opcode is not known. A term that
    reaches the opcode is a run-time operand without a known bound. The encoding requires
    that it fits, so it is taken for the operand it starts in."""
    known, terms = value
    got = hw.opcodes.get(known >> 24)
    if got is None or any(not b & 0xFFFFFF for _, b in terms):
        return None
    bounded = []
    for name, bits in terms:
        if bits >> 24:
            low = (bits & -bits).bit_length() - 1
            fits = [s + w for s, w in got[1] if s <= low < s + w]
            bits &= (1 << fits[0]) - 1 if fits else 0xFFFFFF
        bounded.append((name, bits))
    return Op(got[0], [[_field((known, bounded), s, w)] for s, w in got[1]])


#: mnemonic -> {operand: how its value is written}. These are the operands the checks
#: read, so one that does not resolve is reported (hal-coverage).
#:   targets, conditions, sem_conditions: p_stall bits; only those set in every case are
#:   written, so a wait that is not certain is never credited
#:   release: a source-bank release; one that is possible counts as one
#:   unpacker / semaphore mask / mutex: which one it is about
_RELEASE = {0: "release"}
DECIDING = {
    "STALLWAIT": {0: "targets", 1: "conditions"},
    "SEMWAIT": {0: "targets", 1: "semaphores", 2: "sem_conditions"},
    "SEMPOST": {0: "semaphores"},
    "SEMGET": {0: "semaphores"},
    "SEMINIT": {2: "semaphores"},
    "ATGETM": {0: "mutexes"},
    "ATRELM": {0: "mutexes"},
    "UNPACR": {0: "unpacker"},
    "UNPACR_NOP": {0: "unpacker", 3: "dvalid", 5: "number", 6: "number", 8: "nop_mode"},
    **{
        m: _RELEASE
        for m in "SETRWC ELWADD ELWSUB ELWMUL MVMUL GAPOOL GMPOOL CLEARDVALID".split()
    },
}
_RELEASES = {
    0: "p_setrwc::CLR_NONE",
    1: "p_setrwc::CLR_A",
    2: "p_setrwc::CLR_B",
    3: "p_setrwc::CLR_AB",
}
_WORDS = {
    "unpacker": {0: "SrcA", 1: "SrcB"},
    "dvalid": {0: "0", 1: "p_unpacr_nop::SET_DVALID"},
    "nop_mode": {1: "p_unpacr_nop::CLR_SRC", 2: "p_unpacr_nop::UNP_NOP"},
    "release": _RELEASES,
}
#: The operand that is a cfg word address, and the one that is a GPR.
_CFG_OPERAND = {"WRCFG": 2, "RDCFG": 1, "CFGSHIFTMASK": 5, "SETC16": 0}
_GPR_OPERAND = {"WRCFG": 0, "RDCFG": 0}

#: MopCfg word -> slot (ISA MOPExpander), for template 1 and template 0.
_SLOTS1 = {
    2: "START_OP",
    3: "END_OP0",
    4: "END_OP1",
    5: "LOOP_OP0",
    6: "LOOP_OP1",
    7: "LOOP0_LAST",
    8: "LOOP1_LAST",
}
_SLOTS0 = {
    2: "INSN_B",
    3: "INSN_A0",
    4: "INSN_A1",
    5: "INSN_A2",
    6: "INSN_A3",
    7: "SKIP_A0",
    8: "SKIP_B",
}
#: Slots of the loop body: a word there is only of interest when it is a flip or a sync op.
_BODY_SLOTS = {"LOOP_OP0", "LOOP_OP1"} | set(_SLOTS0.values())
#: Handshakes and register writes: counting one twice would inflate the pairing and
#: shared-word checks.
_SHARED = ("SEM", "AT", "RMWCIB", "SETC16", "WRCFG", "CFGSHIFTMASK", "SETDMAREG")
_RISCV_THREADS = ("BriscThreadId", "UnpackThreadId", "MathThreadId", "PackThreadId")


class CfgNames:
    """Names for (scope, word, bits): the cfg_defines.h field at the same bits. Bits with
    no define get a HAL_* name, added to `defines` so the checks resolve it like any."""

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

    def parts(self, scope: str, addr: int, mask: int) -> list:
        """`mask` as the masks of the fields it consists of, or whole when it is a field
        or not a union of fields."""
        if (scope, addr, mask) in self.by_bits:
            return [mask]
        inside = {
            m
            for s, a, m in self.by_bits
            if (s, a) == (scope, addr) and m and not m & ~mask
        }
        out, left = [], mask
        for m in sorted(inside, key=lambda m: (-m.bit_count(), m)):
            if m & left == m:
                out.append(m)
                left &= ~m
        return out if not left else [mask]

    def field(self, scope: str, addr: int, mask: int = 0xFFFFFFFF) -> str:
        got = self.by_bits.get((scope, addr, mask))
        if got is None and mask == 0xFFFFFFFF:  # the word, named by any field in it
            got = self.by_word.get((scope, addr))
        if got is None:
            got = f"HAL_{scope}_WORD{addr}_MASK{mask:08x}"
            self.by_bits[(scope, addr, mask)] = got
            self.defines[got + "_ADDR32"] = addr
            self.defines[got + "_SHAMT"] = (mask & -mask).bit_length() - 1
            self.defines[got + "_MASK"] = mask
        return got


# --- One call ---------------------------------------------------------------------------
class Call:
    """Turns the traces of one call site into facts. A trace is what one instance of the
    calling function does there. Facts are the union over the traces, so what a template
    parameter decides is complete only when all its values were tried: `tried` keeps what
    each value of the others (`open`) gave, and a difference is reported."""

    def __init__(self, hw: Hardware, names: CfgNames, site: dict):
        self.hw, self.names, self.site = hw, names, site
        # What the facts are said to come from.
        self.source = site.get("name") or site.get("function") or "LLK source"
        self.thread = registry.thread_of_fact(site)
        self.facts: dict = {}  # keyed by content: every trace adds its own
        self.ops: dict = {}  # (mnemonic, slot, n-th in its trace) -> Op
        self.open = ""
        self.tried = defaultdict(lambda: defaultdict(set))
        self.callers = False  # the traces are as seen from the callers
        self.shared = True  # see _SHARED

    # -- facts --------------------------------------------------------------------------
    def fact(self, family, **kw):
        f = {k: self.site.get(k, "") for k in ("file", "line", "off", "function")}
        f.update(family=family, hal=self.source, **kw)
        self.facts.setdefault(tuple(sorted(f.items())), f)

    def call(self, name, arg0="", targs="", **kw):
        self.fact("call", name=name, text=name + targs, arg0=arg0, **kw)

    def macro(self, mnemonic, args):
        # An instruction without operands is an object-like macro (TTI_NOP).
        text = f"TTI_{mnemonic}" + (f"({', '.join(args)})" if args else "")
        self.fact("macro", name=f"TTI_{mnemonic}", text=text)

    def store(self, producer, index, kind="call"):
        self.fact(
            "pointer_write",
            op="=",
            provenance_kind=kind,
            producer=producer,
            index_text=index,
        )

    def unresolved(self, reason):
        text = self.site.get("text", "")
        self.fact(UNRESOLVED_FAMILY, name=self.source, text=text, reason=reason)

    # -- instructions ---------------------------------------------------------------------
    def operand(self, op: Op, i: int, kind) -> str:
        values = op.operands[i]
        known = [v for v, terms in values if not terms]
        table = getattr(self.hw, kind, None) if kind else None
        if kind in ("targets", "conditions", "sem_conditions"):
            bits = values[0][0]
            for v, _ in values:
                bits &= v
            names = [f"p_stall::{n}" for b, n in table.items() if bits & b]
            unnamed = bits & ~sum(table)
            return " | ".join(names + [f"{unnamed:#x}"] * bool(unnamed)) or "0"
        if kind == "mutexes":
            return f"mutex::{table.get(known[0], known[0])}" if known else "?"
        words = _WORDS.get(kind, {})
        return " /* or */ ".join(
            dict.fromkeys(
                words.get(v[0], _show(v)) if not v[1] else _show(v) for v in values[:5]
            )
        ) + " /* or others */" * (len(values) > 5)

    def issue(self, op: Op, slot=""):
        """An instruction in the thread's stream, or a word in a MOP slot."""
        m, kinds = op.mnemonic, DECIDING.get(op.mnemonic, {})
        whys = []
        for i, kind in kinds.items():
            names = [_names(v) for v in op.operands[i] if v[1]]
            several = kind in ("semaphores", "mutexes", "sem_conditions")
            if several and len(op.operands[i]) > 1:
                names.append("one of several")
            if names:
                whys.append(f"{m} {kind.replace('_', ' ')}: {names[0]}")
        args = [self.operand(op, i, kinds.get(i)) for i in range(len(op.operands))]
        if m in _CFG_OPERAND:
            whys += self.cfg_operand(op, args)
        if whys:
            self.unresolved("; ".join(whys))
        if slot:
            text = f"TT_OP_{m}({', '.join(args)})" if args else f"TT_OP_{m}"
            matters = registry.mop_word_flips_src(text) or any(
                t in m for t in registry.MOP_WORD_SYNC_SUBSTR
            )
            if slot not in _BODY_SLOTS or matters or whys:
                self.call("", text, mop_slot=slot)
        elif m.startswith("SEM") and not whys:
            self.semaphore(op, args)
        elif m in ("ATGETM", "ATRELM") and not whys:
            self.call(
                "t6_mutex_acquire" if m == "ATGETM" else "t6_mutex_release", args[0]
            )
        elif m == "SETDMAREG" and op.number(0) == 0 and op.number(3) is not None:
            half = "HI_16" if op.number(3) & 1 else "LO_16"
            gpr = self.hw.gpr(op.number(3) >> 1, self.thread)
            self.macro(m, args[:3] + [f"{half}({gpr})"])
        else:
            self.macro(m, args)

    def cfg_operand(self, op: Op, args: list) -> list:
        """Write the cfg word and the GPR of `op` by name; the reasons they are unknown."""
        i = _CFG_OPERAND[op.mnemonic]
        scope = "THREAD" if op.mnemonic == "SETC16" else "STATE"
        if op.mnemonic in _GPR_OPERAND and op.number(0) is not None:
            args[0] = self.hw.gpr(op.number(0), self.thread)
        if op.mnemonic == "WRCFG":
            args[1] = "p_cfg::WRCFG_128b" if op.number(1) else "p_cfg::WRCFG_32b"
        if op.number(i) is None:
            return [f"{op.mnemonic} config word: {args[i]}"]
        args[i] = self.names.field(scope, op.number(i)) + "_ADDR32"
        return []

    def semaphore(self, op: Op, args: list):
        """One t6_* wrapper call per semaphore the instruction selects."""
        m = op.mnemonic
        mask = op.number({"SEMINIT": 2, "SEMWAIT": 1}.get(m, 0))
        for i, name in self.hw.semaphores.items():
            if not mask >> i & 1:
                continue
            if m == "SEMWAIT":
                for word, on in (("ZERO", "zero"), ("MAX", "max")):
                    if word in args[2]:
                        self.call(
                            f"t6_semaphore_wait_on_{on}",
                            f"semaphore::{name}",
                            f"<{args[0]}>",
                        )
            else:
                kind = {"SEMPOST": "post", "SEMGET": "get", "SEMINIT": "init"}[m]
                self.call(f"t6_semaphore_{kind}", f"semaphore::{name}")

    def word(self, value, slot, count):
        """Collect one word; the traces and choices of the same instruction are joined."""
        op = decode(value, self.hw)
        if op is None:
            what = _names(value) or f"{value[0]:#x}"
            if slot:
                self.call("", what, mop_slot=slot)
            if not slot or value != (0, ()):  # 0 fills a slot that is never issued
                self.unresolved(f"instruction word: {what}")
            return
        self.note(op, slot)
        # Which register, or which unpacker: each is a fact of its own.
        i = _CFG_OPERAND.get(op.mnemonic)
        for j, kind in DECIDING.get(op.mnemonic, {}).items():
            # Which of several an instance means is not known, unless its callers tell.
            told = self.callers and kind in ("semaphores", "mutexes")
            i = j if kind == "unpacker" or told else i
        which = () if i is None else tuple(map(str, op.operands[i]))
        key = (op.mnemonic, slot, which, count[op.mnemonic, slot, which])
        count[op.mnemonic, slot, which] += 1
        if key in self.ops:
            self.ops[key].join(op)
        else:
            self.ops[key] = op

    # -- traces ------------------------------------------------------------------------------
    def trace(self, effects: list):
        self.run, self.whole = (0, ""), set()  # the array of config words being stored
        count = defaultdict(int)
        masks: dict = {}  # cfg word -> bits written by RMWCIB, which writes one byte
        mop: dict = {}
        self.loaded, stored = set(), set()
        for e in effects:
            k = e["k"]
            if k == "opaque":
                self.unresolved(f"not understood: {e['text']}")
            elif k == "replay":
                key = ("REPLAY", "", (), count["REPLAY"])
                count["REPLAY"] += 1
                op = Op("REPLAY", [_values(a) for a in e["args"]])
                self.ops.setdefault(key, op).join(op)
            elif k == "issue":
                seen = dict(count)
                for v in _values(e["value"]):
                    op = decode(v, self.hw)
                    if op and not self.shared and op.mnemonic.startswith(_SHARED):
                        continue
                    if self.byte_write(v, masks):
                        continue
                    once = defaultdict(int, seen)
                    self.word(v, "", once)
                    for key, n in once.items():
                        count[key] = max(count[key], n)
            elif k == "store":
                stored |= {a[0] for a in _values(e["addr"])}
                for addr in _values(e["addr"]):
                    self.access(addr, _values(e["value"]), mop)
            else:
                for addr in _values(e["addr"]):
                    self.loaded.add(addr)
                    self.read(addr, addr[0] in stored)
        for word, mask in masks.items():
            for part in self.names.parts("STATE", word, mask):
                name = self.names.field("STATE", word, part)
                self.call(
                    registry.CFG_RMW_TEMPLATE_CALL,
                    targs=f"<{name}_ADDR32, {name}_SHAMT, {part:#x}>",
                )
        self.slots(mop)

    def note(self, op: Op, slot: str):
        kinds = dict(DECIDING.get(op.mnemonic, {}))
        if op.mnemonic in _CFG_OPERAND or op.mnemonic.startswith("RMWCIB"):
            kinds[_CFG_OPERAND.get(op.mnemonic, 2)] = "config word"
        for i, kind in kinds.items():
            what = f"{op.mnemonic} {kind.replace('_', ' ')}"
            self.tried[what, slot][self.open].update(op.operands[i])

    def byte_write(self, value, masks: dict) -> bool:
        op = decode(value, self.hw)
        if op is None or not op.mnemonic.startswith("RMWCIB"):
            return False
        self.note(op, "")
        mask, word = op.number(0), op.number(2)
        if mask is None or word is None:
            self.unresolved(f"{op.mnemonic} config word: {_names(value)}")
        else:
            masks[word] = masks.get(word, 0) | mask << 8 * int(op.mnemonic[-1])
        return True

    def slots(self, mop: dict):
        if mop and 3 not in mop:
            # Not a whole program: words of the live one are replaced.
            for word in mop:
                self.store("mop_cfg", str(word), "var")
        # Only a template 0 program writes InsnA0 without OuterCount.
        table = _SLOTS0 if 3 in mop and 0 not in mop else _SLOTS1
        # The last op of the loop body, which the LAST words repeat unless replaced.
        second = {v for v in mop.get(6, ()) if not self.is_nop(v)}
        last = second | (
            set(mop.get(5, ())) if second != set(mop.get(6, ())) else set()
        )
        for word, values in sorted(mop.items()):
            slot = table.get(word)
            values = [v for v in values if not self.is_nop(v)]
            if slot == "END_OP0" and not all(map(self.is_nop, mop.get(4, ()))):
                slot = "END_OP0 then END_OP1"
            if word > 8:
                self.unresolved(f"MopCfg word {word}")
            if not slot or (table is _SLOTS1 and word >= 7 and set(values) <= last):
                continue
            for v in values:
                self.word(v, slot, defaultdict(int))

    def is_nop(self, value) -> bool:
        op = decode(value, self.hw)
        return op is not None and op.mnemonic == "NOP"

    # -- RISC accesses ---------------------------------------------------------------------------
    def access(self, addr, values, mop):
        known, terms = addr
        base = _names(addr).removeprefix("ckernel::")
        word = known >> 2
        if not terms and 0 <= known - self.hw.mop_base < 0x100:
            mop.setdefault((known - self.hw.mop_base) >> 2, []).extend(values)
        elif known >= self.hw.cfg_base:
            word = ((known - self.hw.cfg_base) >> 2) % self.hw.cfg_words
            self.tried["config store word", ""][self.open].add(word)
            if terms:
                self.unresolved(f"config store: word {_show((word, terms))}")
                self.store(
                    "get_cfg_pointer", f"{self.names.field('STATE', word)}_ADDR32 + i"
                )
                return
            # A store of what this word held, with some bits replaced, writes those bits.
            kept = 0xFFFFFFFF if addr in self.loaded else 0
            for _, t in values:
                kept &= sum(b for n, b in t if n == "read back")
            mask = ~kept & 0xFFFFFFFF
            producer = registry.CFG_RMW_STORE_PRODUCER if kept else "get_cfg_pointer"
            index = self.names.field("STATE", word, mask) + "_ADDR32"
            first, name = self.run
            if not kept and first < word < first + 64 and word - 1 in self.whole:
                index = f"{name} + {word - first}"  # an array of words
            elif not kept:
                self.run, self.whole = (word, index), set()
            self.whole.add(word)
            self.store(producer, index)
        elif base == "regfile":
            self.store("get_regfile_pointer", self.hw.gpr(word, self.thread))
        elif base == "pc_buf_base" and word in (1, 2):
            # The store_blocking of tensix_sync() and mop_sync() in ckernel.h.
            self.call("tensix_sync" if word == 1 else "mop_sync")
        elif base == "pc_buf_base" and word - 8 in self.hw.semaphores:
            for v in values:
                name = "semaphore_get" if v[0] & 1 else "semaphore_post"
                self.call(name, f"semaphore::{self.hw.semaphores[word - 8]}")
        elif base.startswith("mailbox_base["):
            self.call("mailbox_write", self.mailbox(base))
        elif not terms:
            self.call("reg_write", f"{known:#x}")
        else:
            self.unresolved(f"store to an unknown address: {_show(addr)}")

    def read(self, addr, stored: bool):
        known, terms = addr
        base = _names(addr).removeprefix("ckernel::")
        word = known >> 2
        if base == "regfile" and stored:
            # Reading a GPR back after storing it, as sync_regfile_write() does.
            end = self.site.get("end_off", self.site["off"])
            self.call("sync_regfile_write", self.hw.gpr(word, self.thread), off=end)
        elif "pc_buf_base" in base and word >= 8:
            name = self.hw.semaphores.get(word - 8) if base == "pc_buf_base" else None
            if name is None:
                self.unresolved(f"semaphore: {_show(addr)}")
            self.call("semaphore_read", f"semaphore::{name}" if name else _show(addr))
        elif base.startswith("mailbox_base["):
            self.call(
                "mailbox_not_empty" if word else "mailbox_read", self.mailbox(base)
            )
        elif base != "regfile" and terms and known < self.hw.cfg_base and not stored:
            # A load can do something (wait, take from a FIFO). One of a config word or of
            # a fixed address that no check knows (a debug register) is dropped.
            self.unresolved(f"load from an unknown address: {_show(addr)}")

    @staticmethod
    def mailbox(base: str) -> str:
        at = base[len("mailbox_base[") :].split("]")[0]
        return f"ThreadId::{_RISCV_THREADS[int(at) // 4]}" if at.isdigit() else base

    def kinds(self) -> set:
        """What the traces do, apart from operands."""
        facts = (f for f in self.facts.values() if f["family"] != UNRESOLVED_FAMILY)
        return {(m, s.split(" then")[0], w) for m, s, w, _ in self.ops} | {
            (f["name"] if "name" in f else f["producer"], f.get("index_text"))
            for f in facts
        }

    def finish(self) -> list:
        for (what, _), by_value in self.tried.items():
            first, *others = by_value.values()
            if any(o != first for o in others):
                self.unresolved(f"{what}: {_parameters(by_value)}")
        for (_, slot, _, _), op in self.ops.items():
            self.issue(op, slot)
        return list(self.facts.values())


# --- All calls ------------------------------------------------------------------------------
class Sites:
    """Finds the call a source position belongs to."""

    def __init__(self, facts):
        self.by_file = defaultdict(list)
        for f in facts:
            self.by_file[f["file"]].append(f)

    def at(self, file: str, off: int):
        """The innermost fact whose extent holds the position."""
        inside = [
            f
            for f in self.by_file.get(file, ())
            if f["off"] <= off <= f.get("end_off", f["off"])
        ]
        size = lambda f: f.get("end_off", f["off"]) - f["off"]
        return min(inside, key=size, default=None)

    def within(self, file: str, begin: int, end: int) -> bool:
        return any(begin < f["off"] < end for f in self.by_file.get(file, ()))


def lower(fb, metal_root=None) -> str:
    """Add the raw facts the HAL calls in `fb` stand for (none without HAL calls). Call
    after fb.addr32 is set. Returns why that was not possible, or ""."""
    if not fb.family("hal_call") and not fb.family("hal_effects"):
        return ""
    try:
        hw = Hardware.load(fb.arch, metal_root or "")
    except (OSError, KeyError, AttributeError) as e:
        return f"HAL calls not decoded, so no check saw them: {type(e).__name__}: {e}"
    defines = os.path.join(metal_root, registry.CFG_DEFINES_REL[fb.arch])
    lower_with(fb, hw, registry.load_thread_fields(defines))
    return ""


def lower_with(fb, hw: Hardware, thread_names=()) -> None:
    names = CfgNames(fb.addr32, thread_names)
    functions = fb.family("hal_effects")
    # Seen only inside its callers: what it does belongs to the call that names it.
    through = Sites(f for f in functions if f.get("generic") or not f["instances"])
    hal_calls = Sites(fb.family("hal_call"))
    raw = RawFacts(fb, hal_calls)
    known = Sites(functions)
    sites: dict = {}

    def site_of(frame) -> tuple:
        """The key in `sites` of the call at a frame."""
        file, line, off, name = frame[:4]
        site = hal_calls.at(file, off) or raw.calls.get((file, off))
        if site is None:
            owner = fb.enclosing(file, off)
            name = owner.name if owner else name
            site = {"file": file, "line": line, "off": off, "function": name}
        key = site["file"], site["off"], site.get("end_off")
        sites[key] = site
        return key

    own = defaultdict(list)  # site -> [(instance, its effects there)]
    called = defaultdict(list)  # the same, as seen from the callers of its function
    helpers = []  # (call, position, instructions) of an LLK function that is one call
    out, run = [], set()  # facts, HAL calls that an instance makes
    for f in functions:
        present = defaultdict(set)  # open parameters -> sites with an effect
        made = defaultdict(set)  # and sites whose call is made
        for instance in f["instances"]:
            here, inner, calls = defaultdict(list), defaultdict(list), defaultdict(list)
            for e in instance["effects"]:
                e = dict(e, at=[[a[0] or f["file"], *a[1:]] for a in e["at"]])
                if e["k"] == "call":
                    site = hal_calls.at(e["at"][0][0], e["at"][0][2])
                    if site:
                        made[instance.get("open", "")].add(site_of(e["at"][0]))
                        if not instance.get("probe"):
                            run.add(id(site))
                    continue
                at, by_hal = list(e["at"]), bool(e["at"]) and e["at"][0][4]
                while len(at) > 1 and through.at(at[0][0], at[0][2]):
                    at.pop(0)
                    by_hal = by_hal or at[0][4]
                # The first place in this function (or a lambda in it) is its own.
                n = next((i for i, a in enumerate(at) if _holds(f, a)), None)
                if n is None:
                    what = f"{e['k']} at an unknown call"
                    out.append(dict(f, family=UNRESOLVED_FAMILY, reason=what))
                elif n and not at[n][4]:
                    # In an LLK function that this one calls: a fact of that function.
                    calls[at[n][0], at[n][2]].append((at[0], e))
                    if by_hal and known.at(at[0][0], at[0][2]):
                        inner[site_of(at[0]), at[n][2]].append(e)
                    elif by_hal:  # which is in a file that is not parsed by itself
                        here[site_of(at[n])].append(e)
                # Else a HAL call here leads to it, or it is the LLK source's own.
                elif n or by_hal or not raw.has(e, e["at"][0]):
                    here[site_of(at[n])].append(e)
            present[instance.get("open", "")] |= here.keys()
            for key, effects in here.items():
                own[key].append((instance, effects))
            if instance.get("probe"):
                continue
            for (key, _), effects in inner.items():
                called[key].append(effects)
            for key, found in calls.items():
                inside, effects = found[0][0], [e for _, e in found]
                if key in raw.calls and all(
                    a == inside and e["k"] == "issue" for a, e in found
                ):
                    helpers.append((raw.calls[key], inside, effects))
        for key in set().union(*present.values()):
            if any(key in made[k] and key not in present[k] for k in made):
                site = sites[key]
                reason = f"happens or not: {_parameters(present)}"
                what = {"family": UNRESOLVED_FAMILY, "reason": reason}
                out.append({"name": site["function"], **site, **what})
    unknown = set()
    for key, found in own.items():
        call = Call(hw, names, sites[key])
        probe = Call(hw, names, sites[key])  # what it sees is compared, not reported
        probe.tried = call.tried
        for instance, effects in found:
            seen = probe if instance.get("probe") else call
            seen.open = instance.get("open", "")
            seen.trace(effects)
        for effects in called[key]:
            # The function's own file need not know every use of a template.
            seen = Call(hw, names, sites[key])
            seen.trace(effects)
            if not seen.kinds() <= call.kinds():
                call.trace(effects)
        facts = call.finish()
        if any(f["family"] == UNRESOLVED_FAMILY for f in facts):
            # An argument of its function decides; use what its callers pass. The finding
            # stays: a caller outside the parsed code may pass something else.
            unknown.add(key)
            call.tried.clear()
            call.callers = True
            for effects in called[key]:
                call.trace(effects)
            facts = call.finish()
        out += facts
    # An LLK function that only makes one call which issues instructions counts as it where
    # it is called too, except for _SHARED ones, unless only the caller says what they are
    # about.
    by_call = {}
    for site, inside, effects in helpers:
        call = by_call.setdefault((site["file"], site["off"]), Call(hw, names, site))
        call.shared = site_of(inside) in unknown
        call.trace(effects)
    for call in by_call.values():
        out += call.finish()
    reached = {(f["file"], f["off"]) for f in fb.family("hal_reached")}
    for f in fb.family("hal_call"):
        if id(f) not in run if f.get("acts") else (f["file"], f["off"]) not in reached:
            out.append(dict(f, family=UNRESOLVED_FAMILY, reason=""))
    fb.add_facts(out)


class RawFacts:
    """The facts the extractor has of the LLK source itself."""

    def __init__(self, fb, hal_calls: Sites):
        #: position -> an LLK call there that is not one of the HAL
        self.calls = {}
        self.macros, self.writes = {}, set()
        hal = {(c["file"], c["off"]) for c in fb.family("hal_call")}
        self.hal = hal_calls
        for f in fb.facts:
            at = f["file"], f["off"]
            if f["family"] == "call":
                self.calls[at] = f
            elif f["family"] == "macro":
                self.macros[at] = f
            elif f["family"] == "pointer_write":
                if registry.classify_write(f)[0] or not f.get("from_hal"):
                    self.writes.add((f["file"], f.get("line")))
        self.others = self.calls.keys() - hal

    def has(self, effect: dict, frame) -> bool:
        """Do the checks see this effect of the LLK source through a fact of its own? Not
        when it is made with what a HAL call returns, whose meaning the source hides."""
        file, line, off = frame[:3]
        kind, macro = effect["k"], self.macros.get((file, off))
        if kind in ("load", "opaque"):
            return True
        if macro:
            inside = self.hal.within(file, off, off + len(macro["text"]))
            return macro["name"].startswith(("TTI_", "TT_")) and not inside
        return (file, off) in self.others or (
            kind == "store" and (file, line) in self.writes
        )


def _parameters(by_value) -> str:
    """The open template parameters named in the keys of `by_value`."""
    names = [p.split(" = ")[0] for p in next(filter(None, by_value), "").split(", ")]
    return f"template parameter {' or '.join(names)}"


def _holds(function: dict, frame) -> bool:
    return (
        function["file"] == frame[0]
        and function["off"] <= frame[2] <= function["end_off"]
    )
