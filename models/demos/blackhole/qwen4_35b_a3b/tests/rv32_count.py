# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tiny RV32 interpreter for the assembly the sfpi toolchain (``riscv-tt-elf-g++ -mcpu=tt-bh``) emits for ``kv_quant.h``: runs a compiled function on
concrete memory and counts the instructions it EXECUTES.  The instruction-budget gate of the F1 quantizer (b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s7 (a),
<= 16 instructions per element) is a DYNAMIC count of the real compiler output on real data, and the same run is a functional check of the compiled code
(the byte-exact oracle is ``kv_quant_ref``).  CPU only; nothing here touches a device or the simulator.

Supported: the integer subset the quantizer compiles to (RV32I + M + Zba sh1/2/3add + Zbb minu / maxu / zext.h / andn / orn / xnor / clz-free, pack as zext.h).  Any other mnemonic
raises ``Unsupported`` (a new opcode in the output must be looked at, not skipped).  Memory is a dict of byte addresses; unwritten bytes read 0.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path


def _sfpi() -> Path:
    """The sfpi toolchain (``runtime/sfpi`` is a download, absent from a git worktree): TT_METAL_HOME, this tree, then the main checkout."""
    rel = Path("runtime/sfpi/compiler/bin/riscv-tt-elf-g++")
    homes = [
        os.environ.get("TT_METAL_HOME", ""),
        str(Path(__file__).resolve().parents[5]),
        "/home/ttuser/ssinghal/main/tt-metal",
    ]
    for h in homes:
        if h and (Path(h) / rel).exists():
            return Path(h) / rel
    raise FileNotFoundError(f"riscv-tt-elf-g++ not found under {homes}")


SFPI = _sfpi()
M32 = 0xFFFFFFFF
ABI = "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6".split()
REG = {n: i for i, n in enumerate(ABI)} | {"fp": 8} | {f"x{i}": i for i in range(32)}


class Unsupported(Exception):
    pass


def sext(x, bits=32):
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) else x


def compile_asm(source: Path, includes=(), opt="O2", extra=()) -> str:
    """The assembly of ``source`` as the kernel build would produce it (flags: build.cpp common_flags + -mcpu=tt-bh; ``opt`` = the kernel's opt level)."""
    cmd = [
        str(SFPI),
        "-mcpu=tt-bh",
        f"-{opt}",
        "-std=c++17",
        "-ffast-math",
        "-fno-finite-math-only",
        "-fsigned-zeros",
        "-fno-associative-math",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-use-cxa-atexit",
        "-Wall",
        "-Werror",
        *[f"-I{i}" for i in includes],
        *extra,
        "-S",
        "-o",
        "-",
        str(source),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"compile failed ({source.name}, -{opt}):\n{r.stderr[:2000]}")
    return r.stdout


class Program:
    """All functions of the assembly in one code list (``call`` works across them); ``func`` is the entry label."""

    def __init__(self, asm: str, func: str):
        lines, self.labels = [], {}
        for raw in asm.splitlines():
            line = raw.split("#")[0].strip()
            if not line:
                continue
            if re.match(r"^\.?[A-Za-z_][\w.$]*:$", line):
                self.labels[line[:-1]] = len(lines)
                continue
            if line.startswith("."):  # directive (.cfi_*, .align, .size, .option ...)
                continue
            m = re.match(r"(\S+)\s*(.*)", line)
            ops = [o.strip() for o in m.group(2).split(",")] if m.group(2) else []
            lines.append((m.group(1), ops))
        if func not in self.labels:
            raise ValueError(f"function {func} not found in the assembly")
        self.code, self.entry = lines, self.labels[func]

    def run(self, args, mem, max_steps=2_000_000):
        """Execute with a0.. = ``args``; returns (a0, executed instruction count).  ``mem``: dict byte address -> byte, modified in place."""
        x = [0] * 32
        for i, a in enumerate(args):
            x[10 + i] = a & M32
        RA = 0xFFFF0000
        x[1] = RA
        x[2] = 0x7F000000
        pc, n = self.entry, 0
        CALL = 0x100000  # return addresses of ``call`` are CALL + the index of the next instruction

        def rd(a, size, signed=False):
            v = sum(mem.get(a + i, 0) << (8 * i) for i in range(size))
            return sext(v, 8 * size) & M32 if signed else v

        def wr(a, v, size):
            for i in range(size):
                mem[a + i] = (v >> (8 * i)) & 0xFF

        def R(o):
            return x[REG[o]]

        def W(o, v):
            if REG[o]:
                x[REG[o]] = v & M32

        def imm(o):
            return int(o, 0)

        def mo(o):  # "off(reg)"
            m = re.match(r"(-?\w*)\((\w+)\)", o)
            return (imm(m.group(1) or "0") + R(m.group(2))) & M32

        while True:
            if pc >= len(self.code):
                raise RuntimeError("fell off the function")
            op, o = self.code[pc]
            n += 1
            if n > max_steps:
                raise RuntimeError("step limit")
            nxt = pc + 1
            lt = lambda a, b: sext(a) < sext(b)  # noqa: E731
            if op == "nop":
                pass
            elif op == "li":
                W(o[0], imm(o[1]))
            elif op == "mv":
                W(o[0], R(o[1]))
            elif op == "addi":
                W(o[0], R(o[1]) + imm(o[2]))
            elif op == "add":
                W(o[0], R(o[1]) + R(o[2]))
            elif op == "sub":
                W(o[0], R(o[1]) - R(o[2]))
            elif op == "neg":
                W(o[0], -R(o[1]))
            elif op == "mul":  # M extension (D-749 R1: the merge kernel's array indexing)
                W(o[0], R(o[1]) * R(o[2]))
            elif op == "mulhu":
                W(o[0], (R(o[1]) * R(o[2])) >> 32)
            elif op == "and":
                W(o[0], R(o[1]) & R(o[2]))
            elif op == "or":
                W(o[0], R(o[1]) | R(o[2]))
            elif op == "xor":
                W(o[0], R(o[1]) ^ R(o[2]))
            elif op == "andn":
                W(o[0], R(o[1]) & ~R(o[2]))
            elif op == "andi":
                W(o[0], R(o[1]) & (imm(o[2]) & M32))
            elif op == "ori":
                W(o[0], R(o[1]) | (imm(o[2]) & M32))
            elif op == "xori":
                W(o[0], R(o[1]) ^ (imm(o[2]) & M32))
            elif op == "not":
                W(o[0], ~R(o[1]))
            elif op == "slli":
                W(o[0], R(o[1]) << imm(o[2]))
            elif op == "srli":
                W(o[0], R(o[1]) >> imm(o[2]))
            elif op == "srai":
                W(o[0], sext(R(o[1])) >> imm(o[2]))
            elif op == "sll":
                W(o[0], R(o[1]) << (R(o[2]) & 31))
            elif op == "srl":
                W(o[0], R(o[1]) >> (R(o[2]) & 31))
            elif op == "sh1add":
                W(o[0], (R(o[1]) << 1) + R(o[2]))
            elif op == "sh2add":
                W(o[0], (R(o[1]) << 2) + R(o[2]))
            elif op == "sh3add":
                W(o[0], (R(o[1]) << 3) + R(o[2]))
            elif op == "minu":
                W(o[0], min(R(o[1]), R(o[2])))
            elif op == "maxu":
                W(o[0], max(R(o[1]), R(o[2])))
            elif op == "min":
                W(o[0], min(sext(R(o[1])), sext(R(o[2]))))
            elif op == "max":
                W(o[0], max(sext(R(o[1])), sext(R(o[2]))))
            elif op == "zext.h":
                W(o[0], R(o[1]) & 0xFFFF)
            elif op == "zext.b":
                W(o[0], R(o[1]) & 0xFF)
            elif op == "slt":
                W(o[0], int(lt(R(o[1]), R(o[2]))))
            elif op == "sltu":
                W(o[0], int(R(o[1]) < R(o[2])))
            elif op == "sgtu":  # pseudo: sltu with swapped operands
                W(o[0], int(R(o[1]) > R(o[2])))
            elif op == "sgt":
                W(o[0], int(lt(R(o[2]), R(o[1]))))
            elif op == "slti":
                W(o[0], int(lt(R(o[1]), imm(o[2]) & M32)))
            elif op == "sltiu":
                W(o[0], int(R(o[1]) < (imm(o[2]) & M32)))
            elif op == "seqz":
                W(o[0], int(R(o[1]) == 0))
            elif op == "snez":
                W(o[0], int(R(o[1]) != 0))
            elif op == "lui":
                W(o[0], imm(o[1]) << 12)
            elif op == "lw":
                W(o[0], rd(mo(o[1]), 4))
            elif op == "lhu":
                W(o[0], rd(mo(o[1]), 2))
            elif op == "lh":
                W(o[0], rd(mo(o[1]), 2, True))
            elif op == "lbu":
                W(o[0], rd(mo(o[1]), 1))
            elif op == "sw":
                wr(mo(o[1]), R(o[0]), 4)
            elif op == "sh":
                wr(mo(o[1]), R(o[0]), 2)
            elif op == "sb":
                wr(mo(o[1]), R(o[0]), 1)
            elif op in ("beq", "bne", "blt", "bge", "bltu", "bgeu", "bgt", "ble", "bgtu", "bleu"):
                a, b = R(o[0]), R(o[1])
                t = {
                    "beq": a == b,
                    "bne": a != b,
                    "blt": lt(a, b),
                    "bge": not lt(a, b),
                    "bltu": a < b,
                    "bgeu": a >= b,
                    "bgt": lt(b, a),
                    "ble": not lt(b, a),
                    "bgtu": b < a,
                    "bleu": a <= b,
                }[op]
                if t:
                    nxt = self.labels[o[2]]
            elif op in ("beqz", "bnez", "bltz", "bgez", "bgtz", "blez"):
                a = R(o[0])
                t = {
                    "beqz": a == 0,
                    "bnez": a != 0,
                    "bltz": sext(a) < 0,
                    "bgez": sext(a) >= 0,
                    "bgtz": sext(a) > 0,
                    "blez": sext(a) <= 0,
                }[op]
                if t:
                    nxt = self.labels[o[1]]
            elif op == "j":
                nxt = self.labels[o[0]]
            elif op == "call":
                x[1] = CALL + nxt
                nxt = self.labels[o[0]]
            elif op in ("ret", "jr"):
                target = x[1] if op == "ret" else R(o[0])
                if target == RA:
                    return x[10], n
                if target < CALL:
                    raise Unsupported("indirect jump")
                nxt = target - CALL
            else:
                raise Unsupported(f"{op} {', '.join(o)}")
            pc = nxt
