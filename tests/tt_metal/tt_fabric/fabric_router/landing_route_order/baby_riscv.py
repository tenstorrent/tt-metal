# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Runs a baby RISCV program under the weakest memory ordering its documentation allows.

The authority is tt-isa-documentation, TensixTile/BabyRISCV/MemoryOrdering.md (commit 95c29cffdbd). Section names below
are that page's. The Ethernet tiles' BabyRISCV/README.md pages apply it to ERISCs.

Stores get consecutive indices. Requests to L1 are processed in the order they are emitted, so what is known about the
stores is always a prefix of them:
  - `emitted`: stores [0, emitted) are guaranteed emitted before the next load's request;
  - `processed`: L1 stores in [0, processed) are guaranteed processed before the next store to another memory region.
Any L1 store past `processed` may or may not have reached L1 when a NoC command issued at that point reads its source.
"""

import struct
from collections import defaultdict

MASK = 0xFFFFFFFF
LOCAL_MEMORY = 0xFFB00000
L1_BYTES = {"wormhole": 256 * 1024, "blackhole": 512 * 1024}  # Ethernet tiles
STORE_QUEUE_ENTRIES = 4
RETIRE_ORDER_ENTRIES = 8
CACHE_LINE = 16
MAX_INSTRUCTIONS = 100_000
EBREAK = 0x00100073


class ModelError(Exception):
    """The program did something this model does not cover. Never evidence about ordering."""


def signed(value, bits=32):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _div(a, b):
    return -1 if b == 0 else int(abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)


def _rem(a, b):
    return a if b == 0 else a - _div(a, b) * b


def _rol(a, n):
    n &= 31
    return (a << n | a >> (32 - n)) & MASK if n else a


def _per_byte(a, f):
    return sum(f((a >> s) & 0xFF) << s for s in (0, 8, 16, 24))


# (funct7, funct3) -> f(rs1, rs2), both unsigned: RV32IM, Zba, Zbb and the Zbkb packs.
REG_OPS = {
    (0x00, 0): lambda a, b: a + b,
    (0x20, 0): lambda a, b: a - b,
    (0x00, 1): lambda a, b: a << (b & 31),
    (0x00, 2): lambda a, b: signed(a) < signed(b),
    (0x00, 3): lambda a, b: a < b,
    (0x00, 4): lambda a, b: a ^ b,
    (0x00, 5): lambda a, b: a >> (b & 31),
    (0x20, 5): lambda a, b: signed(a) >> (b & 31),
    (0x00, 6): lambda a, b: a | b,
    (0x00, 7): lambda a, b: a & b,
    (0x01, 0): lambda a, b: a * b,
    (0x01, 1): lambda a, b: signed(a) * signed(b) >> 32,
    (0x01, 2): lambda a, b: signed(a) * b >> 32,
    (0x01, 3): lambda a, b: a * b >> 32,
    (0x01, 4): lambda a, b: _div(signed(a), signed(b)),
    (0x01, 5): lambda a, b: MASK if b == 0 else a // b,
    (0x01, 6): lambda a, b: _rem(signed(a), signed(b)),
    (0x01, 7): lambda a, b: a if b == 0 else a % b,
    (0x10, 2): lambda a, b: (a << 1) + b,
    (0x10, 4): lambda a, b: (a << 2) + b,
    (0x10, 6): lambda a, b: (a << 3) + b,
    (0x20, 7): lambda a, b: a & ~b,
    (0x20, 6): lambda a, b: a | ~b,
    (0x20, 4): lambda a, b: a ^ ~b,
    (0x05, 4): lambda a, b: min(signed(a), signed(b)),
    (0x05, 5): lambda a, b: min(a, b),
    (0x05, 6): lambda a, b: max(signed(a), signed(b)),
    (0x05, 7): lambda a, b: max(a, b),
    (0x30, 1): _rol,
    (0x30, 5): lambda a, b: _rol(a, -b),
    (0x04, 4): lambda a, b: (a & 0xFFFF) | (b & 0xFFFF) << 16,
    (0x04, 7): lambda a, b: (a & 0xFF) | (b & 0xFF) << 8,
}
# 12-bit immediate -> f(rs1), for the unary forms of OP-IMM funct3 1 and 5.
UNARY_OPS = {
    (1, 0x600): lambda a: 32 - a.bit_length(),
    (1, 0x601): lambda a: 32 if a == 0 else (a & -a).bit_length() - 1,
    (1, 0x602): lambda a: bin(a).count("1"),
    (1, 0x604): lambda a: signed(a, 8),
    (1, 0x605): lambda a: signed(a, 16),
    (5, 0x698): lambda a: int.from_bytes(a.to_bytes(4, "little"), "big"),
    (5, 0x287): lambda a: _per_byte(a, lambda b: 0xFF if b else 0),
    (5, 0x687): lambda a: _per_byte(a, lambda b: int(f"{b:08b}"[::-1], 2)),
}
BRANCHES = {
    0: lambda a, b: a == b,
    1: lambda a, b: a != b,
    4: lambda a, b: signed(a) < signed(b),
    5: lambda a, b: signed(a) >= signed(b),
    6: lambda a, b: a < b,
    7: lambda a, b: a >= b,
}
AMOOR = 0x08  # funct5


class Elf:
    """A linked ELF32 image: `segments` [(address, bytes)] and `symbols` {name: address}."""

    def __init__(self, path):
        data = path.read_bytes()
        if data[:5] != b"\x7fELF\x01":
            raise ModelError(f"{path} is not an ELF32 file")
        phoff, shoff = struct.unpack_from("<II", data, 28)
        phnum, _, shnum = struct.unpack_from("<HHH", data, 44)
        self.segments, self.symbols = [], {}
        for i in range(phnum):
            kind, offset, vaddr, _, filesz, memsz = struct.unpack_from("<6I", data, phoff + 32 * i)
            if kind == 1:
                self.segments.append((vaddr, data[offset : offset + filesz].ljust(memsz, b"\0")))
        sections = [struct.unpack_from("<10I", data, shoff + 40 * i) for i in range(shnum)]
        for _, kind, _, _, offset, size, link, *_ in sections:
            if kind != 2:
                continue
            strings = sections[link][4]
            for at in range(offset, offset + size, 16):
                name, value, _, _, _, section = struct.unpack_from("<IIIBBH", data, at)
                if section == 0:  # undefined here
                    continue
                self.symbols[data[strings + name : data.index(b"\0", strings + name)].decode()] = value


class BabyRiscv:
    """One run, up to an `ebreak`, which stands for the caller's next store to another memory region.

    `lag` picks the run among those the documentation allows: a load sees the newest `lag` stores as not processed yet,
    except those guaranteed emitted before it. 0 is program order. The store queue has four entries, so a load can be
    behind four stores at most, and lags 0 to 4 are all there are.
    """

    def __init__(self, arch, segments, lag=0):
        self.arch, self.lag = arch, lag
        self.wormhole = arch == "wormhole"
        self.registers = [0] * 32
        self.stores = []  # (address, size)
        self.history = defaultdict(lambda: [(-1, 0)])  # byte address -> [(store index, value)], oldest first
        for address, data in segments:
            self.poke(address, data)
        self.emitted = self.processed = 0
        self.loads = []  # loads whose response may be outstanding: [destination or None, stores it proves, position]
        self.position = 0
        # Blackhole's L0 data cache: line -> (stores its fill proves, stores its fill saw). A line not listed may be
        # cached from before the program (`cached_before`) until something flushes the whole cache.
        self.lines, self.cached_before = {}, True

    def poke(self, address, data):
        """Sets memory as it is before the program runs."""
        for i, byte in enumerate(data):
            self.history[address + i] = [(-1, byte)]

    def peek(self, address, size, stores=None):
        """The bytes once the first `stores` stores (all by default) are processed."""
        stores = len(self.stores) if stores is None else stores
        return bytes(
            next(value for index, value in reversed(self.history[a]) if index < stores)
            for a in range(address, address + size)
        )

    def possibly_stale(self, address, size):
        """The offsets of the bytes a NoC read issued now can return with a value other than the last one stored."""
        return [
            i
            for i in range(size)
            if any(
                self.peek(address + i, 1, seen) != self.peek(address + i, 1)
                for seen in range(self.processed, len(self.stores))
            )
        ]

    def is_l1(self, address):
        return address < L1_BYTES[self.arch]

    def _load(self, address, size, rd):
        if address % size:
            raise ModelError(f"misaligned {size}-byte load at {address:#x}")
        # § Enforcing stronger ordering: three later stores (four on Blackhole) push a store out of the queue.
        others = STORE_QUEUE_ENTRIES - 1 if self.wormhole else STORE_QUEUE_ENTRIES
        self.emitted = max(self.emitted, len(self.stores) - others)
        # § Instruction pairings, store then load: a load waits for a store that starts at the same address, and on
        # Blackhole for one that overlaps it (§ Sub-word load not observing previous store).
        for index in range(len(self.stores) - 1, self.emitted - 1, -1):
            at, width = self.stores[index]
            if at == address if self.wormhole else at < address + size and address < at + width:
                self.emitted = index + 1
                break
        proves, sees = self.emitted, max(self.emitted, len(self.stores) - self.lag)
        if not self.wormhole and self.is_l1(address):
            # § L0 data cache: a hit does not reach L1, so it proves and returns only what the line's fill did. A store
            # to a line flushes it.
            line = address // CACHE_LINE
            cached = self.lines.get(line, (0, 0) if self.cached_before else None)
            since_fill = self.stores[cached[0] : self.emitted] if cached else []
            if cached and not any(at // CACHE_LINE == line for at, _ in since_fill):
                proves, sees = cached
            else:
                self.lines[line] = (proves, sees)
        self.loads.append([rd or None, proves if self.is_l1(address) else 0, self.position])
        return int.from_bytes(self.peek(address, size, sees), "little")

    def _store(self, address, size, value):
        if address % size:
            raise ModelError(f"misaligned {size}-byte store at {address:#x}")
        for i in range(size):
            self.history[address + i].append((len(self.stores), (value >> 8 * i) & 0xFF))
        self.stores.append((address, size))

    def _obtain(self, done):
        """Marks as obtained the responses of the outstanding loads for which done(load)."""
        self.processed = max([self.processed] + [load[1] for load in self.loads if done(load)])
        self.loads = [load for load in self.loads if not done(load)]

    def _barrier(self):
        """§ Fences and § Atomics (Blackhole): the store queue drains, loads complete and the L0 cache is flushed.
        Draining only emits the stores: it does not make them processed."""
        self.emitted = len(self.stores)
        self._obtain(lambda load: True)
        self.lines, self.cached_before = {}, False

    def _read(self, register):
        # § Enforcing stronger ordering: an instruction that consumes a load's result waits for its response.
        self._obtain(lambda load: load[0] == register)
        return self.registers[register]

    def _write(self, register, value):
        for load in self.loads[:]:
            if register and load[0] == register:
                load[0] = None
        if register:
            self.registers[register] = int(value) & MASK

    def run(self, pc):
        for _ in range(MAX_INSTRUCTIONS):
            word = int.from_bytes(self.peek(pc, 4), "little")
            if word == EBREAK:
                # § Enforcing stronger ordering: seven other instructions after a load wait for its response, since the
                # retire-order queue holds eight.
                self._obtain(lambda load: self.position - load[2] - 1 >= RETIRE_ORDER_ENTRIES - 1)
                return self
            pc = self._step(pc, word)
            self.position += 1
        raise ModelError(f"no ebreak after {MAX_INSTRUCTIONS} instructions")

    def _step(self, pc, word):
        opcode, rd, f3 = word & 0x7F, word >> 7 & 31, word >> 12 & 7
        rs1, rs2, f7 = word >> 15 & 31, word >> 20 & 31, word >> 25
        immediate = signed(word >> 20, 12)
        following = pc + 4
        unknown = ModelError(f"instruction {word:#010x} at {pc:#x} is not modelled on {self.arch}")
        if opcode in (0x37, 0x17):  # lui, auipc
            self._write(rd, (word & 0xFFFFF000) + (pc if opcode == 0x17 else 0))
        elif opcode == 0x6F:  # jal
            offset = word >> 31 << 20 | (word >> 12 & 0xFF) << 12 | (word >> 20 & 1) << 11 | (word >> 21 & 0x3FF) << 1
            self._write(rd, following)
            return pc + signed(offset, 21) & MASK
        elif opcode == 0x67:  # jalr
            target = self._read(rs1) + immediate & MASK & ~1
            self._write(rd, following)
            return target
        elif opcode == 0x63 and f3 in BRANCHES:
            offset = word >> 31 << 12 | (word >> 7 & 1) << 11 | (word >> 25 & 0x3F) << 5 | (word >> 8 & 0xF) << 1
            a, b = self._read(rs1), self._read(rs2)
            return pc + signed(offset, 13) & MASK if BRANCHES[f3](a, b) else following
        elif opcode == 0x03 and f3 in (0, 1, 2, 4, 5):
            size = 1 << (f3 & 3)
            address = self._read(rs1) + immediate & MASK
            self._write(rd, 0)  # an earlier load into rd can no longer be consumed through it
            value = self._load(address, size, rd)
            self.registers[rd] = (value if f3 & 4 else signed(value, 8 * size)) & MASK if rd else 0
        elif opcode == 0x23 and f3 in (0, 1, 2):
            address = self._read(rs1) + signed(f7 << 5 | rd, 12) & MASK
            self._store(address, 1 << f3, self._read(rs2))
        elif opcode == 0x13:
            a = self._read(rs1)
            if f3 in (1, 5):
                if (f3, word >> 20) in UNARY_OPS:
                    value = UNARY_OPS[f3, word >> 20](a)
                elif (f7, f3) in ((0, 1), (0, 5), (0x20, 5), (0x30, 5)):
                    value = REG_OPS[f7, f3](a, rs2)
                else:
                    raise unknown
            else:
                value = REG_OPS[0, f3](a, immediate & MASK)
            self._write(rd, value)
        elif opcode == 0x33 and (f7, f3) in REG_OPS:
            a, b = self._read(rs1), self._read(rs2)
            self._write(rd, REG_OPS[f7, f3](a, b))
        elif opcode == 0x0F:  # fence: a nop on Wormhole (§ Enforcing stronger ordering)
            if not self.wormhole:
                self._barrier()
        elif opcode == 0x2F and f3 == 2 and f7 >> 2 == AMOOR and not self.wormhole:
            address, operand = self._read(rs1), self._read(rs2)
            if not self.is_l1(address):
                raise ModelError(f"atomic outside L1 at {address:#x}")
            self._barrier()
            old = int.from_bytes(self.peek(address, 4), "little")
            self._store(address, 4, old | operand)
            self.emitted = len(self.stores)
            self._write(rd, old)
            self.loads.append([rd or None, self.emitted, self.position])
        else:
            raise unknown
        return following
