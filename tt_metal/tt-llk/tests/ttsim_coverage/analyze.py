#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# EXPERIMENT: turn per-launch ttsim coverage dumps (helpers/ttsim_coverage.py) into per-test coverage items.
#
#   analyze.py --cov <dir> --isa <ttsim>/data/bh --addr2line <sfpi>/bin/riscv-tt-elf-addr2line --out items.jsonl.gz
#
# Items (strings), per test node id:
#   E|<core>|<from>|<to>     RISC-V control-flow edge, source-mapped (function@file:line, innermost inline frame)
#   I|<thread>|<OP> k=v ...  Tensix instruction, decoded with the ISA table; value-like fields masked
#   O|<thread>|<OP>          Tensix opcode only
#   C|<field>=<value>        config register field written; address-like fields dropped
#   S|<thread>|<field>=<v>   SETC16 thread config field; address-like fields dropped

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CORES = {0: "brisc", 1: "unpack", 2: "math", 3: "pack"}
ELF = {1: "unpack.elf", 2: "math.elf", 3: "pack.elf"}
# Value-like ISA fields and config fields that hold addresses, counts or pointers, not modes.
MASK_ARG = re.compile(
    r"(value|imm|^dst$|lreg_ind|addr(?!_mode|_cnt_context)|offset|size|count|cnt$|base|_lo$|_hi$|_ptr|data)",
    re.I,
)
MASK_FIELD = re.compile(r"(_addr$|_address$|^SCRATCH|semaphore|dbg)", re.I)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cov", required=True, type=Path)
    p.add_argument(
        "--isa", required=True, type=Path, help="ttsim data/<chip> directory"
    )
    p.add_argument("--addr2line", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    return p.parse_args()


def read_segment(path):
    seg = {"E": [], "T": [], "C": [], "N": None, "V": None, "D": None, "P": None}
    with open(path) as f:
        for line in f:
            kind, _, rest = line.rstrip("\n").partition(" ")
            if kind in ("N", "V", "P"):
                seg[kind] = rest
            elif kind == "D":
                seg["D"] = [int(x) for x in rest.split()]
            else:
                seg[kind].append(rest.split())
    return seg


def _relpath(file):
    for marker in ("/tt_metal/", "/tests/"):
        i = file.find(marker)
        if i >= 0:
            return file[i + 1 :]
    return file


def symbolize(job):
    """Map PCs of one ELF to function@file:line (innermost inline frame)."""
    addr2line, elf, pcs = job
    out = subprocess.run(
        [addr2line, "-f", "-C", "-e", elf, *pcs], capture_output=True, text=True
    ).stdout.splitlines()
    return elf, {
        pc: f"{out[2 * i]}@{_relpath(out[2 * i + 1])}" for i, pc in enumerate(pcs)
    }


def decode_inst(isa_by_opcode, word):
    op = (word >> 24) & 0xFF
    name, args = isa_by_opcode.get(op, (f"OP{op:02x}", {}))
    fields = []
    for arg, (hi, lo) in args.items():
        if MASK_ARG.search(arg):
            continue
        fields.append(f"{arg}={(word >> lo) & ((1 << (hi - lo + 1)) - 1)}")
    return name, " ".join(fields)


def field_items(regs, index, value, prefix):
    for fld in regs.get(str(index), []):
        if MASK_FIELD.search(fld["name"]):
            continue
        v = (value >> fld["shift"]) & ((1 << fld["size"]) - 1)
        yield f"{prefix}{fld['name']}={v}"


def main():
    a = parse_args()
    isa = json.loads((a.isa / "tensix_isa.json").read_text())
    isa_by_opcode = {
        d["opcode"]: (
            name,
            {
                k: tuple(int(x) for x in v.split(":"))
                for k, v in d.get("args", {}).items()
            },
        )
        for name, d in isa.items()
    }
    regs = json.loads((a.isa / "tensix_regs.json").read_text())

    segs = [read_segment(p) for p in sorted(a.cov.glob("*.cov"))]
    segs = [s for s in segs if s["N"] and s["N"] != "None"]
    dropped = sum(1 for s in segs if s["D"] and any(s["D"]))
    print(
        f"{len(segs)} launches, {len({s['N'] for s in segs})} tests, {dropped} with dropped records"
    )

    # Symbolize every PC per ELF, deduplicated by ELF content.
    pcs_by_elf = defaultdict(set)
    shared_brisc = None
    for s in segs:
        for core, pc, target, _ in ((int(e[1]), e[2], e[3], e[4]) for e in s["E"]):
            if core in ELF:
                elf = os.path.join(s["V"], "elf", ELF[core])
                pcs_by_elf[elf].update((pc, target))
    digest = {}
    for elf in pcs_by_elf:
        digest[elf] = hashlib.sha1(Path(elf).read_bytes()).hexdigest()
    by_digest = defaultdict(set)
    rep = {}
    for elf, pcs in pcs_by_elf.items():
        by_digest[digest[elf]].update(pcs)
        rep.setdefault(digest[elf], elf)
    jobs = [(a.addr2line, rep[d], sorted(pcs)) for d, pcs in by_digest.items()]
    print(f"{len(pcs_by_elf)} ELFs, {len(jobs)} distinct images to symbolize")
    sym = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for elf, table in ex.map(symbolize, jobs, chunksize=8):
            sym[digest[elf]] = table

    items_by_test = defaultdict(set)
    for s in segs:
        items = items_by_test[s["N"]]
        for e in s["E"]:
            core = int(e[1])
            if core not in ELF:
                items.add(
                    f"E|{CORES.get(core, core)}|{e[2]}|{e[3]}"
                )  # firmware: raw PCs
                continue
            table = sym[digest[os.path.join(s["V"], "elf", ELF[core])]]
            items.add(f"E|{CORES[core]}|{table[e[2]]}|{table[e[3]]}")
        for t in s["T"]:
            pipe, word = t[2], int(t[3], 16)
            name, fields = decode_inst(isa_by_opcode, word)
            items.add(f"O|{pipe}|{name}")
            items.add(f"I|{pipe}|{name} {fields}")
            if name == "SETC16":
                reg, val = (word >> 16) & 0xFF, word & 0xFFFF
                items.update(field_items(regs["thread_cfg"], reg, val, f"S|{pipe}|"))
        for c in s["C"]:
            items.update(
                field_items(regs["cfg"], int(c[3], 16) // 4, int(c[4], 16), "C|")
            )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as f:
        for node, items in sorted(items_by_test.items()):
            f.write(json.dumps({"node": node, "items": sorted(items)}) + "\n")
    universe = set().union(*items_by_test.values())
    kinds = defaultdict(int)
    for it in universe:
        kinds[it[0]] += 1
    print("universe:", dict(sorted(kinds.items())), "total", len(universe))


if __name__ == "__main__":
    main()
