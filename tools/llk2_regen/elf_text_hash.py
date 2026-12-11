#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Hash the executable sections of every kernel ELF in a tt-metal JIT cache, and compare two such hash lists.

Usage:
    elf_text_hash.py hash <TT_METAL_CACHE dir> [--filter SUBSTR ...] > hashes.tsv
    elf_text_hash.py compare <before.tsv> <after.tsv>

hash: walks <dir>/**/{kernels,firmware}/.../*.elf and prints one line per ELF:
    kernels/<stem>/<hash>/<proc>/<file> (or firmware/...)  <sha256 of the executable sections, in section order>  <section names and sizes>
The section bytes are read from the ELF directly (objcopy to a pipe fails; see knowledge/board-and-box.md).
Executable sections are those with SHF_EXECINSTR; NOBITS sections have no bytes and are skipped.
compare: matches lines by key and exits 0 only when both files have the same keys and every hash is equal.
"""

import argparse
import hashlib
import os
import struct
import sys

SHF_EXECINSTR = 0x4
SHT_NOBITS = 8


def exec_sections(path):
    """Return [(name, bytes)] of the executable sections of a 32- or 64-bit little-endian ELF, in file order."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF":
        raise ValueError(f"{path}: not an ELF file")
    is64 = data[4] == 2
    if data[5] != 1:
        raise ValueError(f"{path}: not little-endian")
    if is64:
        (shoff,) = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        fmt = "<IIQQQQIIQQ"
    else:
        (shoff,) = struct.unpack_from("<I", data, 0x20)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x2E)
        fmt = "<IIIIIIIIII"
    headers = [struct.unpack_from(fmt, data, shoff + i * shentsize) for i in range(shnum)]
    strtab = headers[shstrndx]
    str_off = strtab[4]

    def name_of(off):
        end = data.index(b"\x00", str_off + off)
        return data[str_off + off : end].decode()

    out = []
    for h in headers:
        sh_name, sh_type, sh_flags, _addr, sh_offset, sh_size = h[:6]
        if sh_flags & SHF_EXECINSTR and sh_type != SHT_NOBITS:
            out.append((name_of(sh_name), data[sh_offset : sh_offset + sh_size]))
    return out


def cmd_hash(args):
    rows = []
    for root, _dirs, files in os.walk(args.cache):
        parts = root.split(os.sep)
        tops = [i for i, p in enumerate(parts) if p in ("kernels", "firmware")]
        if not tops:
            continue
        rel = parts[tops[-1] :]
        for fn in files:
            if not fn.endswith(".elf"):
                continue
            key = "/".join(rel + [fn])
            if args.filter and not any(s in key for s in args.filter):
                continue
            secs = exec_sections(os.path.join(root, fn))
            h = hashlib.sha256()
            for name, b in secs:
                h.update(name.encode() + b"\x00" + b)
            rows.append((key, h.hexdigest(), ",".join(f"{n}:{len(b)}" for n, b in secs)))
    for row in sorted(rows):
        print("\t".join(row))
    print(f"{len(rows)} ELF files hashed", file=sys.stderr)
    return 0 if rows else 1


def load(path):
    out = {}
    with open(path) as f:
        for line in f:
            key, digest, secs = line.rstrip("\n").split("\t")
            out[key] = (digest, secs)
    return out


def cmd_compare(args):
    a, b = load(args.before), load(args.after)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    differ = sorted(k for k in set(a) & set(b) if a[k][0] != b[k][0])
    same = len(set(a) & set(b)) - len(differ)
    for k in only_a:
        print(f"ONLY_BEFORE {k}")
    for k in only_b:
        print(f"ONLY_AFTER {k}")
    for k in differ:
        print(f"DIFFER {k} {a[k][1]} -> {b[k][1]}")
    print(f"identical={same} differ={len(differ)} only_before={len(only_a)} only_after={len(only_b)}")
    return 0 if not (only_a or only_b or differ) and same > 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash")
    h.add_argument("cache")
    h.add_argument("--filter", nargs="*", default=[])
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    args = p.parse_args()
    return cmd_hash(args) if args.cmd == "hash" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
