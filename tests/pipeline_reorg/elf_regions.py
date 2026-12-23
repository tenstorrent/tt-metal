#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel ELF region usage, computed the way tt_metal/llrt/tt_elffile.cpp's TrimSegments() checks it.

Each kernel ELF has a `.segments` INFO section of (segment address, trim bound, size limit) triples, written by
tt_metal/hw/toolchain/script_tng.ld. The loader finds the PT_LOAD segment whose address equals the first value,
trims (bound - address) bytes off its start, and throws "overflows region" when the remaining memory size is
larger than the limit. Region 0 is the code (`.text`, limit MEM_<proc>_KERNEL_SIZE).

Usage: elf_regions.py ROOT [ROOT ...] [--match SUBSTR ...] [--tsv OUT]
Prints one line per ELF: kernel, processor, region-0 bytes, limit, and the other regions.
"""
import os
import struct
import sys


def regions(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != b"\x7fELF" or b[5] != 1 or b[4] not in (1, 2):
        raise ValueError(f"{path}: not a little-endian ELF")
    is64 = b[4] == 2  # Quasar DM kernels are 64-bit; TRISC kernels are 32-bit
    if is64:
        e_phoff, e_shoff = struct.unpack_from("<QQ", b, 0x20)
        e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", b, 0x36)
    else:
        e_phoff, e_shoff = struct.unpack_from("<II", b, 0x1C)
        e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", b, 0x2A)
    segs = []  # PT_LOAD segments in file order: (vaddr, memsz)
    for i in range(e_phnum):
        o = e_phoff + i * e_phentsize
        if is64:
            p_type, _flags, _off, p_vaddr, _paddr, _filesz, p_memsz = struct.unpack_from("<IIQQQQQ", b, o)
        else:
            p_type, _off, p_vaddr, _paddr, _filesz, p_memsz = struct.unpack_from("<IIIIII", b, o)
        if p_type == 1:
            segs.append([p_vaddr, p_memsz])
    shdrs = []  # (name offset, file offset, size)
    for i in range(e_shnum):
        o = e_shoff + i * e_shentsize
        if is64:
            sh_name, _t, _fl, _addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", b, o)
        else:
            sh_name, _t, _fl, _addr, sh_offset, sh_size = struct.unpack_from("<IIIIII", b, o)
        shdrs.append((sh_name, sh_offset, sh_size))
    stroff = shdrs[e_shstrndx][1]

    def name(sh):
        s = b[stroff + sh[0] :]
        return s[: s.index(b"\0")].decode()

    info = next((sh for sh in shdrs if name(sh) == ".segments"), None)
    if info is None:
        raise ValueError(f"{path}: no .segments section")
    words = struct.unpack_from(f"<{info[2] // 4}I", b, info[1])
    out = []
    # Same walk as TrimSegments: triples from last to first, segments searched backwards.
    seg_ix = len(segs)
    for ix in range(len(words) // 3 * 3 - 3, -1, -3):
        vma, bound, limit = words[ix : ix + 3]
        while True:
            if seg_ix == 0:
                raise ValueError(f"{path}: cannot find segment at {vma:#x}")
            seg_ix -= 1
            if segs[seg_ix][0] == vma:
                break
        used = segs[seg_ix][1] - (bound - vma)
        out.append((ix // 3, used, limit))
    return sorted(out)


def main(argv):
    roots, match, tsv = [], [], None
    it = iter(argv)
    for a in it:
        if a == "--match":
            match.append(next(it))
        elif a == "--tsv":
            tsv = next(it)
        else:
            roots.append(a)
    rows = []
    for root in roots:
        for dp, _, fs in os.walk(root):
            for f in fs:
                # <proc>.elf only: skip the .xip.elf copies and in-progress temporaries (<proc>.<hash>_<pid>.elf)
                if not f.endswith(".elf") or f.endswith(".xip.elf") or f.count(".") != 1:
                    continue
                p = os.path.join(dp, f)
                parts = p.split(os.sep)
                if "kernels" not in parts:
                    continue
                kernel = parts[parts.index("kernels") + 1]
                if match and not any(m in kernel for m in match):
                    continue
                proc = f[:-4]
                for region, used, limit in regions(p):
                    rows.append((kernel, proc, region, used, limit, p))
    rows.sort()
    lines = [f"{k}\t{pr}\tregion{r}\t{u}\t{lim}\t{p}" for k, pr, r, u, lim, p in rows]
    if tsv:
        with open(tsv, "a") as fh:
            fh.write("".join(line + "\n" for line in lines))
    # Summary: largest code-region (region 0) use per kernel and processor.
    best = {}
    for k, pr, r, u, lim, _ in rows:
        if r != 0:
            continue
        if (k, pr) not in best or u > best[(k, pr)][0]:
            best[(k, pr)] = (u, lim)
    print(f"ELF_REGIONS {len(rows)} rows; largest code segment per kernel/processor:")
    for (k, pr), (u, lim) in sorted(best.items()):
        print(f"ELF_REGIONS {k:40} {pr:8} {u:6} / {lim:6} bytes ({u:#06x} / {lim:#06x})  room {lim - u:6}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
