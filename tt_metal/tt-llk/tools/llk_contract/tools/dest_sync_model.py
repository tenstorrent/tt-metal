#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dest-sync: the hand-off of DEST between the math and pack threads, as a small model checked over every interleaving.

The LLK contract describes state at entry-point boundaries on one thread. This tool covers what it cannot: the
ordering between threads around DEST. It models the three ways the Blackhole LLK hands DEST from math to pack and
back, and searches every interleaving of the two threads (and the unpacker, for unpack to DEST) for a few tiles.

The model is written by hand from the code at tt-metal 59a51d5, not extracted from it; each step names its source:

  math acquire     _llk_math_wait_for_dest_available_ -> math_dest_wait: SEMWAIT MATH_PACK, stall while at max
                   (cmath_common.h:302-305)
  math clear       _llk_math_clear_dest_section_: ZEROACC of the acquired half, then STALLWAIT SFPU|SYNC on MATH
                   (llk_math_common.h:134-148; used by the experimental reg_api.h:30)
  math write       the operation's writes into the acquired half: FPU (MOVA2D, ELWADD, MVMUL ...), SFPU (SFPSTORE),
                   or an unpack to DEST issued by the unpack thread after math_unpack_to_dest_math_ready
  revert           after an unpack to DEST, datacopy issues ZEROACC with Revert on the tile's faces, restoring valid
                   bits a packer ZEROACC in the same cycle may have dropped (llk_math_eltwise_unary_datacopy.h:94-112,
                   budabackend#2730)
  math commit      _llk_math_dest_section_done_ -> set_math_semaphores: STALLWAIT SYNC on MATH|SFPU, SEMPOST
                   MATH_PACK; SyncHalf flips the math half (llk_math_common.h:116-124, cmath_common.h:242-246)
  pack wait        _llk_packer_wait_for_math_done_: SEMWAIT MATH_PACK, stall while zero (llk_pack_common.h:26-35)
  pack read        PACR of the half
  pack release     _llk_pack_dest_section_done_: with clear_dest (the default, llk_pack_common_api.h:123) STALLWAIT
                   MATH on PACK, ZEROACC of the half, SEMGET; without it (reg_api.h:39) SEMGET behind STALLWAIT PACK;
                   SyncHalf flips the pack half (llk_pack_common.h:66-96)
  init             _llk_math_pack_sync_init_: SEMINIT max 2 (SyncHalf) or 1 (SyncFull), value 0
                   (llk_math_common.h:160-179)

Each access is split into a start and an end, so that two accesses are concurrent when one starts before the other
ends. Properties, from hw/tensix_ordering.yaml and Dst.md (Blackhole, tt-isa-documentation 894a5d6):

  P1 exclusive    math never writes a half while the packer reads or clears it
  P2 committed    the packer reads a half only after math committed it and before it released it
  P3 valid bits   no SFPU or unpacker write to DEST is in progress while another thread's ZEROACC is, unless a
                  revert restores the valid bits after it ("If a ZEROACC executes in the same cycle as a Vector Unit or
                  unpacker write to Dst, the write's update of DstRowValid is lost, even if the ZEROACC targets other
                  rows ... Software must not let such writes race with another thread's ZEROACC", BlackholeA0 Dst.md)
                  P3 matters only for a write that makes rows defined: a row a ZEROACC left undefined that an FPU
                  instruction has not written since (the packer reads undefined rows as zero, ZEROACC.md)
  P4 progress     every interleaving can finish all tiles (no deadlock)

Usage, from the folder above tools/:  python3 tools/dest_sync_model.py [--tiles N] [--md docs/dest_sync.md]
"""

import argparse
from collections import deque
from pathlib import Path

WRITERS = {
    "fpu": "FPU writes (copy, eltwise, matmul)",
    "fpu_then_sfpu": "FPU writes, then SFPU on the same rows (copy_tile then an SFPU op)",
    "sfpu_first": "SFPU writes rows no FPU instruction wrote since the clear (e.g. a fill or an SFPU op writing a new DEST index)",
    "unpack_revert": "unpack to DEST (32-bit copy), then the revert ZEROACC (datacopy, budabackend#2730)",
    "unpack_no_revert": "unpack to DEST without the revert (hypothetical, to show what the revert is for)",
}

CONFIGS = {
    "SyncHalf, pack clears (default)": dict(maxsem=2, halves=2, pack_clear=True, math_clear=False),
    "SyncHalf, math clears (experimental reg_api.h)": dict(maxsem=2, halves=2, pack_clear=False, math_clear=True),
    "SyncFull, pack clears": dict(maxsem=1, halves=1, pack_clear=True, math_clear=False),
}


def math_program(cfg, writer):
    """The math thread's steps for one tile, in order."""
    p = ["acquire"]
    if cfg["math_clear"]:
        p += ["mzero_start", "mzero_end"]  # ZEROACC, then STALLWAIT SFPU|SYNC on MATH: done before anything follows
    if writer == "fpu":
        p += ["w_start:fpu", "w_end"]
    elif writer == "fpu_then_sfpu":
        p += ["w_start:fpu", "w_end", "w_start:sfpu_valid", "w_end"]
    elif writer == "sfpu_first":
        p += ["w_start:sfpu_first", "w_end"]
    elif writer == "unpack_revert":
        p += ["w_start:unpack", "w_end", "revert"]
    elif writer == "unpack_no_revert":
        p += ["w_start:unpack", "w_end"]
    return p + ["commit"]


def pack_program(cfg):
    p = ["wait", "r_start", "r_end"]
    if cfg["pack_clear"]:
        p += ["pzero_start", "pzero_end"]
    return p + ["release"]


def check(cfg, writer, tiles):
    mprog, pprog = math_program(cfg, writer), pack_program(cfg)
    H = cfg["halves"]
    # state: (mi, mt, mh, pi, pt, ph, sem, committed(tuple), mwrite(kind or None), mzero, pzero, preading, lost(tuple))
    start = (0, 0, 0, 0, 0, 0, 0, (False,) * H, None, False, False, False, (False,) * H)
    seen, queue = {start}, deque([(start, ())])
    violations = {}
    finished = False

    def flag(prop, trace, msg):
        if prop not in violations or len(trace) < len(violations[prop][0]):
            violations[prop] = (trace, msg)

    while queue:
        st, trace = queue.popleft()
        mi, mt, mh, pi, pt, ph, sem, comm, mw, mz, pz, prd, lost = st
        if mt == tiles and pt == tiles:
            finished = True
            continue
        moves = []
        # math thread
        if mt < tiles:
            s = mprog[mi]
            nxt = (mi + 1) % len(mprog)
            nmt = mt + (1 if nxt == 0 else 0)
            if s == "acquire":
                if sem < cfg["maxsem"]:
                    moves.append(("math", s, dict(mi=nxt)))
            elif s == "mzero_start":
                moves.append(("math", s, dict(mi=nxt, mz=True)))
            elif s == "mzero_end":
                moves.append(("math", s, dict(mi=nxt, mz=False)))
            elif s.startswith("w_start:"):
                moves.append(("math", s, dict(mi=nxt, mw=s.split(":")[1])))
            elif s == "w_end":
                moves.append(("math", s, dict(mi=nxt, mw=None)))
            elif s == "revert":
                moves.append(("math", s, dict(mi=nxt, revert=True)))
            elif s == "commit":
                moves.append(("math", s, dict(mi=nxt, mt=nmt, sem=sem + 1, commit=mh, mh=(mh + 1) % H)))
        if pt < tiles:
            s = pprog[pi]
            nxt = (pi + 1) % len(pprog)
            npt = pt + (1 if nxt == 0 else 0)
            if s == "wait":
                if sem > 0:
                    moves.append(("pack", s, dict(pi=nxt)))
            elif s == "r_start":
                moves.append(("pack", s, dict(pi=nxt, prd=True)))
            elif s == "r_end":
                moves.append(("pack", s, dict(pi=nxt, prd=False)))
            elif s == "pzero_start":
                moves.append(("pack", s, dict(pi=nxt, pz=True)))
            elif s == "pzero_end":
                moves.append(("pack", s, dict(pi=nxt, pz=False)))
            elif s == "release":
                moves.append(("pack", s, dict(pi=nxt, pt=npt, sem=sem - 1, release=ph, ph=(ph + 1) % H)))
        if not moves:
            flag("P4", trace, "no thread can move: deadlock")
            continue
        for who, s, ch in moves:
            n = dict(mi=mi, mt=mt, mh=mh, pi=pi, pt=pt, ph=ph, sem=sem, mw=mw, mz=mz, pz=pz, prd=prd)
            n.update({k: v for k, v in ch.items() if k in n})
            c, l = list(comm), list(lost)
            if "commit" in ch:
                c[ch["commit"]] = True
            if "release" in ch:
                c[ch["release"]] = False
                l[ch["release"]] = False
            if ch.get("revert"):
                l[mh] = False
            t = trace + (f"{who}:{s}",)
            # P2: the packer starts reading only a committed half
            if s == "r_start" and not comm[ph]:
                flag("P2", t, f"packer reads half {ph} before math committed it")
            # P1: math writes and the packer reads or clears the same half at the same time
            if n["mw"] and (n["prd"] or n["pz"]) and n["mh"] == n["ph"]:
                flag("P1", t, f"math writes half {n['mh']} while the packer {'reads' if n['prd'] else 'clears'} it")
            # P3: an SFPU or unpacker write in progress while the other thread's ZEROACC is
            kind = n["mw"]
            if kind in ("sfpu_first", "unpack") and n["pz"]:
                l[n["mh"]] = True
            if kind == "sfpu_valid" and n["pz"]:
                pass  # the rows are already defined; a lost update of a valid bit that is already set changes nothing
            # a lost valid bit not restored when the packer reads that half
            if s == "r_start" and l[ph]:
                flag(
                    "P3",
                    t,
                    f"packer reads half {ph}, whose rows written by "
                    f"{'an unpack to DEST' if writer.startswith('unpack') else 'the SFPU'} lost their valid bit to the "
                    f"packer's ZEROACC of the other half: the packer reads them as zero",
                )
            key = (n["mi"], n["mt"], n["mh"], n["pi"], n["pt"], n["ph"], n["sem"], tuple(c), n["mw"], n["mz"], n["pz"], n["prd"], tuple(l))
            if key not in seen:
                seen.add(key)
                queue.append((key, t))
    if not finished:
        violations.setdefault("P4", ((), "no interleaving finishes"))
    return violations, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--md")
    a = ap.parse_args()
    lines = [
        "# DEST hand-off between math and pack (generated by tools/dest_sync_model.py)",
        "",
        f"Every interleaving of the math and pack threads for {a.tiles} tiles. P1: math never writes a half the packer "
        "reads or clears. P2: the packer reads only committed halves. P3: no SFPU or unpacker write races another "
        "thread's ZEROACC without a revert (Blackhole Dst.md). P4: no deadlock. The model is written by hand from the "
        "LLK code at tt-metal 59a51d5; see the docstring of the tool for the source of each step.",
        "",
        "| Configuration | Writer | States | P1 | P2 | P3 | P4 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    traces = []
    total_fail = 0
    for cname, cfg in CONFIGS.items():
        for w in WRITERS:
            v, n = check(cfg, w, a.tiles)
            cells = ["holds" if p not in v else "**fails**" for p in ("P1", "P2", "P3", "P4")]
            total_fail += len(v)
            lines.append(f"| {cname} | {w} | {n} | " + " | ".join(cells) + " |")
            for p, (t, msg) in sorted(v.items()):
                traces.append((cname, w, p, msg, t))
            print(f"  {cname:48s} {w:18s} {n:6d} states  " + "  ".join(f"{p}:{c.replace('*', '')}" for p, c in zip(("P1", "P2", "P3", "P4"), cells)))
    lines += ["", "Writers:", ""] + [f"- `{k}`: {d}" for k, d in WRITERS.items()]
    if traces:
        lines += ["", "## Shortest interleavings that break a property", ""]
        for cname, w, p, msg, t in traces:
            lines += [f"**{p}, {cname}, {w}:** {msg}.", "", "    " + " ; ".join(t), ""]
    if a.md:
        Path(a.md).write_text("\n".join(lines) + "\n")
    print(f"dest-sync: {len(CONFIGS)} configurations x {len(WRITERS)} writers, {a.tiles} tiles; {total_fail} (configuration, writer, property) failures")


if __name__ == "__main__":
    main()
