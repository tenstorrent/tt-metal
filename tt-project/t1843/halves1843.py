#!/usr/bin/env python3
# t1843: which half of a block adds the difference. Per block, the two halves' own contributions
# (attention half: mid - input; feed-forward half: output - mid), side A (the reference) against side B.
#   halves1843.py A_DIR B_DIR SLOTS(comma, the authors' slots) [--points points.json]
# A side without blockNN.mid.pt gets its mid derived from the recorder's children (input + gate * attn).
# Prints one line a block and half: HALF {json}: the relative error and PCC of the contribution by stream, and
# rms_a (the contribution's size on side A), so a large relative error of a small contribution is seen as such.
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmpblk1843 as C  # noqa: E402


def block_input(side, slot, slots):
    earlier = [s for s in slots if s < slot and side.has(f"block{s:02d}")]
    if earlier:
        return side.get(f"block{earlier[-1]:02d}")
    return side.get("packed") if side.has("packed") else C.packed_from_streams(side)


def mid_of(side, slot, before):
    name = f"block{slot:02d}"
    if side.has(f"{name}.mid"):
        return C.rows2d(side.get(f"{name}.mid"))
    return C.rows2d(C.derived_mid(side, slot, before)[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a_dir")
    p.add_argument("b_dir")
    p.add_argument("slots")
    p.add_argument("--points")
    p.add_argument("--chunk", type=int, default=2048)
    args = p.parse_args()
    A, B = C.Side(args.a_dir, "A"), C.Side(args.b_dir, "B", None, args.points)
    both = A.names & B.names
    blocks = sorted(n for n in both if C.BLOCK.match(n) and "." not in n)
    C.guess_layout(A, B, blocks[0], args.chunk)
    C.guess_layout(B, A, blocks[0], args.chunk)
    if not A.idx and not B.idx:
        C.self_layout(A, blocks[0], args.chunk)
        if not A.idx:
            C.self_layout(B, blocks[0], args.chunk)
        C.guess_layout(A, B, blocks[0], args.chunk)
        C.guess_layout(B, A, blocks[0], args.chunk)
    slots = sorted({int(C.BLOCK.match(n).group(1)) for n in (A.names | B.names) if C.BLOCK.match(n)})
    for slot in [int(s) for s in args.slots.split(",")]:
        name = f"block{slot:02d}"
        try:
            ia, ib = block_input(A, slot, slots), block_input(B, slot, slots)
            ma, mb = mid_of(A, slot, ia), mid_of(B, slot, ib)
            ia, ib = C.rows2d(ia).float(), C.rows2d(ib).float()
            oa, ob = C.rows2d(A.get(name)).float(), C.rows2d(B.get(name)).float()
            for half, da, db in (("attn", ma.float() - ia, mb.float() - ib), ("ff", oa - ma.float(), ob - mb.float())):
                rec, _ = C.compare(name, da.unsqueeze(0), db.unsqueeze(0), A, B, args.chunk)
                row = {"block": slot, "half": half}
                for s in C.STREAMS:
                    if isinstance(rec.get(s), dict):
                        row[s] = {k: rec[s].get(k) for k in ("pcc", "rel_l2", "rms_a")}
                print("HALF", json.dumps(row), flush=True)
            rec, _ = C.compare(name, ia.unsqueeze(0), ib.unsqueeze(0), A, B, args.chunk)
            print("HALF", json.dumps({"block": slot, "half": "input", **{s: {k: rec[s].get(k) for k in ("pcc", "rel_l2", "rms_a")}
                                                                          for s in C.STREAMS if isinstance(rec.get(s), dict)}}), flush=True)
        except Exception as e:  # noqa: BLE001 (one block's files missing must not end the others)
            print("HALF", json.dumps({"block": slot, "error": f"{type(e).__name__}: {e}"[:300]}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
