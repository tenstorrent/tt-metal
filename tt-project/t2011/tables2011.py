"""tables2011.py <seed> [<seed> ...]: writes tables-s<seed>.txt in task 2011's private folder from the result rows.

Per arm: the keys, the 6 x 49 dispatch table (D dense, S sparse), 1 - sigma of each forward, the seconds of each
forward with the marks that make one not a steady forward, the stages, the mask shares, the chip clock and the load.
Forwards count from 1 here; the rows count them from 0.
"""
import json
import sys
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t2011/out")
P = Path("/home/smarton/fasth3/private/flash-sparse-schedule")
ARMS = ("D", "M234", "N", "NE")


def last(arm, seed):
    f = Q / arm / "results.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    rows = [r for r in rows if r.get("kind") == "clip" and r.get("seed") == seed]
    return rows[-1] if rows else None


def one(arm, r):
    out = [f"== arm {arm}, seed {r['seed']}, stage {r['stage']}, accepted {r.get('accepted')}"
           + (f", {r['rejected']}" if r.get("rejected") else "")]
    out.append(f"keys {json.dumps(r['env'])}; blocks kept dense by the driver {r.get('edge_blocks') if r.get('edges') else 'none'}")
    out.append(f"resolved {r.get('sol_schedule')}, preset {r.get('sol_preset')}; sequence {r.get('seq')}")
    n = r.get("noise") or {}
    out.append(f"noise video {n.get('video')} audio {n.get('audio')} hooked {n.get('hooked')}")
    out.append(f"frames sha256 {r.get('frames_sha')}  sound sha256 {r.get('audio_sha')}")
    reads = {int(k) + 1: v for k, v in (r.get("mask_read_s_by_forward") or {}).items()}
    cold = r.get("cold") or {}
    prev = None
    for i, (row, st) in enumerate(zip(r["table"], r["steps"]), 1):
        s = None if prev is None else round(st[2] - prev, 3)
        prev = st[2]
        marks = []
        if i == 1:
            marks.append("ends at this second from the start of the call (text encode and set-up before it)"
                         + (", first call of the process" if cold.get("first_call_of_process") else ""))
        if i in reads:
            marks.append(f"mask read {reads[i]} s in it (instrumented)")
        if cold.get("first_sparse_forward_of_process") == i - 1:
            marks.append("first sparse forward of the process")
        sec = f"{st[2]:.3f}" if s is None else f"{s:.3f}"
        out.append(f"forward {i}  {row}  1-sigma {st[1]:.6f}  {sec} s" + (f"  [{'; '.join(marks)}]" if marks else ""))
    sec = r.get("sections") or []
    spans, open_ = [], {}
    for kind, name, t in sec:
        if kind == "start":
            open_[name] = t
        elif name in open_:
            spans.append(f"{name} {open_[name]:.3f}-{t:.3f}")
    out.append(f"stages (s from the call's start): {', '.join(spans)}; whole call {r['wall_s']} s"
               + ("  [instrumented]" if r.get("instrumented") else ""))
    out.append(f"host 1-minute load before, after {r.get('load1')}; chip clock MHz [min, max, chips] before, after {r.get('aiclk')}")
    for m in (r.get("masks") or {}).get("rows", []):
        keep = {k: m[k] for k in ("density_real", "share_padding", "share_sink_cols", "share_prefix_rows", "share_v2v",
                                  "density_v2v", "real_blocks") if k in m}
        out.append(f"mask forward {m['fwd'] + 1} block {m['block']}: {json.dumps(keep)}")
    return out


def main():
    for seed in [int(s) for s in sys.argv[1:]]:
        lines = [f"Task 2011, Flash voice clip (task 1808 form a2), seed {seed}. Development figures on blx04, relative only.",
                 "Mask shares: density_real = kept cells of the real (unpadded) blocks; share_padding = padded part of the",
                 "mask; share_sink_cols, share_prefix_rows, share_v2v = parts of the kept cells; density_v2v = kept part of",
                 "the video-to-video cells.", ""]
        for arm in ARMS:
            r = last(arm, seed)
            if r is not None:
                lines += one(arm, r) + [""]
        (P / f"tables-s{seed}.txt").write_text("\n".join(lines))
        print(f"tables-s{seed}.txt: {sum(1 for x in lines if x.startswith('=='))} arms")


if __name__ == "__main__":
    main()
