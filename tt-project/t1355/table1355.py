#!/usr/bin/env python3
"""t1355: the before/after table of one job's renders.jsonl.

  table1355.py <renders.jsonl>

Per split (shape, small + full forwards, arm) and variant (.old = the learned upscaler eager,
MINIMAX_H3_LOWRES_UPSCALER_TRACE=0; .new = the head as it is, the upscaler traced):
the mean over the timed clips of the clip time, of each timed call of the pipeline and of the
forwards, then old minus new, then the proof that every clip of a split and seed is the same
output. Warm-up clips (`-w`) are left out and counted.
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict

# (latent sha256, frames crc32, sound sha256 or None) the same noise gave on earlier trees: 4 small + 1 full in
# task 1329's job 755 (tree c03c0c2ef67d), 3 small + 1 full Euler in task 1324's job 738 (tree f08d45a1ebf1)
REFS_1316 = {
    ("fl f4r1-2p", 1, 44): ("3d6fd43c0400a8ef", "f8946e8b", "309f34522612574c"),
    ("fl f4r1-2p", 1, 42): ("ca586b31a1c53acc", "ac31f7a1", "38ecb0b53fc51685"),
    ("fl f3r1-2e", 1, 44): ("05ff5d6955c95367", "06535569", None),
    ("fl f3r1-2e", 1, 42): ("4bbaf901225284c8", "5dc961cf", None),
}
CALLS = ["_encode_request_prompt", "_encode_keyframes", "_encode_keyframes_host", "_lowres_stage", "_denoise_lowres",
         "_denoise", "_learned_upscale", "_refine_noise", "_denoise_refine", "_decode_audio", "_decode_video"]  # fmt: skip
DECODE = ["host_prep", "upload", "device", "device_synced", "readback", "blend", "readback_join", "total"]


def split(r):
    m = re.search(r"ex\d(s|fl)-10-(f\d(?:r\d)?-\w+?)-s\d+", r["name"])
    return f"{m.group(1)} {m.group(2)}"


def row(r):
    out = {"clip": r["render_s"], "to first forward": r["to_denoise_s"]}
    for attr, _start, dur, thread in r.get("calls", []):
        out[attr] = out.get(attr, 0.0) + dur
        if attr == "_refine_noise":
            out["_refine_noise on request thread"] = float(thread == "MainThread")
    steps, ends = r.get("step_s", []), r.get("step_end_s", [])
    small = r.get("lowres_forwards", 0)
    if steps:
        out["first step"] = steps[0]
        later = steps[1:small] if small else steps[1:]
        if later:
            out["later forward"] = st.mean(later)
    if small and len(ends) > small:
        out["last small forward's end to refine forward's end"] = ends[small] - ends[small - 1]
        if len(ends) > small + 1:
            out["later refine forward"] = st.mean(steps[small + 1 :])
    if ends:
        out["after the last forward"] = r["render_s"] - ends[-1]
    waits = [w for w in r.get("waits") or [] if w[3] == "MainThread"]
    if waits and ends:  # the request thread inside the denoise window: in trace replay calls, in device syncs, outside both
        t0, n = r["to_denoise_s"], len(ends)
        inside = [w for w in waits if t0 <= w[1] < ends[-1]]
        for kind in ("trace", "sync"):
            out[f"denoise window, per forward: in {kind} calls"] = sum(w[2] for w in inside if w[0] == kind) / n
            out[f"denoise window, per forward: {kind} calls"] = sum(w[0] == kind for w in inside) / n
        out["denoise window, per forward: host outside both"] = (ends[-1] - t0 - sum(w[2] for w in inside)) / n
        after = [w for w in waits if w[1] >= ends[-1]]
        out["after the last forward: in trace calls"] = sum(w[2] for w in after if w[0] == "trace")
        out["after the last forward: in sync calls"] = sum(w[2] for w in after if w[0] == "sync")
        before = [w for w in waits if w[1] < t0]
        out["before the first forward: in trace + sync calls"] = sum(w[2] for w in before)
    for k in DECODE:
        v = (r.get("decode_profile") or {}).get(k)
        if isinstance(v, (int, float)):
            out["decode." + k] = v
    out["load1"] = r["host"]["load1"]
    out["MemAvailable G"] = r["host"].get("MemAvailable", 0.0)
    return out


def main(path):
    recs = [json.loads(x) for x in open(path) if x.strip()]
    timed = [r for r in recs if r.get("timed") and not r.get("error")]
    print(f"{len(recs)} clips, {len(timed)} timed, {len(recs) - len(timed)} warm-up or failed left out")
    for r in recs:
        if r.get("error") or r.get("warnings"):
            print("  !", r["name"], str(r.get("error") or r.get("warnings"))[:200])
    groups = defaultdict(list)
    for r in timed:
        groups[(split(r), r["variant"])].append(r)
    means = {}
    for (sp, var), rs in sorted(groups.items()):
        rows = [row(r) for r in rs]
        keys = ["clip", "to first forward", *CALLS, *[k for k in rows[0] if k not in CALLS and k not in ("clip", "to first forward")]]
        means[(sp, var)] = m = {k: st.mean(x[k] for x in rows if k in x) for k in keys if any(k in x for x in rows)}
        print(f"\n== {sp} .{var}: {len(rs)} clips ({', '.join(r['name'].split('ex4fl-10-')[-1] for r in rs)})")
        print("   clip s per clip:", " ".join(f"{x['clip']:.3f}" for x in rows), "| load1:", " ".join(f"{x['load1']:.0f}" for x in rows))
        for k, v in m.items():
            spread = [x[k] for x in rows if k in x]
            print(f"   {k:<50} {v:8.4f}   min {min(spread):.4f} max {max(spread):.4f}")
    for sp in sorted({k[0] for k in means}):
        if (sp, "old") in means and (sp, "new") in means:
            o, n = means[(sp, "old")], means[(sp, "new")]
            print(f"\n== {sp}: old minus new (seconds saved by the head; + is a gain)")
            for k in o:
                if k in n and k not in ("load1", "MemAvailable G", "_refine_noise on request thread"):
                    print(f"   {k:<50} {o[k]:8.4f} -> {n[k]:8.4f}   {o[k] - n[k]:+.4f}")
    print("\n== same output: every clip of a split and seed, all variants")
    ident = defaultdict(list)
    for r in recs:
        if not r.get("error"):
            ident[(split(r), r.get("refine_forwards", 0), r["seed"])].append(r)
    for key, rs in sorted(ident.items()):
        lat, crc, snd = ({str(r.get(k)) for r in rs} for k in ("latent_sha256", "crc32", "audio_sha256"))
        ref = REFS_1316.get(key)
        same_ref = ref and all(str(r.get("latent_sha256", "")) == ref[0] and str(r.get("crc32")) == ref[1] and ref[2] in (None, r.get("audio_sha256")) for r in rs)
        proofs = [r["same_as_first"] for r in rs if "same_as_first" in r]
        ok = all(p["frames"] and p["latent"] and p["sound"] for p in proofs)
        print(f"   {key[0]} seed {key[2]}: {len(rs)} clips, latents {sorted(lat)}, frames crc32 {sorted(crc)}, sound {sorted(snd)}; "
              f"frames+latent+sound equal to the first clip in {sum(p['frames'] and p['latent'] and p['sound'] for p in proofs)} of {len(proofs)}"
              f"{'' if ok else ' (DIFFERS)'}; the earlier tree's latent, frames and sound (where held): {'same' if same_ref else 'no' if ref else 'none on record'}")  # fmt: skip
        for r in rs:
            p = r.get("same_as_first")
            if p and not (p["frames"] and p["latent"] and p["sound"]):
                print("     differs:", r["name"], {k: v for k, v in p.items() if k != "first"})


if __name__ == "__main__":
    main(sys.argv[1])
