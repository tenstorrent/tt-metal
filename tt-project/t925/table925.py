#!/usr/bin/env python3
"""table925.py: the timing job's records (test_t925_drive.py) as tables.

  table925.py timeline <results.jsonl> [arm] [kind]   one arm's spans in order, mean over its clips (ms)
  table925.py parts <results.jsonl>...                 per arm: the clip split into parts that sum to its wall time
  table925.py clips <results.jsonl>...                 one line per clip
  table925.py reuse <results.jsonl>                    the reuse set: per clip encoder, keep or hit, and the output
A span is [name, start s, seconds, depth]; a span with no sync inside is host time only.
"""
import json
import statistics
import sys
from collections import defaultdict


def load(paths):
    return [json.loads(line) for p in paths for line in open(p) if line.strip()]


def by_arm(recs, kind="timed"):
    out = defaultdict(list)
    for r in recs:
        if r["kind"] == kind:
            out[r["arm"]].append(r)
    return out


def mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else 0.0


def timeline(recs):
    """Spans keyed by (name, occurrence), averaged over the clips that share the first clip's span list."""
    keys = [[(s[0], s[3]) for s in r["spans"]] for r in recs]
    same = [r for r, k in zip(recs, keys) if k == keys[0]]
    rows = []
    for i, (name, depth) in enumerate(keys[0]):
        rows.append((name, depth, mean(r["spans"][i][1] for r in same), mean(r["spans"][i][2] for r in same)))
    return rows, len(same), len(recs)


def parts(rec):
    """One clip in parts that sum to wall_s. Top-level spans only; `sync` inside the step loop is device wait."""
    sp = rec["spans"]
    out = defaultdict(float)
    start = {name: s for name, s, _, _ in reversed(sp)}  # first start of each name
    enc = [s for s in sp if s[0] == "encode_prompt"][0]
    out["text encode: host"] = enc[2]
    out["text encode: device left (probe)"] = sum(s[2] for s in sp if s[0] == "probe_encode_drain")
    den = [s for s in sp if s[0] in ("denoise_lowres", "denoise") and s[3] == min(x[3] for x in sp if x[0] == s[0])]
    den0, den1 = den[0][1], den[-1][1] + den[-1][2]
    out["before the text encode"] = enc[1]
    out["text encode end to denoise start"] = den0 - (enc[1] + enc[2]) - out["text encode: device left (probe)"]
    fwd = [s for s in sp if s[0] == "forward"]
    steps = rec["step_end_s"]
    sec0 = rec["section_start_s"].get("denoising", den0)
    ends = [sec0 + t for t in steps]
    # per stage: set-up = stage start to its first forward's start
    setup, k = 0.0, 0
    for d, n in zip(den, rec["stage_steps"]):
        setup += fwd[k][1] - d[1] - sum(s[2] for s in sp if s[0] == "probe_before_forward" and d[1] <= s[1] < fwd[k][1])
        k += n
    out["set-up before each stage's step 1"] = setup
    out["forwards: host dispatch"] = sum(s[2] for s in fwd)
    probe = sum(s[2] for s in sp if s[0] == "probe_before_forward")
    out["probe syncs before forwards"] = probe
    loop = 0.0
    k = 0
    for d, n in zip(den, rec["stage_steps"]):
        loop += ends[k + n - 1] - fwd[k][1]
        k += n
    out["steps: device wait and step updates"] = loop - out["forwards: host dispatch"] - (
        probe - sum(s[2] for s in sp if s[0] == "probe_before_forward" and any(d[1] <= s[1] < fwd[i][1] for d, i in _first(den, rec)))
    )
    tail = 0.0
    k = 0
    for d, n in zip(den, rec["stage_steps"]):
        tail += d[1] + d[2] - ends[k + n - 1]
        k += n
    out["after each stage's last step (readback, checks)"] = tail
    if len(den) > 1:
        out["between the stages"] = den[1][1] - (den[0][1] + den[0][2])
    aud = [s for s in sp if s[0] == "decode_audio"]
    vid = [s for s in sp if s[0] == "decode_video"]
    cur = den1
    if aud:
        out["denoise end to audio decode"] = aud[0][1] - cur
        out["audio decode"] = aud[0][2]
        cur = aud[0][1] + aud[0][2]
    if vid:
        out["to video decode"] = vid[0][1] - cur
        out["video decode"] = vid[0][2]
        cur = vid[0][1] + vid[0][2]
    out["after the decodes"] = rec["wall_s"] - cur
    return dict(out)


def _first(den, rec):
    k = 0
    for d, n in zip(den, rec["stage_steps"]):
        yield d, k
        k += n


def main(argv):
    mode, paths = argv[1], argv[2:]
    if mode == "timeline":
        recs = load(paths[:1])
        arm = paths[1] if len(paths) > 1 else None
        kind = paths[2] if len(paths) > 2 else "timed"
        for name, clips in by_arm(recs, kind).items():
            if arm and name != arm:
                continue
            rows, n, total = timeline(clips)
            print(f"## {name}: {n} of {total} {kind} clips, wall {mean(c['wall_s'] for c in clips):.3f} s")
            for sname, depth, start, dur in rows:
                print(f"{start * 1e3:9.1f} {dur * 1e3:9.1f}  {'  ' * depth}{sname}")
    elif mode == "parts":
        arms = by_arm(load(paths))
        names = []
        table = {}
        for arm, clips in arms.items():
            ps = [parts(c) for c in clips]
            table[arm] = {k: mean(p.get(k, 0.0) for p in ps) for p in ps for k in p}
            table[arm]["WALL"] = mean(c["wall_s"] for c in clips)
            table[arm]["sum of parts"] = mean(sum(p.values()) for p in ps)
            table[arm]["clips"] = len(clips)
            names += [k for k in table[arm] if k not in names]
        print("| part | " + " | ".join(table) + " |")
        print("|---|" + "---|" * len(table))
        for k in names:
            print(f"| {k} | " + " | ".join(f"{table[a].get(k, 0):.3f}" for a in table) + " |")
    elif mode == "clips":
        for r in load(paths):
            v = r.get("vae") or {}
            print(
                r["cell"], r["arm"], f"s{r['seed']}", r["kind"], f"wall {r['wall_s']:.3f}",
                " ".join(f"{k} {x:.3f}" for k, x in r["sections_s"].items()),
                f"steps {[round(b - a, 3) for a, b in zip([0] + r['step_end_s'], r['step_end_s'])]}",
                f"vae dev {v.get('device', '-')} blend {v.get('blend', '-')}",
                f"load {r['load1']} free {r['mem_free_gb']} G misses {sum((r.get('cache_misses') or {}).values())}",
                f"job {r['job']}",
            )
    elif mode == "reuse":
        # per clip: did it run the encoder, keep the rows or upload kept rows; time to its first forward; output
        rows = defaultdict(list)
        for r in load(paths):
            sp = r["spans"]
            enc = [s for s in sp if s[0] == "encode_prompt"][0]
            inside = [s[0] for s in sp if enc[1] <= s[1] < enc[1] + enc[2]]
            state = "hit" if "encoder_forward" not in inside else "keep" if "local_device_to_torch" in inside else "encoder"
            fwd = min(s[1] for s in sp if s[0] == "forward")
            step1 = r["section_start_s"]["denoising"] + r["step_end_s"][0]
            print(
                r["cell"], r["arm"], r["kind"], f"n{r['n']}", state, f"wall {r['wall_s']:.3f}",
                f"encode_prompt {enc[2]:.3f} to first forward {fwd:.3f} step 1 ends {step1:.3f}",
                f"digest {r.get('digest', '-')[:10]} diff {r.get('max_abs_diff', 0)} psnr {r.get('psnr_db', '-')}",
                f"misses {sum((r.get('cache_misses') or {}).values())} load {r['load1']} free {r['mem_free_gb']} G",
            )
            if r["kind"] == "timed":
                rows[r["arm"], state].append((r["wall_s"], enc[2], fwd, step1))
        for (arm, state), v in rows.items():
            med = [statistics.median(x) for x in zip(*v)]
            print(f"## {arm} {state}: {len(v)} clips, median wall {med[0]:.3f} encode_prompt {med[1]:.3f} "
                  f"to first forward {med[2]:.3f} step 1 ends {med[3]:.3f}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
