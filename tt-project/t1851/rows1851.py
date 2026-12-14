#!/usr/bin/env python3
"""rows1851.py <results.jsonl> [<task 1844 results.jsonl>]: the arm table of task 1851's one job.

Per timed clip: arm, seed, the four forwards, clip seconds and its parts (from the driver's marks), the driver's
noise copy (now after the clip's end mark), host load, chip clock, the block sizes the matmul calls got, and whether
frames, latent and sound hash equal the first served arm's clip of the same seed. Then per arm the means and the
difference to the served arms, beside the spread of the served clips. A row is left out when it is a warm-up clip,
when every chip reads 1200 MHz or less at a read, or when the 1-minute host load is 48 or more.
The job does not time an op alone: to_qkv / to_out ms a forward is the profiled served figure (tasks 1637, 1675:
to_qkv 149.5, to_out 100.9 at 73,728 rows) plus the arm's forward difference (each arm changes one op).
"""
import json
import sys
from collections import OrderedDict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
old = {}
if len(sys.argv) > 2:
    for l in open(sys.argv[2]):
        r = json.loads(l) if l.strip() else {}
        if r.get("mode") == "text alone" and not r.get("warm_up_clip"):
            old[r["seed"]] = r.get("noise_sha256")
PROF = {"xq6": ("to_qkv", 149.5), "xq4": ("to_qkv", 149.5), "xo8": ("to_out", 100.9)}
mean = lambda v: sum(v) / len(v) if v else float("nan")
arms, ref, out = OrderedDict(), {}, []
for r in rows:
    clip = r.get("clip", "?")
    arm = r.get("t1851_arm") or "?"
    m, fs, st = r.get("marks") or {}, r.get("forward_start_t") or [], r.get("step_t") or []
    clk = [c for c in (r.get("aiclk"), r.get("aiclk_mid"), r.get("aiclk_end")) if c]
    load = (r.get("host") or {}).get("load1")
    why = ""
    if r.get("warm_up_clip") or clip.split(arm + "-")[-1].startswith("w"):
        why = "warm-up"
    elif any(c[1] <= 1200 for c in clk):
        why = "clock capped"
    elif load is not None and load >= 48:
        why = "host load"
    fw = [st[i] - fs[i] for i in range(min(len(st), len(fs)))]
    d = dict(clip=clip, arm=arm, seed=r.get("seed"), why=why, fw=fw, clip_s=r.get("call_s"), load=load, clk=clk,
             blocks=r.get("agmm_blocks"), env=r.get("t1851_env"), noise_save_s=r.get("noise_save_s"),
             hashes=(r.get("frames_sha256"), r.get("latent_sha256"), r.get("audio_sha256")), noise=r.get("noise_sha256"))
    if fw and "denoising:start" in m and "encoder:end" in m:
        d["parts"] = OrderedDict(
            encode=m["encoder:end"] - m.get("encoder:start", m["encoder:end"]),
            pre=m["denoising:start"] - m["encoder:end"], setup=fs[0] - m["denoising:start"], forwards=sum(fw),
            between=(st[-1] - fs[0]) - sum(fw), tail=m.get("denoising:end", st[-1]) - st[-1],
            vae=m.get("vae:end", 0) - m.get("vae:start", 0), audio=m.get("audio:end", 0) - m.get("audio:start", 0))
    out.append(d)
    if not r.get("warm_up_clip"):
        arms.setdefault(arm, []).append(d)
        if arm.startswith("xs"):
            ref.setdefault(d["seed"], d)
print("clip rows: arm seed | forwards s | clip s | load | clock min-max MHz | same as served: frames latent sound | left out")
for d in out:
    s = ref.get(d["seed"])
    eq = " ".join("yes" if s and a == b and a else "NO" for a, b in zip(d["hashes"], s["hashes"] if s else (0, 0, 0)))
    ck = ",".join(f"{c[0]}-{c[1]}" for c in d["clk"])
    print(f"{d['arm']:4} {d['seed']} | {' '.join(f'{x:.3f}' for x in d['fw'])} = {sum(d['fw']):.3f} | {d['clip_s']} | "
          f"{d['load'] if d['load'] is None else round(d['load'], 1)} | {ck} | {eq} | {d['why'] or '-'} | noise copy {d['noise_save_s']}")
print("\nblock sizes the matmul calls got (eager warm and trace capture), per arm:")
for a, ds in arms.items():
    print(f"  {a} env={ds[0]['env']}: {json.dumps(ds[0]['blocks'], sort_keys=True)[:700]}")
ok = lambda ds: [d for d in ds if not d["why"] and d["fw"]]
served = [d for a, ds in arms.items() if a.startswith("xs") for d in ok(ds)]
sf, sc = [sum(d["fw"]) / len(d["fw"]) for d in served], [d["clip_s"] for d in served]
if served:
    print(f"\nserved: {len(served)} clips, forward {mean(sf):.4f} s (min {min(sf):.4f}, max {max(sf):.4f}, spread {max(sf) - min(sf):.4f}); "
          f"clip {mean(sc):.3f} s (min {min(sc):.3f}, max {max(sc):.3f}, spread {max(sc) - min(sc):.3f})")
    for a, ds in arms.items():
        g = ok(ds)
        if not g:
            print(f"{a}: no usable clip"); continue
        f, c = mean([sum(d["fw"]) / len(d["fw"]) for d in g]), mean([d["clip_s"] for d in g])
        same = all(d["hashes"][0] and ref.get(d["seed"]) and d["hashes"][0] == ref[d["seed"]]["hashes"][0] for d in g)
        op = PROF.get(a)
        opl = f"; {op[0]} about {op[1] + (f - mean(sf)) * 1000:.1f} ms a forward (served {op[1]})" if op else ""
        print(f"{a}: {len(g)} clips, forward {f:.4f} s ({(f - mean(sf)) * 1000:+.1f} ms), forwards a clip {(f - mean(sf)) * 4:+.3f} s, "
              f"clip {c:.3f} s ({c - mean(sc):+.3f} s), frames byte-equal to served: {'yes' if same else 'NO'}{opl}")
    p = [d["parts"] for d in served if "parts" in d]
    if p:
        tot = {k: mean([q[k] for q in p]) for k in p[0]}
        rest = mean(sc) - sum(tot.values())
        print("\nreconcile (served mean): " + " + ".join(f"{k} {v:.3f}" for k, v in tot.items()) + f" + not marked {rest:.3f} = clip {mean(sc):.3f} s; "
              f"per step {tot['forwards'] / 4:.4f} x 4")
ns = [d["noise_save_s"] for d in out if isinstance(d["noise_save_s"], (int, float))]
if ns:
    print(f"\nnoise copy after the end mark: mean {mean(ns):.3f} s (min {min(ns):.3f}, max {max(ns):.3f}) a clip, outside clip seconds")
for seed, n in old.items():
    s = ref.get(seed)
    if s:
        print(f"noise sha256 of seed {seed} against task 1844's row: {'same' if s['noise'] == n else 'DIFFERENT'}")
