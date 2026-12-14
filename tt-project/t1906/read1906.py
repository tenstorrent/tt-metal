"""tt-project/t1906/read1906.py <tree results.jsonl> <serving results.jsonl>: per clip and device parameter set of a
task 1906 job: seconds, the split (before forward 1, each forward, between forwards, sound decode, VAE decode, residue),
host load at start and end, chip clock, device memory per bank; then the two sets side by side (difference in s,
digests equal or not). A clip counts as clean when the load is under 8 at its start and its end."""
import json
import os
import sys

LIMIT = 8.0


def load(path):
    return [r for r in (json.loads(l) for l in open(path) if l.strip()) if "step_end_s" in r] if os.path.isfile(path) else []


def clk(a):
    if isinstance(a, (list, tuple)) and len(a) >= 2:
        return f"{a[0]}" if a[0] == a[1] else f"{a[0]}-{a[1]}"
    return str(a)[:30]


def split(r):
    e, s = r["step_end_s"], r["fwd_start_s"]
    per = [round(e[i] - s[i], 2) for i in range(len(e))]
    between = round(sum(s[i] - e[i - 1] for i in range(1, len(e))), 2)
    sec = r.get("sections_s") or {}
    audio, vae = (sec.get("audio", 0), sec.get("vae", 0)) if isinstance(sec, dict) else (0, 0)
    rest = round(r["wall_s"] - s[0] - sum(per) - between - audio - vae, 2)
    return dict(pre1=round(s[0], 2), per=per, fwd=round(sum(per), 2), between=between, audio=round(audio, 2), vae=round(vae, 2), rest=rest)


def mem(m):
    out = []
    for k in ("dram", "trace", "l1", "l1_small"):
        d = (m or {}).get(k)
        if isinstance(d, dict):
            out.append(f'{k} used {d.get("used_mib")} free {d.get("free_mib")} largest {d.get("largest_free_mib")}')
        elif d:
            out.append(f"{k} {str(d)[:50]}")
    return "; ".join(out)


FIRST = sys.argv[3] if len(sys.argv) > 3 else "tree"
sets = {name: load(path) for name, path in zip((FIRST, "serving"), sys.argv[1:3])}
for name, clips in sets.items():
    for r in clips:
        d = split(r)
        clean = r.get("load1", 99) < LIMIT and r.get("load1_end", 99) < LIMIT
        print(f'{name:<7} {r["tag"]:<8} seed {r["seed"]} clip {r["wall_s"]:.2f} = pre1 {d["pre1"]} + fwd {d["per"]} ({d["fwd"]}) + between '
              f'{d["between"]} + sound {d["audio"]} + vae {d["vae"]} + rest {d["rest"]} | load {r.get("load1")}->{r.get("load1_end")} '
              f'clean {"yes" if clean else "no"} aiclk {clk(r.get("aiclk"))} seq {r.get("seq")} | frames {r.get("sha")} sound {r.get("sound_sha")}')
    if clips:
        last = clips[-1]
        for key in ("device_mem_before", "device_mem_after"):
            if (last.get("watch") or {}).get(key):
                print(f"{name:<7} memory MiB per bank ({key}, last clip): {mem(last['watch'][key])}")
        w = [r.get("watch") or {} for r in clips]
        print(f"{name:<7} new programs a clip {[x.get('programs', {}).get('new') for x in w]}, loads {[len(x.get('loads', [])) for x in w]}, "
              f"frees {[len(x.get('frees', [])) for x in w]}, trace releases {[len(x.get('trace_releases', [])) for x in w]}")
a = {(r["tag"], r["seed"]): r for r in sets[FIRST]}
b = {(r["tag"], r["seed"]): r for r in sets["serving"]}
for key in a:
    if key in b:
        x, y = a[key], b[key]
        dx, dy = split(x), split(y)
        eq = lambda f: "missing" if not (x.get(f) and y.get(f)) else "equal" if x[f] == y[f] else "DIFFER"
        print(f'PAIR {key[0]:<8} serving - {FIRST}: clip {y["wall_s"] - x["wall_s"]:+.2f} s, pre1 {dy["pre1"] - dx["pre1"]:+.2f}, forwards '
              f'{dy["fwd"] - dx["fwd"]:+.2f}, vae {dy["vae"] - dx["vae"]:+.2f}; frames {eq("sha")}, sound {eq("sound_sha")}')
