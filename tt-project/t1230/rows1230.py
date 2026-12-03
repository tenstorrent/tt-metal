"""rows1230.py <label> <records dir> <method.json> <safe.jsonl> <rows.txt> <notify.txt>: the rows of one blx04 job, CPU only.
Reads the driver's records (<name>.json), method.py's numbers of the served exports and safe1230.py's lines, and writes
the full rows (rows.txt) and the short text for the notify (notify.txt). Numbers only: no verdict word is written here."""
import glob
import json
import os
import re
import statistics
import sys

label, rec_dir, method_json, safe_jsonl, rows_txt, notify_txt = sys.argv[1:7]
MODEL = {"v1t": "ErosMax", "v1tm025": "Mystic", "v1tref": "ErosMax"}[label]
KIND = {"s": "start picture", "fl": "first+last", "r": "reference"}
ORDER = {"s": 0, "fl": 1, "r": 2}
recs = {}
for p in glob.glob(os.path.join(rec_dir, "*.json")):
    r = json.load(open(p))
    recs[r["name"]] = r
method = {m["clip"][:-4]: m for m in json.load(open(method_json))} if os.path.exists(method_json) else {}
safe = {}
if os.path.exists(safe_jsonl):
    for line in open(safe_jsonl):
        s = json.loads(line)
        safe[s["clip"][:-4]] = s


def key(name):
    k, f, arm = re.search(r"ex4(s|fl|r)-10-f(\d)-(eu|lcm)-s", name).groups()
    return ORDER[k], -int(f), arm != "eu", k, int(f), arm


names = sorted(recs, key=key)
full, short = [], []
errors = sorted(os.path.basename(p) for p in glob.glob(os.path.join(rec_dir, "*.error")))
full.append(f"{MODEL} ({label}), hedgehog case ex4, seed 44, 10 s (243 frames), 1344x768, blx04, ltx-rt 51a4e808fa4c, load switches as serving 875cd5289.")
full.append("Every row: frame 0 as rendered, no serving pin; measured on the served export (x264 veryfast crf 17, no sharpen) of the lossless frames;")
full.append("luma offset = whole-frame mean luma minus the picture's (grey levels); gain = slope on still pixels; detail = Laplacian variance as a share of the picture's.")
full.append("arm | luma offset f0 f8 f24 f120 | gain f0 f8 f24 f120 | detail f0 f8 f24 f120 | flicker still; sign text; leaves")
for n in names:
    _, _, _, k, f, arm = key(n)
    m = method.get(n)
    title = f"{MODEL} {f} {KIND[k]}, {'Euler' if arm == 'eu' else 'LCM'}"
    if not m:
        full.append(f"{title} | not measured")
        continue
    fr = [x for x in ("0", "8", "24", "120") if x in m["luma"]]
    lum = " ".join("%+.1f" % m["luma"][x]["mean"] for x in fr)
    gain = " ".join("%.2f" % m["luma"][x]["a"] for x in fr)
    det = " ".join("%.2f" % m["sharp"][x] for x in fr)
    full.append(f"{title} | {lum} | {gain} | {det} | {m['static_still']:.2f}; {m['static_text']:.2f}; {m['static_leaves']:.2f}")
    short.append(f"{title} | {lum} | {det} | {m['static_still']:.2f}")
full.append("")
full.append("Checks and times (from the same job's records):")
pairs = {}
for n in names:
    pairs.setdefault(key(n)[3:5], {})[key(n)[5]] = n
for (k, f), p in sorted(pairs.items(), key=lambda x: (ORDER[x[0][0]], -x[0][1])):
    if "eu" in p and "lcm" in p:
        a, b = recs[p["eu"]].get("noise_sha256"), recs[p["lcm"]].get("noise_sha256")
        same = "the same" if a == b and a else "NOT the same"
        line = f"{MODEL} {f} {KIND[k]}: start noise {same} ({(a or [{}])[0].get('video', '?')} / {(b or [{}])[0].get('video', '?')})"
        me, ml = method.get(p["eu"]), method.get(p["lcm"])
        if me and ml and me["static_still"]:
            line += f"; flicker LCM / Euler {ml['static_still'] / me['static_still']:.2f}x"
        full.append(line)
        if a != b or not a:
            short.append(f"{MODEL} {f} {KIND[k]}: start noise NOT the same, the pair does not count")
    else:
        full.append(f"{MODEL} {f} {KIND[k]}: only {' '.join(sorted(p))} kept, no pair")
        short.append(f"{MODEL} {f} {KIND[k]}: only {' '.join(sorted(p))} kept, no pair")
ran = []
log = os.path.join(rec_dir, "renders.jsonl")
if os.path.exists(log):
    for line in open(log):
        x = json.loads(line)
        if x.get("name") in recs and "error" not in x and x["name"] not in ran:
            ran.append(x["name"])
            recs[x["name"]]["job"] = x.get("job")
ran += [n for n in names if n not in ran]
full.append("clips in the order they ran (the first of a job carries the warm-up):")
for n in ran:
    r = recs[n]
    st = r.get("step_s") or []
    steady = statistics.median(st[1:]) if len(st) > 1 else float("nan")
    _, _, _, k, f, arm = key(n)
    full.append(f"{MODEL} {f} {KIND[k]} {'Euler' if arm == 'eu' else 'LCM'}: render {r.get('render_s')} s, to the first step {r.get('to_denoise_s')} s, "
                f"steps {st}, steady step (median without the first) {steady:.3f} s, trace captures {len(r.get('trace_captures') or [])}, "
                f"job {r.get('job')}, program cache misses {r.get('program_cache_misses')}, sampler log {r.get('sampler_log')}, warnings {r.get('warnings')}")
for n in names:
    s = safe.get(n)
    if not s:
        continue
    _, _, _, k, f, arm = key(n)
    line = (f"{MODEL} {f} {KIND[k]} {'Euler' if arm == 'eu' else 'LCM'}: frame 0 against the picture: offset {s['first']['offset']:+.1f}, detail {s['first']['detail']:.2f}, "
            f"PSNR {s['first']['psnr_y']}")
    if "last" in s:
        line += f"; last frame against last.jpg: offset {s['last']['offset']:+.1f}, detail {s['last']['detail']:.2f}, PSNR {s['last']['psnr_y']}"
    line += (f"; mean luma frame 0 {s['y0']}, lowest {s['y_min']} at frame {s['y_min_at']}, last {s['y_last']}; longest run under 0.85 x frame 0: "
             f"{s['longest_run_under_085']} frames; largest step from the neighbours' mean {s['jump_max']} at frame {s['jump_max_at']}; "
             f"frames over 3: {s['jumps_over_3'][:8]}")
    full.append(line)
    if k in ("fl", "r"):
        short.append(line)
if errors:
    full.append("error files: " + " ".join(errors))
    short.append("clips that failed: " + " ".join(e[:-6] for e in errors))
open(rows_txt, "w").write("\n".join(full) + "\n")
open(notify_txt, "w").write("\n".join(short) + "\n")
print("\n".join(full))
