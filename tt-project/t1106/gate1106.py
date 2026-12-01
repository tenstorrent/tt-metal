"""t1106: the job's record read by RULE.txt's question 1, each first-pass size by itself (gate1104's check, unloosened).
Usage: gate1106.py <label> [<head>]. Prints one line a size, `GATE pass|fail` and the `rows-parity:` note's line. Exit 0 only when both new heights pass,
32x56 still passes and the default request's bytes are task 1102's. Label land (the landing head) also wants every
upscale bit-equal to job 990's and to itself after the requests, and the requests under the audio trace (the learned
one's bytes as job 990's, the default one's as task 1102's); it prints a `LAND` line with them."""
import json
import sys

label = sys.argv[1]
rows = [json.loads(x) for x in open(f"/home/smarton/fasth3/data/t1106/{label}/results.jsonl") if x.strip()]
job = rows[-1]["job"]  # a retried job's rows replace the first job's
rows = [r for r in rows if r["job"] == job]
probe = {(r["probe"], r.get("size"), r.get("case")): r for r in rows if "probe" in r}
clip = {r["name"]: r for r in rows if "name" in r}
verdict = {}
for size in ("30x40", "26x46", "32x56"):
    why = []
    for case in ("c4-s42", "ca-s6"):
        r = probe.get(("whole net, before any request", size, case), {})
        if not (r.get("ok") and r.get("resize") == "device" and r["host_unchunked"]["pcc"] >= 0.99):
            why.append(f"whole net {case}: {json.dumps(r)[:300]}")
    r = probe.get(("whole net, after the requests", size, "c4-s42"), {})
    if not (r.get("ok") and r.get("vs_before_any_request_max_abs", 1) < 1e-3):
        why.append(f"after the requests: {json.dumps(r)[:300]}")
    if label == "land":
        same = [probe.get(("whole net, before any request", size, c), {}).get("vs_job_990_max_abs") for c in ("c4-s42", "ca-s6")]
        if same != [0.0, 0.0] or r.get("vs_before_any_request_max_abs") != 0.0:
            why.append(f"not bit-equal: against job 990 {same}, after the requests {r.get('vs_before_any_request_max_abs')}")
    verdict[size] = why
    print(f"SIZE {size} " + ("pass" if not why else "fail: " + " | ".join(why)))
why = [s for s, w in verdict.items() if w]
for name in ("2pl-1024-fl-c4-s42", "2pl-1024-fl-ca-s6") if label == "rows" else ():
    if not clip.get(name, {}).get("kept"):
        why.append(f"no clip {name}")
if not clip.get("d4-fl-c4-s42", {}).get("bytes_as_task_1102"):
    why.append(f"d4-fl-c4-s42: bytes not task 1102's ({clip.get('d4-fl-c4-s42', {}).get('crc32')})")
LAND = {"2pl-1024-fl-c4-s42": "bytes_as_job_990", "2plt-1024-fl-c4-s42": "bytes_as_job_990",
        "2plt2-1024-fl-c4-s42": "bytes_as_job_990", "d4t-fl-c4-s42": "bytes_as_task_1102"}
for name, key in LAND.items() if label == "land" else ():
    r = clip.get(name, {})
    if not (r.get("kept") and r.get(key) and r.get("trace_audio") == ("traced" in r.get("mode", "-")) == ("t" in name.split("-")[0][2:])):
        why.append(f"{name}: kept {r.get('kept')}, {key} {r.get(key)} ({r.get('crc32')}), trace_audio {r.get('trace_audio')}")
if label == "land":
    c = lambda n, k: clip.get(n, {}).get(k)
    print("LAND learned request at 1024x768, bytes as job 990's: audio untraced " + str(c("2pl-1024-fl-c4-s42", "bytes_as_job_990"))
          + f", traced capture {c('2plt-1024-fl-c4-s42', 'bytes_as_job_990')} ({c('2plt-1024-fl-c4-s42', 'render_s')} s), traced replay "
          + f"{c('2plt2-1024-fl-c4-s42', 'bytes_as_job_990')} ({c('2plt2-1024-fl-c4-s42', 'render_s')} s, upscale {c('2plt2-1024-fl-c4-s42', 'upscale_s')} s, "
          + f"audio against untraced {c('2plt2-1024-fl-c4-s42', 'audio_vs_untraced')}); default request bytes as task 1102's: untraced "
          + f"{c('d4-fl-c4-s42', 'bytes_as_task_1102')}, traced {c('d4t-fl-c4-s42', 'bytes_as_task_1102')}; host-swapped alley clip kept "
          + f"{c('2ph-1024-fl-ca-s6', 'kept')}, its first pass against job 990's max abs {c('2ph-1024-fl-ca-s6', 'first_pass_vs_job_990_max_abs')}")
print(f"GATE job {job} " + ("pass" if not why else "fail: " + " | ".join(why)))
# the one line of the `rows-parity:` note: each size's verdict, PCC and largest error against the host's unchunked
# upscale (hedgehog/alley), the net's time a clip called alone (steady calls) and inside a request
REQUESTS = {"30x40": ("2pl-1024-fl-c4-s42", "2pl-1024-fl-ca-s6", "2plr-1024-fl-c4-s42", "2plt-1024-fl-c4-s42", "2plt2-1024-fl-c4-s42"), "32x56": ("2pl-fl-c4-s42",)}
parts = []
for size, target in (("30x40", "48x64"), ("26x46", "48x84"), ("32x56", "48x84")):
    a = [probe.get(("whole net, before any request", size, c), {}) for c in ("c4-s42", "ca-s6")]
    text = f"{size} to {target} {'pass' if not verdict[size] else 'FAIL'}"
    if all("host_unchunked" in r for r in a):
        alone = sorted(t for r in a for t in r["call_s"])
        text += (f": PCC {a[0]['host_unchunked']['pcc']}/{a[1]['host_unchunked']['pcc']}, largest error "
                 f"{a[0]['host_unchunked']['max_abs']}/{a[1]['host_unchunked']['max_abs']} (hedgehog/alley), "
                 f"{alone[0]}-{alone[-1]} s a clip called alone")
        req = sorted(t for n in REQUESTS.get(size, ()) for t in clip.get(n, {}).get("upscale_s", []))
        text += f", {req[0]}-{req[-1]} s inside a request" if req else ", no request of this size ran"
    parts.append(text)
new_ok = [s for s in ("30x40", "26x46") if not verdict[s]]
word = "pass" if len(new_ok) == 2 and not verdict["32x56"] else "fail" if not new_ok else f"pass for {new_ok[0]} only"
head = sys.argv[2] if len(sys.argv) > 2 else "?"
print(f"NOTE rows-parity: {word}, head {head}, blx04 job {job}, device upscaler against the host upscaler. " + "; ".join(parts)
      + f". Default request bytes as task #1102's: {bool(clip.get('d4-fl-c4-s42', {}).get('bytes_as_task_1102'))}.")
sys.exit(1 if why else 0)
