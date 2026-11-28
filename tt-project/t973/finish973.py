"""t973: print the task's last hand-off (result.json) from the landing's records.
  python3 -I finish973.py <evidence dir> <tested sha12> <what became of the data folder>"""
import glob
import json
import os
import sys

ev, head, kept = sys.argv[1:4]
proof = json.load(open(f"{ev}/proof-{head}.json"))
landed, now = open(f"{ev}/land973.sha").read().strip().split(None, 1)
s, posted = landed[:12], open(f"{ev}/land973.posted").read()
jobs = {}  # plan -> [(job id, status, end time)]
for w in (line.split() for line in open(glob.glob(f"{ev}/chain973*.results")[0]) if " job=" in line):
    jobs.setdefault(w[0].split(".")[0], []).append((w[1][4:], w[2][7:], " ".join(w[-2:])))
eros, hf = proof["eros"], proof["hyperflow"]
add = lambda m: round(sum(m["added_s"].values()))
first = lambda m, tag: next(r["wall_s"] for r in m["served"] if r["tag"] == tag)
told = "note to sulphur sent" in posted
check = os.path.join(os.path.dirname(ev), "self_check.txt")
proofjobs = f"{jobs['eros'][-1][0]} and {jobs['hyperflow'][-1][0]}"
message = (
    f"Landed: {s} is on ltx-rt since {now} 11-28 (task 973). The H3 warm-up now runs the low-res cells that are on by "
    f"default, so their first request on a fresh worker no longer compiles.\n\n"
    f"- First request per cell: before, about 25 s of compile on top of the clip. After (blx04 jobs {proofjobs} on "
    f"4703176b0eca, the head before the last review fix): 10Eros-Max 6 s {first(eros, 'eros-b7-6s-4f'):.1f} s, HyperFlow 6 s {first(hf, 'hf-6s-8f'):.1f} s "
    f"and 10 s {first(hf, 'hf-10s-8f'):.1f} s, each with 0 programs added and no trace captured. 10Eros-Max 10 s at "
    f"4 forwards stays at full resolution ({first(eros, 'eros-b7-10s-4f-off'):.1f} s, no low-res line).\n"
    f"- Cost: about {add(eros)} s more warm-up for 10Eros-Max and {add(hf)} s for HyperFlow.\n"
    f"- The converted 10Eros-Max weights are back at /home/smarton/fasth3/data/t648/dit_cache/eros since "
    f"{jobs['rebuild'][-1][2]} (blx04 job {jobs['rebuild'][-1][0]}), so the links of t772, t807, t884 and t955 work again.\n"
    f"- Serving: {'sulphur has the commit and the steps' if told else 'the note to sulphur did NOT go out'}. Its worker "
    f"runs the tree's warm-up only when started with H3_WARMUP=full; otherwise it calls "
    f"pipeline.lowres_default_requests() after its own warm requests. Until sulphur deploys the commit with one of "
    f"the two, the first request per cell still compiles.\n"
    f"- Vocoder raise (`audio CCL is not prepared`): a served worker cannot hit it. Sulphur's worker.py installs "
    f"_h3_guard_audio_trace on every build (line 998); on a length change it catches the raise and decodes without "
    f"the trace. Only a bare pipeline with warm-up off and a traced audio decode hits it, as my first proof driver "
    f"did (jobs 086 and 089).\n"
    f"- Not checked: a served prompt much longer than the warm-up prompt, a request with no references on a ref2va "
    f"worker, and the deployed sulphur release (I read its checkout).\n"
    f"- The proof jobs' data folder /home/smarton/fasth3/data/t962: {kept}.\n\n"
    f"gap: no steady clip time saved. The 10 s clip stays at 7.50 s at 4 forwards against the 3.7 s target (3.8 s "
    f"left); the open cuts are in /home/smarton/fasth3/private/gap-table/index.html."
)
follow = []
if not kept.startswith("removed"):
    follow.append({"title": "FastH3: remove /home/smarton/fasth3/data/t962 and close blx04 ledger entry 6551",
                   "spec": f"Task 973 landed {s}; its data folder was left: {kept}. Check what still names the folder, "
                           "then remove it and run `ttp machines change close 6551`. No device job."})
if not told:
    follow.append({"title": f"FastH3: tell sulphur that {s} (low-res warm-up) is on ltx-rt",
                   "spec": f"Send the text `python3 -I {os.path.dirname(ev)}/note973.py {ev}/proof-{head}.json {landed} "
                           f"'{proofjobs}'` prints with `ttp note --to sulphur`."})
print(json.dumps({
    "status": "done", "outcome": "landed", "message": message,
    "summary": f"Landed {s} on ltx-rt at {now} 11-28: H3 warmup() runs the default low-res cells of the loaded weights "
               f"(+57 -4 in 3 files). Device proof on head {head}, blx04 jobs {proofjobs}: the first served request of "
               f"each default cell added 0 programs and captured no trace; 10Eros-Max 10 s at 4 forwards logs no low-res "
               f"line. The converted 10Eros-Max weights were rebuilt at /home/smarton/fasth3/data/t648/dit_cache/eros by "
               f"job {jobs['rebuild'][-1][0]}. Posted: {'; '.join(posted.split(chr(10))).strip('; ')}. A served sulphur "
               f"worker cannot hit the vocoder raise (its _h3_guard_audio_trace catches it). Data folder t962: {kept}. "
               f"gap: no steady clip time saved (10 s clip 7.50 s at 4 forwards against 3.7 s).",
    "self_check": open(check).read().strip() if os.path.exists(check) else "",
    "metrics": {"landed": landed, "tested_head": head, "jobs": jobs, "added_warmup_s": {"eros": eros["added_s"], "hyperflow": hf["added_s"]},
                "first_request_s": {r["tag"]: r["wall_s"] for m in (eros, hf) for r in m["served"]}},
    "artifacts": [ev, f"{ev}/proof-{head}.json", f"https://github.com/tenstorrent/tt-metal/commit/{landed}"],
    "tried": [{"title": "warm-up runs the default low-res cells", "outcome": "kept", "result": f"landed {s}; first request per cell +0 programs"}],
    "followups": follow,
}, indent=1))
