#!/bin/bash
# t1015: once the chain has ended, write the hand-off from its summary. Exits 1 (wakes the task) when the chain failed.
cd /home/smarton/fasth3/tt-metal || exit 1
O=tt-project/t1015/out
[ -s $O/summary.json ] || { echo "no summary: the chain failed or refused the plan"; tail -5 "$1" 2>/dev/null; cat $O/check.json 2>/dev/null | head -c 1200; exit 1; }
python3 - $O "${TTP_RESULT:?}" <<'PY'
import json, re, sys
o, res = sys.argv[1], sys.argv[2]
s = json.load(open(o + "/summary.json"))
ch = open(o + "/change.id").read().split() or re.findall(r"#\d{3,}", open(o + "/change.txt").read())
cid = ch[-1] if ch else "see " + o + "/change.txt"
p, v = s["plan"], s["verify"]
pairs = "; ".join(f"{k} {x['paths']} paths {x['G']} G" for k, x in list(p["pairs"].items())[:10])
summary = (f"/home/smarton/fasth3/data on blx04: the submit check's own number (du -sxBG) went from {s['before_check_G']} ({s['before_G']} G at {s['before_at']}) "
           f"to {s['after_check_G']} ({s['after_G']} G at {s['after_at']}); tt-project/harness/bin/fasth3-blx04-disk exits {s['disk_check_rc']}. "
           f"{v['linked_paths']} byte-identical files were replaced by hard links with task 1010's dedupe.py, unchanged, through fasth3-cpu: "
           f"{p['in_t974_t990_t1003']['paths']} paths ({p['in_t974_t990_t1003']['G']} G) planned in t974, t990 and t1003, and {p['in_folders_1010_covered']['paths']} paths "
           f"({p['in_folders_1010_covered']['G']} G) in folders task 1010 covered ({'; '.join(s['apply'])}); {v['skipped_paths']} paths skipped (open, changed or text files). Nothing was deleted. "
           f"Check after: every linked path is on the kept file's inode, {v['samples_re_read']} samples re-read with the recorded sha256, no temporary name left. "
           f"Not done: t979, because the running task 997 works in /home/smarton/fasth3/data/t979 (device jobs and scoring wrote there at 22:34 PST) and task 1007 seeds from its kernel cache; t1008 has no data folder (it used t932's, kept until 12-05). "
           f"Machine change id on blx04: {cid}. Largest pairs (copy -> kept): {pairs}. No device job, scoring, speed measurement, PR or user notify. Other jobs wrote to the folder during the run, so the before/after difference is not only the links.")
json.dump({"status": "done", "summary": summary, "outcome": "kept",
           "artifacts": ["/home/smarton/fasth3/tt-metal/tt-project/t1015/out/summary.json", "/home/smarton/fasth3/tt-metal/tt-project/t1015/run1015.py"],
           "metrics": {"data_G_before": s["before_G"], "data_G_after": s["after_G"], "check_G_before": s["before_check_G"], "check_G_after": s["after_check_G"],
                       "files_linked": v["linked_paths"], "disk_check_rc": s["disk_check_rc"], "machine_change": cid},
           "context_gaps": ["The spec named t979 and t1008 as finished folders: t979 is the working data folder of the running task 997, and t1008 has none.",
                            "dedupe.py protects t974, t979, t990, t1003 and t1008 in its own code; run1015.py loads it unchanged and sets the protected set and the task states for this run."],
           "followups": [{"title": "blx04 data folder: hard-link t979's kernel-cache copies once tasks 997 and 1007 are closed",
                          "spec": "When FastH3 tasks 997 and 1007 are done (they work in or seed from /home/smarton/fasth3/data/t979), take 979 out of the protected set in tt-project/t1015/run1015.py, add it to NEW, remove tt-project/t1015/out, and run tt-project/t1015/chain1015.sh detached (plan, plan check, apply, verify, size, blx04 change entry). Lossless hard links only; no deletes, no device job."}]},
          open(res, "w"), indent=1)
print(summary)
PY
rc=$?
[ $rc = 0 ] && ttp note "t1015: $(python3 -c "import json;s=json.load(open('$O/summary.json'));print(s['verify']['linked_paths'],'files hard-linked;',s['before_G'],'G ->',s['after_G'],'G; disk check rc',s['disk_check_rc'])")" >/dev/null 2>&1
exit $rc
