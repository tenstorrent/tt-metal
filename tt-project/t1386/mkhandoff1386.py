"""mkhandoff1386.py <step-1b paragraph file> <follow-up spec file> [<run dir> <pending-motion text>]   (task #1386)
Rewrites handoff-onpass.json, the template onpass1386.sh fills ({MOTION}, {NOTES}), with the step 1b paragraph and
the one continue follow-up; with a run dir it also writes the waiting hand-off result.json there."""
import json, os, re, sys
D = "/home/smarton/fasth3/tt-metal/tt-project/t1386"; OLD = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/4983"
B = "/home/smarton/fasth3/private/blur-textonly"
h = json.load(open(f"{D}/handoff-onpass.json"))
p1b = open(sys.argv[1]).read().strip(); fu = open(sys.argv[2]).read().strip()
msg, n = re.subn(r"(Left for the follow-up|Step 1b).*?(?=Files: )", lambda m: p1b + "\n", h["message"], count=1, flags=re.S)
assert n == 1 and "{MOTION}" in msg and "{NOTES}" in msg
h["message"] = msg
h["summary"] = ("Served Mystic pair (v1tm025, 8 small + 3 full LCM, hedgehog ex4, seeds 42 / 43 / 44, same noise), tree request "
                "against text-only prompt: background kept lowest 0.16 / 0.24 / 0.20 against 0.54 / 0.60 / 0.29, fur flicker 5.02 "
                "against 1.86, head fur at frame 120 2.02 against 1.65, 14.78 against 14.59 s a clip; by the rule written first the "
                "kept and fur lines miss, flicker, time and sound hold. Motion: {MOTION} {NOTES} " + p1b +
                " Budget: stopped at the $30 stop (the harness's $15.56 before run 4998 plus that run's meter).")
h["followups"] = [{"title": "continue: step 1c (seed 44's sign swap on served Mystic text-only) and the motion rows of step 1b of task #1386", "spec": fu}]
for a in (f"{B}/mystic-fullfile/TABLE.txt", f"{D}/post1386b.sh", f"{D}/table1386b.py", f"{D}/mkhandoff1386.py", f"{D}/NOTES.md"):
    if a not in h["artifacts"]:
        h["artifacts"].append(a)
h["metrics"].update({"step1b_blx04_job": "175, ended 0, six clips", "step1b_clip_records": "6 of 6",
                     "step1b_kept_min_tree_s42_s43_s44": "0.845 / 0.832 / 0.851", "step1b_kept_min_textonly_s42_s43_s44": "0.858 / 0.848 / 0.861"})
json.dump(h, open(f"{D}/handoff-onpass.json.tmp", "w"), indent=1); os.replace(f"{D}/handoff-onpass.json.tmp", f"{D}/handoff-onpass.json")
if len(sys.argv) > 4:
    w = dict(h); w.pop("followups")
    for k in ("message", "summary"):
        w[k] = w[k].replace("{MOTION}", sys.argv[4]).replace("{NOTES}", "The note ROWS mystic-textonly is out; ROWS mystic-motion and the reply to sulphur's note 225e7f3275c94fe1 go out from the on-pass step the moment the six scores are in.")
    w.update(status="waiting", waiting_for="the six VBench dynamic_degree scores of the served Mystic pair (detached scoring list dd1386 of run 4983, exabox Slurm)",
             retry_when=f"/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check {OLD}/dd1386.rc", retry_after_s=600,
             wake_tier="light", wait_kind="job", on_pass_cmd=f"bash {D}/onpass1386.sh",
             next_step=f"bash {D}/onpass1386.sh posts ROWS mystic-motion with the note to sulphur and writes the done hand-off (with the continue follow-up) to $TTP_RESULT")
    json.dump(w, open(sys.argv[3] + "/result.json.tmp", "w"), indent=1); os.replace(sys.argv[3] + "/result.json.tmp", sys.argv[3] + "/result.json")
    print("hand-off written:", w["status"], len(w["message"]), "chars; template followups:", len(h["followups"]))
