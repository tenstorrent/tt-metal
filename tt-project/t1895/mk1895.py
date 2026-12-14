#!/usr/bin/env python3
"""mk1895.py: task 1895's cohort rig, made from task 1882's kit by exact replacements (each must match as counted).

Writes box/drive1895.py, box/job1895.sh, box/r1895.sh; copies box/watch.sh and the arm's env file unchanged.
drive1895.py = drive1882.py with the scene list of the clip token widened (ex1..ex6 of serving's matrix and two free
names xa, xb for held-out pictures from elsewhere; a scene name must not start with w, h or l) and one mark line.
job1895.sh = job1882.sh with the kit folder t1895, the driver and cases file of this task, and the start and last
picture taken per scene from t1895/frames/<scene>-first.png and -last.png (one scene per job).
Run: python3 -I tt-project/t1895/mk1895.py (from the project root). Prints the sha256 of what it wrote.
"""
import hashlib
import os
import shutil

R = "tt-project"
S, D = f"{R}/t1882/box", f"{R}/t1895/box"


def sub(text, old, new, count):
    assert text.count(old) == count, (old[:60], text.count(old), count)
    return text.replace(old, new)


d = open(f"{S}/drive1882.py").read()
d = sub(d, "(ex4|mo|sc1|st1|st2|st3)s-n(", "(ex1|ex2|ex3|ex4|ex5|ex6|xa|xb|mo|sc1|st1|st2|st3)s-n(", 1)
mark = "# READY1882  drive1882.py (task 1882): drive1847.py plus the blocks marked `task 1882`\n"
d = sub(d, mark, mark + "# READY1895  drive1895.py (task 1895): drive1882.py with the scene list of the clip token widened (ex1..ex6, xa, xb)\n", 1)
open(f"{D}/drive1895.py", "w").write(d)

j = open(f"{S}/job1882.sh").read()
j = sub(j, "P=$T/t1882; O=$P/out", "P=$T/t1895; O=$P/out", 1)
j = sub(j, "[ -s $T/t1882/tasks/$MORE ] && { Q=$T/t1882;", "[ -s $T/t1895/tasks/$MORE ] && { Q=$T/t1895;", 1)
j = sub(j, "t1882/drive1882.py t1882/cases1882.json", "t1895/drive1895.py t1895/cases1895.json", 1)
j = sub(j, "grep -q '# READY1882' $P/drive1882.py", "grep -q '# READY1882' $P/drive1895.py && grep -q '# READY1895' $P/drive1895.py", 1)
j = sub(j, "$P/drive1882.py", "$P/drive1895.py", 4)
j = sub(j, "the driver copy drive1882.py is not whole", "the driver copy drive1895.py is not whole", 1)
old = 'grep -q "\\"$s\\":" $P/cases1882.json ||'
j = sub(j, old, 'grep -q "\\"$s\\":" $P/cases1895.json ||', 1)
old = "# the env file: only the lines named at the top;"
new = (
    "# job1895: one scene per job (the driver takes one picture pair per process); its pictures are this task's\n"
    'SC=; for k in ${PLAN//,/ }; do s=${k#w}; s=${s#[hl]}; s=${s%%s-n*}; [ -n "$SC" ] || SC=$s; [ "$s" = "$SC" ] || { job_say "job1895: one scene per job, the plan has $SC and $s; nothing opened"; exit 3; }; done\n'
    '[ -s $P/frames/$SC-first.png ] && [ -s $P/frames/$SC-last.png ] || { job_say "job1895: no pictures of scene $SC under $P/frames; nothing opened"; exit 3; }\n'
)
j = sub(j, old, new + old, 1)
j = sub(j, "T1205_CASES=$P/cases1882.json T1205_FRAME=$T/in/frames/ex4-first.png", "T1205_CASES=$P/cases1895.json T1205_FRAME=$P/frames/$SC-first.png", 1)
j = sub(j, "T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN", "T1205_END=$P/frames/$SC-last.png T1205_PLAN=$PLAN", 1)
j = sub(j, "# job1882.sh (task 1882; mark `job1882`)", "# job1895.sh (task 1895: job1882.sh with the kit folder t1895, drive1895.py, cases1895.json and per-scene pictures,\n# see tt-project/t1895/mk1895.py). Below, the text of job1882.sh (task 1882; mark `job1882`)", 1)
open(f"{D}/job1895.sh", "w").write(j)

r = open(f"{S}/r1882.sh").read()
r = sub(r, "K=$T/t1882", "K=$T/t1895", 1)
r = sub(r, "$K/job1882.sh flash", "$K/job1895.sh flash", 1)
r = sub(r, "r1882: $left s left", "r1895: $left s left", 1)
old = "CH=$!\n"
new = (
    "CH=$!\n"
    "# task 1895: what this job ran with (files of the kit, pictures, cases, the arm's keys) and what it loaded\n"
    "sha256sum $K/drive1895.py $K/job1895.sh $K/r1895.sh $K/cases1895.json $K/frames/*.png $K/tasks/*.env $T/t1847/tree-bd5ff4ccf50e/COMMIT > $K/jobs/$name.ident 2>&1\n"
    'bash $K/libs1895.sh $CH $K/jobs/$name/flash.log "T1205 clip $LABEL-$GATE:" $K/jobs/$name.libs &\n'
    "LP=$!\n"
)
r = sub(r, old, new, 1)
r = sub(r, "wait $WP 2> /dev/null\n", "wait $WP 2> /dev/null\nwait $LP 2> /dev/null\n", 1)
r = sub(r, "# r1882.sh <job name>", "# r1895.sh (task 1895: r1882.sh with the kit folder t1895, plus the .ident and .libs records; no quiet option:\n# quality jobs, their seconds are not clean). Below, the text of r1882.sh <job name>", 1)
open(f"{D}/r1895.sh", "w").write(r)

shutil.copyfile(f"{S}/watch.sh", f"{D}/watch.sh")
env = "nvsched-bd5ff4ccf50e-a29b7b89691c.env"
os.makedirs(f"{D}/tasks", exist_ok=True)
shutil.copyfile(f"{S}/tasks/{env}", f"{D}/tasks/{env}")
for f in ("drive1895.py", "job1895.sh", "r1895.sh", "watch.sh", f"tasks/{env}"):
    print(hashlib.sha256(open(f"{D}/{f}", "rb").read()).hexdigest(), f)
