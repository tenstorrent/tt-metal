#!/bin/bash
# seqd1442.sh: arm Ls3 of task #1442 (coordinator's order of 16:55 PST 12-07): ONE blx04 job (chain cS3, label Ls3 =
# L3's load with only MINIMAX_H3_SDPA_MM_FIDELITY=hifi2, L3's plan and noise, 600 s preemptable; a second job only as
# the resume after a preempt), then its rows and looks (postd1442.sh, l3rule1442.sh with ARM3=Ls3), the check that
# its start noise is L3's, and the folder size. The lossless frames are deleted by postd1442.sh once the rows exist.
# Exit: the chain's code (99 = device fault, nothing more submitted); 31 when rows are missing after a clean chain.
#   ttp detach seqd1442 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1442/seqd1442.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1442; R=/home/smarton/fasth3/private/eros-adapters
DD=/home/smarton/fasth3/data/t1442; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
say() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') seqd1442: $*"; }
F3=ex4fl-10-f3-eu-s44-w,ex4fl-10-f3-eu-s44,ex4fl-10-f3-eu-s42,ex4fl-10-f3-eu-s43
rc=0
if [ "$(tail -1 $D/cS3.state 2>/dev/null | cut -f2,4,5 | tr '\t' ' ')" = "end completed 0" ] && [ "$(cat $D/cS3.done 2>/dev/null)" = 0 ]; then
    say "chain cS3 ended clean before this start: not run again"
else
    RUN1442=run1442.sh bash $D/chain1442.sh cS3 Ls3 $F3 - 2 || rc=$?
    say "chain cS3 (Ls3) ended rc $rc"
fi
[ $rc != 99 ] || { echo 99 > $D/seqd1442.done; exit 99; }
ARM3=Ls3 bash $D/postd1442.sh > $D/postd-Ls3.log 2>&1; say "postd1442.sh ended $?"
ARM3=Ls3 bash $D/l3rule1442.sh > $D/rule-Ls3.log 2>&1; say "l3rule1442.sh ended $?"
"$PY" -I - > $R/NOISE-Ls3.txt 2>&1 <<'PYEOF'
import json
d = "/home/smarton/fasth3/data/t1442/out"
for s in (44, 42, 43):
    try:
        a = json.load(open(f"{d}/L3/L3-ex4fl-10-f3-eu-s{s}.json")); b = json.load(open(f"{d}/Ls3/Ls3-ex4fl-10-f3-eu-s{s}.json"))
    except OSError as e:
        print(f"seed {s}: no record ({e})"); continue
    same = a["noise_sha256"] == b["noise_sha256"] and a["video_sigmas"] == b["video_sigmas"] and a["prompt_sha256"] == b["prompt_sha256"]
    print(f"seed {s}: start noise, prompt and sigmas of Ls3 {'the same as' if same else 'DIFFER from'} L3's (video noise sha256 {b['noise_sha256'][0]['video'][:12]}, sigmas {b['video_sigmas']})")
PYEOF
cat $R/NOISE-Ls3.txt
ls $DD/out/Ls3/*.yuv 2>/dev/null | sed 's/^/lossless frames left: /'
timeout 120 du -sh $DD 2>/dev/null
[ $rc != 0 ] || [ -s $R/ROWS-Ls3-rule.txt ] && [ -s $R/ROWS-Ls3.txt ] || { [ $rc != 0 ] || rc=31; }
echo $rc > $D/seqd1442.done
say "done rc $rc"
exit $rc
