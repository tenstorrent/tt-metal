# mkchain.py: the edits that made chain1603.sh from the renamed copy of t1584/chain1584.sh (run once, from t1603/).
import re

p = "chain1603.sh"
s = open(p).read()
a = s.index("# chain1603.sh <commit>")
b = s.index("set -o pipefail")
head = """# chain1603.sh <commit>
# Task 1603's copy of t1584/chain1584.sh: Flash's own rung 109568 (text requests) on the four shapes that one seed
# (44, task 1584) left open, seeds 42 and 43: per shape one warm-up clip and the two mo row clips, rung on (served
# keys) and off (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load), on the shared build (run1603.sh), one model load a job:
#    on15  flashon-t1603-15   15 s 768x1344, 15 s 1536x672     off15 flashoff-t1603-15  the same
#    on14  flashon-t1603-14   14 s 1344x768, 14 s 768x1344     off14 flashoff-t1603-14  the same
# 4 jobs planned, 6 at most (a preempted job with no new clip does not count, twice at most); an arm may take 2 jobs.
# blx04 is used only while no lane box is READY (bin/fasth3-lanes.txt): before each on/off pair the chain reads the
# lanes' READY files and, when one is there, submits nothing more here (the pair is marked lane-ready in the result;
# on and off of a shape stay on one box). Same loop (chain_job, state file t1603/chain1603.state, 600 s preemptable
# jobs, one in the line at a time). It writes /home/smarton/fasth3/data/t1526/RESULT-1603.txt, last line `CHAIN1603 DONE`.
#   ttp detach chain1603 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1603/chain1603.sh 632e733c6260
"""
s = s[:a] + head + s[b:]
s = re.sub(
    r'export FASTH3_BLX04_REASON="\$\{FASTH3_BLX04_REASON:-[^\n]*\}"',
    'export FASTH3_BLX04_REASON="${FASTH3_BLX04_REASON:-task 1603 spec: only while no lane box is READY; the check decides what is named for serving tonight (read before each on/off pair: no READY file on yyz2-d30u08, yyz2-c21u08, yyz2-d26u08)}"',
    s,
)
s = s.replace(
    "# blx04 is the last resort (bin/fasth3-blx04-last-resort): why these jobs run here and not on exabox.",
    "# blx04 is the last resort (bin/fasth3-blx04-last-resort): why these jobs run here and not on a lane box.",
)
s = s.replace("CAP=${CHAIN1603_CAP:-4}", "CAP=${CHAIN1603_CAP:-6}")
a = s.index("P15=wmos")
b = s.index("# One driver:")
s = (
    s[:a]
    + """plan() { local z o=; for z in "$@"; do z=${z:+$z-}; o="$o,wmos-${z}$F-f6-t-s42,mos-${z}$F-f6-t-s42,mos-${z}$F-f6-t-s43"; done; echo "${o#,}"; }
F=n362; P15=$(plan $Z1 $Z2)
F=n345; P14=$(plan "" $Z1)
"""
    + s[b:]
)
a = s.index("SUMMARY=\n# arms <table")
lane = """# lane_ready: 0 and the alias when a lane of bin/fasth3-lanes.txt has its READY file (read only, 15 s an alias)
lane_ready() {
  local al lock dir
  while read -r al lock dir _; do
    case $al in ''|\\#*) continue ;; esac
    case $dir in /*) ;; *) continue ;; esac
    if timeout 15 ssh -n -o BatchMode=yes -o ConnectTimeout=8 "$al" "test -e $dir/READY" 2>/dev/null; then echo "$al"; return 0; fi
  done < $P/harness/bin/fasth3-lanes.txt
  return 1
}
"""
s = s[:a] + lane + s[a:]
a = s.index("MAXJOBS=2\narms 3<<EOF")
tail = """MAXJOBS=2; A=none
if LANE=$(lane_ready); then
  STOP=2; echo "$LANE" > $D/$N.lane; SUMMARY="$SUMMARY on15=lane-ready off15=lane-ready"; say "15 s pair not submitted on blx04: lane $LANE is READY"
else
arms 3<<EOF
on15 $HEAD flashon-t1603-15 $P15 Flash 15 s text mo at 768x1344 and 1536x672, seeds 42 and 43, served keys (rung 109568)
off15 $HEAD flashoff-t1603-15 $P15 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
fi
A=none
if [ $STOP != 0 ] || [ $((CAP - $(ran_all))) -lt 2 ]; then
  SUMMARY="$SUMMARY on14=not-run off14=not-run"; say "14 s arms not run: $(ran_all) of $CAP jobs used, stop=$STOP"
elif LANE=$(lane_ready); then
  STOP=2; echo "$LANE" > $D/$N.lane; SUMMARY="$SUMMARY on14=lane-ready off14=lane-ready"; say "14 s pair not submitted on blx04: lane $LANE is READY"
else
arms 3<<EOF
on14 $HEAD flashon-t1603-14 $P14 Flash 14 s text mo at 1344x768 and 768x1344, seeds 42 and 43, served keys (rung 109568)
off14 $HEAD flashoff-t1603-14 $P14 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
fi
T=$R/RESULT-1603.txt.tmp
{ echo "CHAIN1603 ($HEAD): four Flash text shapes, rung 109568 on and off, mo seeds 42 and 43"
"""
b = s.index('  echo "jobs (id, status, exit):"')
s = s[:a] + tail + s[b:]
open(p + ".tmp", "w").write(s)
