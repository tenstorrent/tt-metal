#!/bin/bash
# t1725 chain for yyz2-d30u08 (coordinator updates 23:22 and 23:36 PST 12-12): the cut 4 pair (both arms and the twin
# without sound in one hold), the device case, the served-order pair. Each job is its own hold of the box's lock
# (send1725.sh), the lock is free between jobs. Markers in $L: pair.ok case.ok case.fail srv.ok DONE FAIL.
# Started again after a stop it skips the steps that are done. Nothing is pushed from here.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1725; X=$W/tt-project/t1725
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1725; L=${T1725_L:-/home/smarton/fasth3/data/t1725/box}; SFX=${T1725_SFX:-}
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; BASE=${T1725_BASE:-a03c58046a92}; HEAD=${T1725_HEAD:-b45bf20e1e63}; BK=a29b7b89691c
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; T0=$(date +%s); LASTTAG=
cd /home/smarton/fasth3/tt-metal || exit 2
mkdir -p $L/jobs
say() { echo "chainbox1725 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
note() { ttp note "$1" > /dev/null 2>&1 || say "a note was not sent"; }
fail() {
  say "FAIL $1: $2"; echo "$1: $2" > $L/FAIL
  note "t1725 chain on yyz2-d30u08 stopped at $1: $2. Nothing pushed. The fallback is blx04's turn, started by the task's next run."
  exit 0
}
quad() {  # after a hung job, a failed device open or a chip that does not read: one urgent note, no reset by us
  [ -e $L/QUADNOTE ] && return 0
  ttp note --to Quad --urgent "FastH3 task 1725 on yyz2-d30u08: $1. We stopped our jobs there, did no reset and take our fallback box. [Authored by AI]" > $L/QUADNOTE 2>&1
}
step() {  # step <what> <budget> <runner args>: sends until the step is done; the tag of the last send is in LASTTAG
  local what=$1 n=0 rc extra=
  shift
  while :; do
    n=$((n + 1)); [ $n -le 6 ] || return 7
    if [ $n -ge 3 ] && [ $what != case ]; then extra=keepdone; fi
    LASTTAG=$what$n-$(TZ=America/Los_Angeles date +%H%M%S)
    bash $X/send1725.sh $LASTTAG "$@" $extra > $L/jobs/send-$LASTTAG.out 2>&1; rc=$?
    say "$what try $n ($LASTTAG): rc $rc: $(tail -n 1 $L/jobs/send-$LASTTAG.out | cut -c1-200)"
    case $rc in
      0) return 0 ;;
      7) ;;
      75) n=$((n - 1)); [ $(($(date +%s) - T0)) -lt 10800 ] || return 75; sleep 60 ;;
      *) return $rc ;;
    esac
  done
}
after() {  # after <what> <rc>: what a step that did not end with 0 means
  local what=$1 rc=$2 log=$L/jobs/$LASTTAG.log e d
  e=$(grep -a -m1 -E 'error|Error|FAILED|Traceback|refus' $log 2> /dev/null | cut -c1-220)
  case $rc in
    253) quad "our job $LASTTAG did not end within its body of at most 570 s plus 90 s and its runner is still alive (pid in $Q/jobs/run-$LASTTAG.pid)"
         fail $what "job $LASTTAG hung (rc 253); Quad told, no reset by us" ;;
    4) quad "our job $LASTTAG found fewer than 32 chips in /dev/tenstorrent and opened nothing"; fail $what "fewer than 32 chips (rc 4); Quad told" ;;
    75) fail $what "the box stayed busy for 3 h (rc 75)" ;;
  esac
  d=$(grep -aiE 'failed to open|cannot open /dev/tenstorrent|Timeout waiting for (ARC|arc|Ethernet)|Device hang' $log 2> /dev/null | head -n 1 | cut -c1-200)
  [ -n "$d" ] && quad "our job $LASTTAG failed at the device: $d"
  fail $what "rc $rc; first error line: ${e:-none}; last lines in $log"
}
fetch() {  # fetch <what> <arm...>: the rows, the reference rows and the job log of each arm
  local a
  for a in "${@:2}"; do
    mkdir -p $L/$1/$a
    timeout 200 rsync -rc --bwlimit=4000 -e "$S" --include=results.jsonl --include=run.log --include=rows.txt --include=rows/ \
      --include='rows/*.pt' --exclude='*' $BOX:$Q/out/$1$SFX-$a/ $L/$1/$a/ || return 1
  done
}
twin() {
  $PY -I - $L/pair/base/results.jsonl /home/smarton/fasth3/data/t1722/out/pair1/base/results.jsonl $L/t1709-cuta.jsonl <<'PY'
import json, sys
def rows(p):
    d = {}
    try:
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("name") and r.get("frames_sha256"):
                d.setdefault(r["name"], r)
    except OSError:
        pass
    return d
me, a, b = (rows(p) for p in sys.argv[1:4])
def eq(x, y, n):
    if n not in x or n not in y:
        return None
    return all(x[n].get(k) == y[n].get(k) for k in ("frames_sha256", "audio_sha256"))
t1, t2 = eq(me, a, "wa65-s42"), eq(me, b, "a5-s42")
w = {True: "equal by bytes, picture and sound", False: "DIFFERS", None: "not there"}
print(f"first clip wa65-s42 against the project host's wa65-s42 (job 687, same models tree, same build): {w[t1]}; "
      f"a5-s42 against task 1709's a5-s42 on this box (21:04 PST job, tree 731af3ffe2de): {w[t2]}")
ok = bool(t1) or bool(t2)  # the rows count when at least one clip is its twin by picture and sound; the line above names both
if not (t1 and t2):
    for n, o in (("wa65-s42", a), ("a5-s42", b)):
        for k in ("frames_sha256", "audio_sha256"):
            print(n, k, "ours", str(me.get(n, {}).get(k))[:16], "twin", str(o.get(n, {}).get(k))[:16])
sys.exit(0 if ok else 1)
PY
}
rows() {  # rows <what>: the table and the pass lines, as one note
  local F=$L/$1/rows1725-head.md lb lh k
  ROWS_BOX="yyz2-d30u08, build-$BK" $CPU $PY $X/rows1725.py $L/$1 base head > $L/$1/rows.out 2>&1 || { say "rows1725.py failed: $(tail -n 2 $L/$1/rows.out | tr '\n' ' ' | cut -c1-200)"; return 1; }
  k=$(grep -ah 'kernel-cache files written\|DRAM fallback or rung lines' $L/jobs/$1*.log 2> /dev/null | sed 's/^job1725 [^:]*:[0-9:]* PST: //; s/ (0 = no kernel build in the timed clips)//' | tr '\n' ';' | cut -c1-400)
  note "ROWS cut 4 $1 on yyz2-d30u08 ($2; base tree-$BASE = ltx-rt tip, head tree-$HEAD, both on build-$BK, ${KEEPTXT:-keep_audio_encoder on in both arms so ref_encode:audio is the encoder forward}; $(cat $L/pair/twin.txt 2> /dev/null | head -n 1)). $(grep -E 'PASS|MISS|^- bytes' $F | tr '\n' ' ' | cut -c1-900) Job lines: $k Table: $(grep -v '^|---' $F | grep '^|' | tr '\n' ' ' | cut -c1-1500) File: $F"
}
[ -e $L/DONE ] && { say "done already"; exit 0; }
rm -f $L/FAIL
if [ ! -e $L/pair.ok ]; then
  [ -e $L/QUADREPLY ] || ttp note --reply 266f2784e7e61db4 'FastH3 task 1725 on yyz2-d30u08 from now: the audio ref cut 4 pair (two arms in one job, about 6 min), one device test (about 3 min) and the served-order pair (about 5 min), each job under the box lock, at most 570 s, lock free between jobs; no reset by us. [Authored by AI]' > $L/QUADREPLY 2>&1
  step pair 570 pair$SFX $BASE $HEAD || after pair $?
  fetch pair base head || fail pair "the rows could not be copied back from the box"
  if twin > $L/pair/twin.txt 2>&1; then
    rows pair "new 5 s and 8 s soundtrack, the 5 s one again, the twin without sound, seed 42, an untimed warm-up clip per arm" || fail pair "rows1725.py failed, see $L/pair/rows.out"
    touch $L/pair.ok
  else
    rows pair "THE ROWS DO NOT COUNT, the first clip is not its twin"
    fail pair "twin check: $(tr '\n' ' ' < $L/pair/twin.txt | cut -c1-500)"
  fi
  ttp obligation progress o671 "cut 4 pair on yyz2-d30u08, head $HEAD against the tip: $(grep -E 'PASS|MISS|^- bytes' $L/pair/rows1725-head.md | tr '\n' ' ' | cut -c1-600)" > /dev/null 2>&1
fi
if [ ! -e $L/case.ok ] && [ ! -e $L/case.fail ]; then
  if step case 420 case$SFX $HEAD; then
    fetch case head; touch $L/case.ok
    note "ROWS cut 4 device case on yyz2-d30u08 (test_audio_minimax_h3.py -k as_the_pipeline_builds_it, tree-$HEAD, build-$BK): $(tr '\n' ' ' < $L/case/head/rows.txt | cut -c1-500)"
  else
    rc=$?; echo "rc $rc, log $L/jobs/$LASTTAG.log" > $L/case.fail
    case $rc in 253|4) after case $rc ;; esac
    note "t1725 device case on yyz2-d30u08 did not pass (rc $rc): $(grep -a -m1 -E 'error|Error|FAILED|Traceback' $L/jobs/$LASTTAG.log | cut -c1-220); the chain goes on with the served-order pair. Log $L/jobs/$LASTTAG.log"
  fi
fi
if [ ! -e $L/srv.ok ]; then
  step srv 570 srv$SFX $BASE $HEAD || after srv $?
  fetch srv base head || fail srv "the rows could not be copied back from the box"
  rows srv "served order: a warm-up clip without sound, then the first new 8 s soundtrack, then the twin without sound; LTX_TRACED=1, MINIMAX_H3_DYNAMIC_LENGTH=0" || fail srv "rows1725.py failed, see $L/srv/rows.out"
  touch $L/srv.ok
fi
{ echo "pair: $(grep -E 'PASS|MISS|^- bytes' $L/pair/rows1725-head.md | tr '\n' ' ')"; echo "case: $(cat $L/case/head/rows.txt $L/case.fail 2> /dev/null | tr '\n' ' ')"
  echo "srv: $(grep -E 'PASS|MISS|^- bytes' $L/srv/rows1725-head.md | tr '\n' ' ')"; } > $L/DONE.new
mv $L/DONE.new $L/DONE
ttp obligation progress o671 "cut 4 on yyz2-d30u08, head $HEAD against the tip, all three jobs in: $(cut -c1-700 $L/DONE | tr '\n' ' ')" > /dev/null 2>&1
say "DONE"
