#!/bin/bash
# eq1777.sh    FastH3 task 1777: line A of the 3 clips of 2 small + 2 full at equal encode (tt-project/t1712/RULE.txt line 62 and
# tt-project/t1745/RULE-add-console-1213.txt: flicker is read against TT Console LightX2V on equal encodes).
# Each arm clip's rule encode (measures/<label>/frames/enc/<clip>.mp4, the file its rows are read on) is re-encoded video
# only to the video bit rate ffprobe reads on Console's clip of the same job kind and seed: x264 veryfast, two-pass
# average bit rate, yuv420p, 4 threads (the line of tt-project/t1745/eqenc1745.sh). Then the measures of
# tt-project/t1745/eqmeas1745.sh, unchanged: start picture (kind a) first.py on the equal encode; first+last (kind e)
# first.py on the equal encode, method.py and pulse1432.py on the equal encode (eq) and on the rule encode (dl).
# The as-served twins' equal-encode figures are task 1745's (console-lines/eq35/m, same clips by bytes): not made again.
# It first waits for fin1777.sh's measure step, which makes the arm encodes. CPU only, one process at a time through
# fasth3-cpu, python -I. Writes /home/smarton/fasth3/data/stream-2p2/eq/: <clip>.mp4, m/<clip>-<eq|dl>-*, LIST.tsv, EQ.md,
# eq.log (last line EQ_END rc=<n>). A rerun skips what is there.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/stream-2p2; C=/home/smarton/fasth3/data/console-lines
F=$D/fin; EQ=$D/eq; O=$EQ/m; mkdir -p $O $EQ/tmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
ARM="em-ex4fl-10-f2r2-2p"; SEEDS="42 43 44"
say() { echo "[eq1777] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*" | tee -a $EQ/eq.log; }
label_of() { case $1 in em-ex4fl-*) echo em-b1777 ;; esac; }
kind_of() { case $1 in em-ex4fl-*) echo e ;; *) echo a ;; esac; }
cbr() { local tok=ttc-lx-ex4s-$1; ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 $C/clips/$tok-s$2/$tok-s$2.mp4 2> /dev/null; }
run() { local out=$1; shift; [ -s "$out" ] && return 0; if "$@" >> $EQ/run.out 2>&1; then mv "$out.tmp" "$out"; else say "FAILED $out"; rm -f "$out.tmp"; return 1; fi; }

t0=$(date +%s)
while [ ! -e $F/measure.done ]; do
  if tail -n 1 $F/fin.log 2> /dev/null | grep -q 'FIN_END rc=[1-9]'; then say "the finisher ended before its measure step: $(tail -n 1 $F/fin.log | cut -c1-120)"; say "EQ_END rc=75"; exit 75; fi
  [ $(( $(date +%s) - t0 )) -gt 18000 ] && { say "no measure.done after 5 h"; say "EQ_END rc=75"; exit 75; }
  sleep 60
done
say "start: the arm encodes are here"
bad=0
for c in $ARM; do for s in $SEEDS; do
  n=$c-s$s; k=$(kind_of $n); src=$D/measures/$(label_of $n)/frames/enc/$n.mp4
  [ -s $src ] || { say "no rule encode $src"; bad=1; continue; }
  if [ ! -s $EQ/$n.mp4 ]; then
    br=$(cbr $k $s); [ -n "$br" ] || { say "no Console bit rate for kind $k seed $s"; bad=1; continue; }
    pl=$EQ/tmp/$n
    $CPU ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 1 -passlogfile $pl -f null /dev/null >> $EQ/run.out 2>&1 &&
    $CPU ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 2 -passlogfile $pl $EQ/$n.tmp.mp4 >> $EQ/run.out 2>&1 &&
    mv $EQ/$n.tmp.mp4 $EQ/$n.mp4 || { say "FAILED equal encode of $n"; bad=1; continue; }
    rm -f $pl*.log $pl*.mbtree
    got=$(ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 $EQ/$n.mp4)
    echo -e "$n\t$src\t$k\t$s\t$br\t$got" >> $EQ/LIST.tsv
    say "$n: Console $br bit/s, got $got"
  fi
  [ -s $O/$n-eq-first.txt ] || { $CPU $PY -I /home/smarton/chat-run/first.py $PIC $EQ/$n.mp4 > $O/$n-eq-first.txt.tmp 2>> $EQ/run.out && mv $O/$n-eq-first.txt.tmp $O/$n-eq-first.txt || { say "FAILED first.py of $n"; bad=1; }; }
  if [ $k = e ]; then
    for v in eq dl; do
      f=$EQ/$n.mp4; [ $v = dl ] && f=$src
      run $O/$n-$v-method.json $CPU $PY -I /home/smarton/chat-run/method.py $PIC $O/$n-$v-method.json.tmp $f || bad=1
      echo "$n|x|4|$f" > $O/$n-$v.list
      run $O/$n-$v-pulse.jsonl $CPU $PY -I $P/t1438/pulse1432.py read $O/$n-$v-pulse.jsonl.tmp $O/$n-$v.list || bad=1
    done
  fi
done; done

# EQ.md: per seed the equal-encode figures of the three arms and Console's as delivered. As served: task 1745's files
# (same clips by bytes). 3 small + 2 full: task 1771's files (EQ32, default its eq/m: valid while this job's 3 + 2 clips
# equal task 1771's by frame hash, same1777.py; else EQ32 names another folder). Console: tt-project/t1745/eq1745.json, row emfl.
$PY -I - $EQ $C/eq35/m $P/t1745/eq1745.json ${EQ32:-/home/smarton/fasth3/data/stream-3p2/eq/m} > $EQ/EQ.md.tmp 2>> $EQ/run.out << 'EOF'
import json, sys
eq, m35, cj, m32 = sys.argv[1:5]
def meth(p):
    try: j = json.load(open(p)); return j[0]["static_text"], j[0]["static_leaves"]
    except Exception: return None, None
def pulse(p, name):
    try:
        for l in open(p):
            r = json.loads(l)
            if r.get("name") == name: return abs(r["still"]["amp"])
    except Exception: pass
    return None
def fig(d, n):
    return meth(f"{d}/{n}-eq-method.json") + (pulse(f"{d}/{n}-eq-pulse.jsonl", n),)
x = lambda v: "-" if v is None else f"{v:.3f}"
con = json.load(open(cj))["emfl"]["lines"]
cseed = {44: 0, 42: 1, 43: 2}   # eq1745.json lists seeds 44, 42, 43
ck = lambda key, s: con[key]["Console delivered"][cseed[s]]
arms = [("one pass 4 as served", m35, "em-ex4fl-10-f4-eu"), ("3 small + 2 full", m32, "em-ex4fl-10-f3r2-2p"), ("2 small + 2 full", f"{eq}/m", "em-ex4fl-10-f2r2-2p")]
print("# Task 1777: ErosMax first+last stream clip, flicker and pulse at equal encode\n")
print("Our clip re-encoded to the video bit rate of TT Console's LightX2V clip of the same job kind and seed (message id 5185's rule,")
print("tt-project/t1745/RULE-add-console-1213.txt); Console as delivered. method.py static_text and static_leaves, pulse1432.py still amp.")
print("The model card's own recipe is two passes of 8 small + 3 full forwards; these arms are the stream cuts of it.\n")
print("| seed | arm | text flicker | leaves flicker | pulse |\n|---|---|---|---|---|")
acc = {}
for s in (44, 42, 43):
    for name, d, c in arms:
        r = fig(d, f"{c}-s{s}"); acc.setdefault(name, []).append(r)
        print(f"| {s} | {name} | {x(r[0])} | {x(r[1])} | {x(r[2])} |")
    r = (ck("flick text", s), ck("flick leaves", s), abs(ck("pulse still", s))); acc.setdefault("TT Console LightX2V as delivered", []).append(r)
    print(f"| {s} | TT Console LightX2V as delivered | {x(r[0])} | {x(r[1])} | {x(r[2])} |")
print()
print("| mean of the seeds | text flicker | leaves flicker | pulse |\n|---|---|---|---|")
for name, rows in acc.items():
    cols = []
    for i in range(3):
        v = [r[i] for r in rows if r[i] is not None]
        cols.append(x(sum(v) / len(v)) if len(v) == 3 else "-")
    print(f"| {name} | " + " | ".join(cols) + " |")
EOF
[ -s $EQ/EQ.md.tmp ] && mv $EQ/EQ.md.tmp $EQ/EQ.md || { say "EQ.md was not written"; bad=1; }
say "EQ_END rc=$bad"
exit $bad
