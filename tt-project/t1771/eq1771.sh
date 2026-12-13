#!/bin/bash
# eq1771.sh    FastH3 task 1771: line A of the 9 arm clips at equal encode (tt-project/t1712/RULE.txt line 62 and
# tt-project/t1745/RULE-add-console-1213.txt: flicker is read against TT Console LightX2V on equal encodes).
# Each arm clip's rule encode (measures/<label>/frames/enc/<clip>.mp4, the file its rows are read on) is re-encoded video
# only to the video bit rate ffprobe reads on Console's clip of the same job kind and seed: x264 veryfast, two-pass
# average bit rate, yuv420p, 4 threads (the line of tt-project/t1745/eqenc1745.sh). Then the measures of
# tt-project/t1745/eqmeas1745.sh, unchanged: start picture (kind a) first.py on the equal encode; first+last (kind e)
# first.py on the equal encode, method.py and pulse1432.py on the equal encode (eq) and on the rule encode (dl).
# The as-served twins' equal-encode figures are task 1745's (console-lines/eq35/m, same clips by bytes): not made again.
# It first waits for fin1771.sh's measure step, which makes the arm encodes. CPU only, one process at a time through
# fasth3-cpu, python -I. Writes /home/smarton/fasth3/data/stream-3p2/eq/: <clip>.mp4, m/<clip>-<eq|dl>-*, LIST.tsv, EQ.md,
# eq.log (last line EQ_END rc=<n>). A rerun skips what is there.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/stream-3p2; C=/home/smarton/fasth3/data/console-lines
F=$D/fin; EQ=$D/eq; O=$EQ/m; mkdir -p $O $EQ/tmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
ARM="em-ex4fl-10-f4r2-2p em-ex4s-10-f8r3-2p-xrd02 mys-ex4s-10-f8r3-2p"; SEEDS="42 43 44"
say() { echo "[eq1771] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*" | tee -a $EQ/eq.log; }
label_of() { case $1 in em-ex4fl-*) echo em-b1771 ;; em-ex4s-*) echo em-a1771 ;; mys-*) echo mys1771 ;; esac; }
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

# EQ.md: per clip the equal-encode figures, the as-served twin's (task 1745's files) and Console's as delivered
$PY -I - $EQ $C/eq35/m $P/t1745/eq1745.json > $EQ/EQ.md.tmp 2>> $EQ/run.out << 'EOF'
import json, re, sys
eq, m35, cj = sys.argv[1:4]
def first(p):
    try:
        for l in open(p):
            m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", l)
            if m: return float(m.group(1)), float(m.group(2))
    except OSError: pass
    return None, None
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
def fig(d, n, kind):
    """(text, leaves, pulse) at equal encode: kind a first.py, kind e method.py + pulse1432.py (task 1745's choice per kind)"""
    if kind == "a": return first(f"{d}/{n}-eq-first.txt") + (None,)
    return meth(f"{d}/{n}-eq-method.json") + (pulse(f"{d}/{n}-eq-pulse.jsonl", n),)
x = lambda v: "-" if v is None else f"{v:.3f}"
pairs = [("em-ex4fl-10-f4-eu", "em-ex4fl-10-f4r2-2p", "e", "ErosMax first+last: one pass 4 | 4 small + 2 full"),
         ("em-ex4s-10-f8r3-2p", "em-ex4s-10-f8r3-2p-xrd02", "a", "ErosMax start picture: two passes as served | plus REFINE_DENOISE=0.2"),
         ("mys-ex4s-10-f8-eu", "mys-ex4s-10-f8r3-2p", "a", "Mystic start picture: one pass 8 Euler | two passes 8+3")]
print("# Task 1771: line A at equal encode (our clip at the video bit rate of Console's clip of the same job kind and seed)\n")
print("As served: task 1745's files (console-lines/eq35/m). Arm: eq1771.sh. Kind a (start picture): first.py static text and")
print("leaves; kind e (first+last): method.py static_text, static_leaves and pulse1432.py still amp. Console's own figures: tt-project/t1745/eq1745.md.\n")
for a, b, k, title in pairs:
    print(f"## {title}\n\n| seed | as served text | arm text | as served leaves | arm leaves | as served pulse | arm pulse |\n|---|---|---|---|---|---|---|")
    acc = [[], [], [], [], [], []]
    for s in (42, 43, 44):
        fa, fb = fig(m35, f"{a}-s{s}", k), fig(f"{eq}/m", f"{b}-s{s}", k)
        row = [fa[0], fb[0], fa[1], fb[1], fa[2], fb[2]]
        for i, v in enumerate(row):
            if v is not None: acc[i].append(v)
        print(f"| {s} | " + " | ".join(x(v) for v in row) + " |")
    print("| mean | " + " | ".join(x(sum(v) / len(v)) if len(v) == 3 else "-" for v in acc) + " |\n")
EOF
[ -s $EQ/EQ.md.tmp ] && mv $EQ/EQ.md.tmp $EQ/EQ.md || { say "EQ.md was not written"; bad=1; }
say "EQ_END rc=$bad"
exit $bad
