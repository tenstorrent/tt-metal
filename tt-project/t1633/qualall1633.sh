#!/bin/bash
# t1633: picture rows of both cells once their clips are on this host, then VBench through fasth3-score
# for a cell whose table ends the arm on no line. It judges nothing itself.
#   qualall1633.sh        (detached; state under $D, nothing in the worktree)
H=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
D=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}; mkdir -p $D/post/vb
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) EST $*"; }
cell() {  # <stage> <case> <arm label> <base label>
  local st=$1 a=$3 b=$4 n=0
  while [ ! -e $D/POST-$st.done ] && [ $n -lt 120 ]; do sleep 20; n=$((n + 1)); done
  [ -e $D/CLIPS-$st.done ] || { say "$st: no clips copied, no picture rows"; return 0; }
  T1633_CASE=$2 bash $H/qual1633.sh $a $b > $D/post/qual-$st.log 2>&1; say "$st: qual rc=$?"
  local TAB=$D/post/QUAL-$a-vs-$b.txt
  say "$st: $(grep -a '^ARM ' $TAB 2> /dev/null | head -n 1 | cut -c1-160)"
  if grep -aq "no line of this table ends the arm" $TAB 2> /dev/null; then
    for c in $D/post/$a-vs-$b/clips/*-s4[234]-raw.mp4; do
      [ -e "$c" ] || continue
      t=t1633-$(basename $c .mp4); echo "$c $t subject_consistency,background_consistency $D/post/vb/$t.log" >> $D/post/vb.list
    done
  fi
}
: > $D/post/vb.list
cell a mos-n243-f6-t fl1633a fl1633a0
cell e ex4s-n243-f6-e fl1633e fl1633e0
if [ -s $D/post/vb.list ]; then
  $P/harness/bin/fasth3-score --list $D/post/vb.list > $D/post/vb.out 2>&1; say "fasth3-score rc=$? ($(wc -l < $D/post/vb.list) clips)"
else say "no VBench rows: no cell left its arm open to them"; fi
say "$(TZ=America/Toronto date +%F)" > $D/QUALALL.done
say QUALALL_END
