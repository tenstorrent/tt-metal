#!/bin/bash
# t1633: picture rows of both cells once their clips are on this host, then VBench through fasth3-score
# for a cell whose table ends the arm on no line. It judges nothing itself.
#   qualall1633.sh [<stage>...]   (default a e; b f = the split arm BALF; detached; state under $D, nothing in the worktree)
H=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
D=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}; mkdir -p $D/post/vb
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) EST $*"; }
cell() {  # <stage> <case> <arm label> <base label>
  local st=$1 a=$3 b=$4 n=0
  # waits for the stage's post step; ends early once the chain itself has ended (T1633_CHAIN_RC = its rc file)
  while [ ! -e $D/POST-$st.done ] && [ $n -lt ${T1633_WAIT_N:-120} ]; do
    [ -n "${T1633_CHAIN_RC:-}" ] && [ -e "$T1633_CHAIN_RC" ] && break
    sleep 20; n=$((n + 1))
  done
  [ -e $D/CLIPS-$st.done ] || { say "$st: no clips copied, no picture rows"; return 0; }
  T1633_CASE=$2 bash $H/qual1633.sh $a $b > $D/post/qual-$st.log 2>&1; say "$st: qual rc=$?"
  local TAB=$D/post/QUAL-$a-vs-$b.txt
  say "$st: $(grep -a '^ARM ' $TAB 2> /dev/null | head -n 1 | cut -c1-160)"
  if grep -aq "no line of this table ends the arm" $TAB 2> /dev/null; then
    for c in $D/post/$a-vs-$b/clips/*-s4[234]-raw.mp4; do
      [ -e "$c" ] || continue
      t=t1633-$(basename $c .mp4); echo "$c $t subject_consistency,background_consistency $D/post/vb/$t.log" >> $VL
    done
  fi
}
ST="${*:-a e}"; VL=$D/post/vb-${ST// /}.list; : > $VL
for st in $ST; do
  case $st in
    a|b) cell $st mos-n243-f6-t fl1633$st fl1633${st}0 ;;
    e|f) cell $st ex4s-n243-f6-e fl1633$st fl1633${st}0 ;;
  esac
done
if [ -s $VL ]; then
  $P/harness/bin/fasth3-score --list $VL > $D/post/vb-${ST// /}.out 2>&1; say "fasth3-score rc=$? ($(wc -l < $VL) clips)"
else say "no VBench rows: no cell left its arm open to them"; fi
say "$(TZ=America/Toronto date +%F)" > $D/QUALALL-${ST// /}.done
say QUALALL_END
