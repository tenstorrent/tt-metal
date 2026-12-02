#!/bin/bash
# t1110: the wait's probe (read only, seconds). Prints one line; exit 0 once the wake has something to read, 1 while not.
#   wake1110.sh A <epoch>   the Turbo control's strips and the Mystic reference's forward-1 preview strip both exist,
#                           or a detached job ended, or the time bound <epoch> passed
#   wake1110.sh B <epoch>   the Mystic reference ended (all.done, or its .rc), or the bound passed
#   wake1110.sh C <epoch>   Turbo's reference ended (all.done, or its .rc), or the bound passed
# The detached jobs' .rc files are in the run folder that started them (run 4046).
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; RUN=$R/tt-project/state/runs/4046
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference; DATA=/home/smarton/fasth3/data/t1110
c=10s-448x256-s44; what=${1:-A}; bound=${2:-0}; now=$(date +%s)
fw() { ls $1/fwd[1-8].pt 2>/dev/null | wc -l; }
late=no; [ "$bound" -gt 0 ] && [ "$now" -ge "$bound" ] && late=yes
case $what in
  A)
    pre=no; [ -s $OUT/strips/ref-fp32torch-mystic025-exact-$c-prediction-f1.png ] && pre=yes
    nok=$(ls $DATA/dev-turbo/*.ok 2>/dev/null | wc -l); ns=$(ls $OUT/strips/dev-turbo-dense-*.png 2>/dev/null | wc -l)
    chain=no; [ -e $D/chain1110-turbo.done ] && chain=yes
    turbo=no; [ $chain = yes ] && [ "$ns" -ge "$nok" ] && turbo=yes
    ended=; for j in ref1110 dev1110; do [ -e $RUN/$j.rc ] && ended="$ended $j(rc $(cat $RUN/$j.rc))"; done
    echo "t1110 wake A: forward-1 preview strip $pre; Turbo chain done $chain, strips $ns of $nok ok cells; Mystic reference $(fw $DATA/ref-$c) of 8 forwards; ended:${ended:- none}; bound passed $late"
    { [ $pre = yes ] && [ $turbo = yes ]; } || [ -n "$ended" ] || [ $late = yes ] ;;
  B)
    done_=no; [ -e $DATA/ref-$c/all.done ] && done_=yes
    rc=; [ -e $RUN/ref1110.rc ] && rc=$(cat $RUN/ref1110.rc)
    echo "t1110 wake B: Mystic reference $(fw $DATA/ref-$c) of 8 forwards, all.done $done_, rc ${rc:-none yet}; bound passed $late"
    [ $done_ = yes ] || [ -n "$rc" ] || [ $late = yes ] ;;
  C)
    done_=no; [ -e $DATA/ref-turbo-$c/all.done ] && done_=yes
    rc=; [ -e $RUN/refturbo1110.rc ] && rc=$(cat $RUN/refturbo1110.rc)
    echo "t1110 wake C: Turbo reference $(fw $DATA/ref-turbo-$c) of 8 forwards, all.done $done_, rc ${rc:-none yet}; bound passed $late"
    [ $done_ = yes ] || [ -n "$rc" ] || [ $late = yes ] ;;
  *) echo "wake1110.sh A|B|C [epoch]"; exit 2 ;;
esac
