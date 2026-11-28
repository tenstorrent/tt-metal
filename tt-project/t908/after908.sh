#!/bin/bash
# t908: once chain908.sh has ended, the CPU verdict pass (served export, loudness, sheet) for the wake to read.
#   after908.sh verdict        waits for chain908.done, then verdict908.py through fasth3-cpu
#   after908.sh score <rc>     waits for chain908.done and for the first scoring list's rc file, then scores the
#                              10 s image clips of seeds 2-5 (vb908-img.list) on blx04's places
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t908; G=/home/smarton/fasth3/tt-metal
n=0; until [ -e $D/chain908.done ]; do n=$((n + 1)); [ $n -le 1440 ] || { echo "chain908 not done after 8 h"; exit 4; }; sleep 20; done
echo "chain908 ended rc=$(cat $D/chain908.done): $(tail -2 $D/chain908.results | tr '\n' ' ')"
[ -e /home/smarton/fasth3/data/t908/out/f243img/done ] || { echo "f243img has clips left"; exit 5; }
case ${1:?verdict or score} in
  verdict) cd $G && exec $P/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/verdict908.py ;;
  score) n=0; until [ -e "${2:?rc file}" ]; do n=$((n + 1)); [ $n -le 720 ] || exit 4; sleep 30; done
    exec $P/harness/bin/fasth3-score --local --list $D/vb908-img.list ;;
esac
