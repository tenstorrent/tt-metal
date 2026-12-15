#!/bin/bash
# restart-c31.sh (run 7674, update of 10:46 PST 12-15): start the fl107 half-precision run again on yyz2-c31u02 from its
# own saved state (forward 4, block 40 of 50) with the settings and cores it had (CPUs 0,3,32,35, 4 threads, nice 19 by
# the rig; cores 4-5 and 36-41 stay untouched). ONLY after the coordinator has passed on Quad's free note for that box:
#   FREE_NOTE="<id or time of the passed-on note>" bash tt-project/t1917/restart-c31.sh
# It refuses (75) without FREE_NOTE, while the paused copy on yyz2-d26u08 runs (never both) or while a render of ours
# runs on the box. It checks the block state on the box against the sha256 of the copy on the project host and copies
# ours back first (rsync, resumable) when the box's file is gone or differs. No sudo, nothing outside our folder.
# DRY=1 (with any FREE_NOTE) only reads: our processes and files on the two boxes; it copies and starts nothing.
cd /home/smarton/fasth3/tt-metal/tt-project || exit 2
[ -n "${FREE_NOTE:-}" ] || { echo "restart-c31: FREE_NOTE is not set: Quad's free note has not been passed on: no start"; exit 75; }
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1917/cpu1917; O=$T/ref-fl107-s42-bf16; L=/home/smarton/fasth3/data/t1917/r4h
NAME=${NAME:-t1917-r4-bf16c}
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
WANT=$(cut -c1-64 $L/.sum-block-ckpt.pt 2> /dev/null)
[ ${#WANT} = 64 ] || { echo "restart-c31: no sha256 of the block state in $L/.sum-block-ckpt.pt"; exit 2; }
d26=$(timeout 30 $S yyz2-d26u08 "ps -u smarton -o args | grep -c '[r]ef1917c.py'" 2> /dev/null)
[ "$d26" = 0 ] || { echo "restart-c31: the copy on yyz2-d26u08 runs or that box did not answer ('$d26'): never both: no start"; exit 75; }
st=$(timeout 120 $S $H "ps -u smarton -o args | grep -c '[r]ef1917.py'; test -e $T/stop && echo 1 || echo 0; ls $O/forward0[0-2].pt 2> /dev/null | wc -l; nice -n 19 sha256sum < $O/block-ckpt.pt 2> /dev/null | cut -c1-64; echo end" 2> /dev/null)
set -- $st
[ "${!#}" = end ] || { echo "restart-c31: $H did not answer: no start"; exit 75; }
[ "$1" = 0 ] || { echo "restart-c31: a render of ours runs on $H already ($1): no second start"; exit 75; }
[ "$2" = 0 ] || { echo "restart-c31: the stop file $T/stop is there: remove it first"; exit 3; }
[ "$3" = 3 ] || { echo "restart-c31: $O has $3 of the 3 saved forwards: no start"; exit 3; }
[ -z "${DRY:-}" ] || { echo "restart-c31: dry run: renders on the box $1, stop file $2, saved forwards $3, block state $([ "$4" = "$WANT" ] && echo equal || echo "differs: $4"): nothing copied or started"; exit 0; }
if [ "$4" != "$WANT" ]; then
  echo "restart-c31: the block state on $H is gone or differs ('$4'): copying ours back"
  timeout 1500 ttp copy -- rsync -a --partial-dir=.part --timeout=60 $L/block-ckpt.pt $H:$O/block-ckpt.pt || { echo "restart-c31: the copy failed: no start"; exit 4; }
  got=$(timeout 120 $S $H "nice -n 19 sha256sum < $O/block-ckpt.pt | cut -c1-64" 2> /dev/null)
  [ "$got" = "$WANT" ] || { echo "restart-c31: the block state on $H still differs after the copy: no start"; exit 4; }
fi
echo "restart-c31: $(TZ=America/Los_Angeles date '+%H:%M PST') block state on $H is the run's (sha256 $(echo $WANT | cut -c1-16)); free note: $FREE_NOTE; starting $NAME"
ttp detach --remote $H --dir $T/detach $NAME -- env T=$T OUT=ref-fl107-s42-bf16 CPUS=0,3,32,35 THREADS=4 DTYPE=bfloat16 REQ=fl FRAMES=107 SEED=42 VSHIFT=6 LANE=/mnt/raid/smarton/fasth3-t1792/lane VENV=/mnt/raid/smarton/fasth3-t1895/venv TEXT_STATE=$T/r4in/fl/text-state.pt NOISE_DIR=$T/r4in/noise-fl-s42 PROMPT=$T/r4in/fl/ex4-prompt.txt FIRST=$T/r4in/fl/first.png LAST=$T/r4in/fl/last.png bash $T/bin/cpu1917.sh
