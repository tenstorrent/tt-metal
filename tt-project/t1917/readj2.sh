#!/bin/bash
# task 1917: once sendj2.sh has ended, compare jobs j2a and j2b against the fp32 run on yyz2-d30u08 at nice 19 and post
# their rows. Reads only. Run detached: ttp detach t1917-j2rows --step none --idle-ok "waits on the broker" -- bash readj2.sh
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
RC=${RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/7531/t1917-j2.rc}
Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
P=/home/smarton/fasth3/private/t1917/j2; mkdir -p $P
END=$(( $(date +%s) + ${WAIT_S:-14400} ))
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "$@"; }
while [ ! -e $RC ]; do
  [ "$(date +%s)" -lt $END ] || { echo "readj2: $(now) sendj2 has not ended"; exit 75; }
  sleep 60
done
echo "readj2: $(now) sendj2 ended with $(cat $RC)"
S "cd $Q && nice -n 19 $PY bin/cmp1917.py --cpu in/cpu --out out/j2a --arm ref2v --passes first,fed,fede" > $P/cmp-j2a.txt 2> $P/cmp-j2a.err
S "cd $Q && nice -n 19 $PY bin/cmp1917.py --cpu in/cpu --out out/j2b --arm ref2v-off --passes fed" > $P/cmp-j2b.txt 2> $P/cmp-j2b.err
S "grep -rhs 'EMBEDS_PCC\|PROMPT_LEN' $Q/out/j2a $Q/log 2> /dev/null | sort -u | head -6" > $P/j2a-prompt.txt 2> /dev/null
c() { grep -F "$2" $P/$1 | head -1 | grep -o '[-0-9.]*/[0-9.]*' | head -1; }   # the whole-clip cell of a row
four() { local o=; for k in 1 2 3 4; do o="$o $(c $1 "$2 $k")"; done; echo $o; }
E=" [Authored by AI]"; sent=0
F=$(four cmp-j2a.txt "first video model output of forward"); FL=$(c cmp-j2a.txt "first video latent after forward 4")
FD=$(c cmp-j2a.txt "fed video model output of forward 1"); FE=$(four cmp-j2a.txt "fede video model output of forward")
EP=$(grep -o 'EMBEDS_PCC [-0-9.]*' $P/j2a-prompt.txt | head -1); PL=$(grep -o 'PROMPT_LEN true=[0-9]* padded=[0-9]*' $P/j2a-prompt.txt | head -1)
if [ "$(echo $F | wc -w)" = 4 ] && [ -n "$FL" ]; then
  T="ROWS per-forward read R1 (3), set-ups: lxr-fl on the device (yyz2-d30u08, job j2a), adapter ref2v v1.0 on both sides, capture-first set-up, against the fp32 run, PCC/rel RMS over the clip. Free-running video model output, forward 1-4: $F; final video latent $FL. Forward-first (job 358): 0.8459/0.557 0.8690/0.512 0.8769/0.496 0.8774/0.495; final 0.7521/0.701."
  [ -n "$FD" ] && T="$T Fed the CPU's input, forward 1: $FD (forward-first 0.8459/0.557)."
  [ "$(echo $FE | wc -w)" = 4 ] && T="$T With the CPU's prompt embeddings fed as well, forward 1-4: $FE."
  [ -n "$EP$PL" ] && T="$T Prompt: $PL $EP."
  T="$T$E"; echo "$T" > $P/note-j2a.txt
  if [ ${#T} -le 890 ]; then ttp note "$T"; ttp note --reply e507442db34a726d "$T" > $P/note-j2a.id 2>&1; sent=$((sent + 1)); fi
fi
B=$(four cmp-j2b.txt "fed video model output of forward")
if [ "$(echo $B | wc -w)" = 4 ]; then
  T="ROWS per-forward read R2 (defaults off): lxr-fl on the device fed the CPU's input at each forward (job j2b, adapter ref2v v1.0), with five speed defaults off (MINIMAX_H3_ADALN_PRECOMPUTE, MINIMAX_H3_FOLD_NORM_WEIGHT, MINIMAX_H3_PROMPT_REUSE, MINIMAX_H3_KEYFRAME_REUSE, LTX_TRACED), video model output against the fp32 run, forward 1-4, PCC/rel RMS: $B. With them on (job 358): 0.8459/0.557 0.9978/0.067 0.9994/0.036 0.9997/0.025.$E"
  echo "$T" > $P/note-j2b.txt
  if [ ${#T} -le 890 ]; then ttp note "$T"; ttp note --reply e507442db34a726d "$T" > $P/note-j2b.id 2>&1; sent=$((sent + 1)); fi
fi
ttp obligation progress o942 "job j2 read $(now): $sent of 2 row notes posted; files $P/cmp-j2a.txt, $P/cmp-j2b.txt" > /dev/null 2>&1
echo "readj2: $(now) $sent of 2 notes sent"
