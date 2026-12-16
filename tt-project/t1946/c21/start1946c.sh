#!/bin/bash
# Task 1946, the starter of the yyz2-c21u08 fallback (detached on blx04; no device itself, it only reads and then calls the chain):
#   ttp detach t1946-c21 --idle-ok "waits on the yyz2-c21u08 broker" --step none -- /home/smarton/fasth3/tt-metal/tt-project/t1946/c21/start1946c.sh
# Quad's test holds the broker 23:00 to about 23:45 PST (07:00-07:45 UTC); nothing is submitted that could run in that window.
# 1. sleeps to 23:45 PST (today's when started at or after 12:00 PST, else yesterday's: already past, no wait); from 23:40 PST it
#    reads the broker status of the box every minute (read-only: `tt-device-mcp status` over ssh) and logs the RUNNING section.
# 2. at 23:45 it reads blx04's chain-a: if its a-arms have a job submitted or running, or rows exist, it sends nothing (exit 0).
# 3. a job of another account running on the broker (not smarton, not the broker's own health gate) is waited out, up to
#    00:15 PST; then the chain starts: the leaf build job(s) if the leaf is not whole, then the 4 arms of run (a) as label c21a
#    (6f-af, 6f-al, 1p-af, 1p-al; seeds 42-44), each job -t 600 at most, through templates/broker-box/send.sh. The chain asks the
#    same blx04 question again before every send.
# Log: /home/smarton/fasth3/data/t1946/c21/start.log. Outputs on the box: t1946/out/c21a/voice. Env for a test: START_AT=<epoch> shortens the wait, DRY=1 ends before the chain (nothing is sent).
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1946
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
B=/home/smarton/fasth3/data/t1946; D=$B/c21; K=/home/smarton/fasth3/tt-metal/tt-project/t1946/c21
mkdir -p $D
say() { echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') $*"; }
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
# blx04's chain-a (label a, arms 6f-af,6f-al,1p-al,1p-af in data/t1946/out/a/voice): did it start?
a_started() {
  grep -qE 'chain\] [0-9-]+ [0-9:]+ a\.[0-9]+: (submitted job|adopting job|found job|job [0-9]+ already ended|job [0-9]+ ended)' $B/chain.log 2> /dev/null && return 0
  grep -qE '^a\.[0-9]+[[:space:]]+(job|end)' $B/chain-a.state 2> /dev/null && return 0
  grep -qE '^[0-9:]+ PST a try ' $B/chain-steps.log 2> /dev/null && return 0
  [ -e $B/chain-a.done ] && return 0
  ls $B/out/a/voice/rows.jsonl $B/out/a/voice/done-* 2> /dev/null | grep -q . && return 0
  return 1
}
if [ "${1:-}" = guard ]; then a_started && exit 1; exit 0; fi   # the chain's CHAIN_GUARD: non-zero = stop
exec >> $D/start.log 2>&1
status() { $SSH $BOX "tt-device-mcp status 2>&1" 2> /dev/null; }
others() { # owners of running jobs that are neither smarton nor the broker's own
  status | awk '/^RUNNING/ {r=1; next} /^QUEUED/ {r=0} r && $1 != "ID" && $1 != "(none)" && NF >= 4 {print $3}' | grep -vxE 'smarton|broker' | sort -u | tr '\n' ' '
}
if [ -n "${START_AT:-}" ]; then TARGET=$START_AT
else
  h=$(TZ=America/Los_Angeles date +%-H)
  if [ "$h" -ge 12 ]; then TARGET=$(TZ=America/Los_Angeles date -d "today 23:45" +%s); else TARGET=$(TZ=America/Los_Angeles date -d "yesterday 23:45" +%s); fi
fi
say "starter up: waits for $(TZ=America/Los_Angeles date -d @$TARGET '+%m-%d %H:%M PST') (epoch $TARGET)"
lastmin=
while [ "$(date +%s)" -lt "$TARGET" ]; do
  left=$((TARGET - $(date +%s)))
  if [ $left -le 300 ]; then
    m=$(date +%M)
    if [ "$m" != "$lastmin" ]; then lastmin=$m; say "broker (T-${left}s): $(status | tr '\n' '|' | sed 's/  */ /g' | cut -c1-260)"; fi
  fi
  sleep $([ $left -gt 30 ] && echo 20 || echo 5)
done
say "23:45 reached: broker $(status | sed -n '1,4p' | tr '\n' '|' | sed 's/  */ /g' | cut -c1-260)"
if a_started; then say "blx04's chain-a has started (chain.log/chain-steps.log/rows): nothing sent, the fallback is not needed"; exit 0; fi
n=0
while o=$(others); [ -n "$o" ] && [ "$(date +%s)" -lt $((TARGET + 1800)) ]; do
  [ $((n % 5)) = 0 ] && say "another account's job runs on the broker ($o): waiting"
  n=$((n + 1)); sleep 60
  a_started && { say "blx04's chain-a has started: nothing sent"; exit 0; }
done
a_started && { say "blx04's chain-a has started: nothing sent"; exit 0; }
say "no job of the quad's test is running: starting the chain"
steps=()
if $SSH $BOX "[ -e $LEAF/cache_dict.json ]"; then say "the leaf is whole: no build step"
else steps+=("build:bash,$Q/bin/job1946c.sh,c21a,build,-:8:leaf build"); fi
steps+=("run:bash,$Q/bin/job1946c.sh,c21a,run,6f-af+6f-al+1p-af+1p-al:10:voice arms 6f-af 6f-al 1p-af 1p-al")
if [ -n "${DRY:-}" ]; then say "DRY: would run the chain with: ${steps[*]}"; exit 0; fi
export CHAIN_GUARD="bash $K/start1946c.sh guard"
bash $K/chain1946c.sh t1946c "${steps[@]}"; rc=$?
say "chain ended rc $rc"
exit $rc
