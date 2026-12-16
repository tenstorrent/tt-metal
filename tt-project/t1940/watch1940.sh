#!/bin/bash
# Task 1940, on blx04: keeps the reference VAE decode on yyz2-c31u02 going and brings its results home. The box may
# restart under it (tt-buddy's broker upgrade from 17:15 PST 12-15, Quad's test 17:40-18:25 PST): when no chain of
# ours is alive there and the work is not done, the chain is started again (it skips what is done); at most 6 starts.
# Each finished decode is pulled to blx04 at once, exported and measured (post1940.sh), and reported as a result.
#   ttp detach t1940-watch --idle-ok "waits on the CPU box" -- bash tt-project/t1940/watch1940.sh
# State: /home/smarton/fasth3/data/t1940/c31/{STARTS,PULLED,watch.stop}; an empty watch.stop ends it.
set -uo pipefail
H=yyz2-c31u02; ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1940; L=${L1940:-/home/smarton/fasth3/data/t1940/c31}; NAME=${NAME:-dev-s42}; TAILS=${TAILS:-22 0}
# NAME: the latents decoded (in/$NAME.lat.npy on the box); CLIP: the clips' name part; DN: the name of the box's detached chain
CLIP=${CLIP:-refvae}; DN=${DN:-dec}; export L1940=$L
CPUS=${CPUS:-21-31,0,3}; THREADS=${THREADS:-13}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST') $*"; }
rsh() { timeout 200 "$TTP" lock --cpu $H -- $SSH $H "$@" < /dev/null; }
LOOK='T=$1; n=0; for c in /proc/[0-9]*/cmdline; do [ -O ${c%/cmdline} ] || continue; l=$(tr "\0" " " < $c 2>/dev/null) || continue; case "$l" in *"bash $T/bin/chain1940b.sh"*) n=$((n+1));; esac; done; d=""; for f in $T/out-dec/*/xdec.json; do [ -s $f ] && d="$d,$(basename $(dirname $f))"; done; [ -e $T/out-dec/$2.DONE ] && k=DONE || k=LOOK; echo "$k $n x$d $(uptime -s | tr " " T) $(cut -d" " -f1 /proc/loadavg)"'
mkdir -p "$L/out-dec"; touch "$L/STARTS" "$L/PULLED"; cd "$ROOT" || exit 4
none=1; last=""; t0=$(date +%s)
while :; do
  [ -e "$L/watch.stop" ] && { say "watch.stop: leaving"; exit 0; }
  [ $(($(date +%s) - t0)) -lt 36000 ] || { say "10 h: leaving"; exit 7; }
  a=$(rsh "bash -c '$LOOK' _ $T $NAME" 2> /dev/null | grep -E '^(DONE|LOOK) [0-9]+ x' | tail -n 1)
  set -- $a; k=${1:-SILENT}; alive=${2:-0}; done_list=${3:-x}
  [ "$k $alive $done_list" = "$last" ] || { say "look: ${a:-no answer}"; last="$k $alive $done_list"; }
  for d in $(echo "${done_list#x}" | tr ',' ' '); do
    case $d in "$NAME" | "$NAME"-tail*) ;; *) continue ;; esac  # another watcher's decodes are not ours
    grep -qx "$d" "$L/PULLED" && continue
    mkdir -p "$L/out-dec/$d"; t1=$(date +%s)
    if timeout 1700 "$TTP" lock --cpu $H -- "$TTP" copy -- rsync -a --partial -e "$SSH" "$H:$T/out-dec/$d/" "$L/out-dec/$d/" < /dev/null > "$L/pull-$d.log" 2>&1; then
      echo "$d" >> "$L/PULLED"; say "PULL $d rc 0 in $(($(date +%s) - t1)) s: $(head -c 400 "$L/out-dec/$d/xdec.json")"
      case $d in *-tail*) clip=${CLIP}_s42_tail${d##*-tail}; win=-28: ;; *) clip=em4_${CLIP}_s42_cpu; win=215:243 ;; esac
      p=$(bash tt-project/t1940/post1940.sh "$d" "$clip" "$win" 2>&1 | tail -n 1 | cut -c1-600); say "$p"
      "$TTP" progress report result --key "$CLIP-$d" "t1940 reference VAE decode $d: $p" > /dev/null 2>&1 || true
    else say "PULL $d failed: $(tail -n 1 "$L/pull-$d.log" | cut -c1-200)"; fi
  done
  case $k in
    DONE) [ "$(sort -u "$L/PULLED" | wc -l)" -ge "$(echo $TAILS | wc -w)" ] && { say "DONE on $H and all pulled: leaving"; exit 0; } ;;
    LOOK) [ "$alive" -gt 0 ] && none=0 || none=$((none + 1)) ;;
    *) : ;;
  esac
  if [ "$k" = LOOK ] && [ $none -ge 2 ]; then
    n=$(($(wc -l < "$L/STARTS") + 1))
    [ $n -le 6 ] || { say "STOP: 6 starts used up"; exit 6; }
    out=$(timeout 290 "$TTP" lock --cpu $H -- "$TTP" detach --remote $H --dir $T/detach $DN-r$n -- env CPUS=$CPUS THREADS=$THREADS bash $T/bin/chain1940b.sh $NAME $TAILS < /dev/null 2>&1 | tr '\n' ' ' | cut -c1-300)
    echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST %m-%d') start $n as $DN-r$n, CPUS $CPUS, $THREADS threads (box up since ${4:-?}): $out" >> "$L/STARTS"
    say "start $n as $DN-r$n: $out"; none=0
  fi
  sleep 150
done
