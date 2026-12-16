#!/bin/bash
# Task 1940: model-free sender for the rows of the recipe's own decodes (the fast recipe in the authors' code on CPU).
# watch1940.sh (started by refdec1940.sh; log runs/7736/t1940-refdec.log) logs one POST line per decode: the end pose
# (clip ref_s42_tail22) and the full clip (em4_ref_s42_cpu). Each is sent once as a ROWS note and as progress on o948
# (markers meas/posted-ref-tail, meas/posted-ref-full), beside the device's rows. Until the learned upscale's output
# (rec/s42/p2-up-video.npy) is home it pulls the recipe run's small files when the box lock is free, so that
# prog1940.sh sends the small-pass row. DRY=1 [LOG=<file> TAILCLIP=<name> FULLCLIP=<name>]: prints the notes, sends
# nothing, leaves after one round. An empty /home/smarton/fasth3/data/t1940/rows.stop ends it.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
L=/home/smarton/fasth3/data/t1940; R=$L/rec/s42; M=$L/meas
B=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1940; SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
LOG=${LOG:-$ROOT/tt-project/state/runs/7736/t1940-refdec.log}
TAILCLIP=${TAILCLIP:-ref_s42_tail22}; FULLCLIP=${FULLCLIP:-em4_ref_s42_cpu}
say() { echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') $*"; }
now() { TZ=America/Los_Angeles date +'%H:%M PST'; }
cd "$ROOT" || exit 4; mkdir -p "$M"; t0=$(date +%s)
send() { # stage text
  local n; n=$(echo -n "$2" | wc -c)
  [ -z "${DRY:-}" ] || { say "DRY $1 ($n characters): $2"; return 0; }
  [ "$n" -lt 900 ] || { say "$1: note of $n characters not sent"; return 1; }
  "$TTP" note "$2" < /dev/null > "$M/note-$1.out" 2>&1; say "note $1 rc $? ($n characters)"
  "$TTP" obligation progress o948 "$2" --task 1940 < /dev/null > "$M/prog-$1.out" 2>&1; say "progress $1 rc $?"
  touch "$M/posted-$1"
}
fields() { # POST line, clip -> "sweater mouth wall" of the k25 export, then of the u00 export (end-window figures)
  echo "$1" | awk -v c="$2" '{ k = ""; u = ""
    for (i = 1; i <= NF; i++) { if ($i == c "-k25.mp4") k = $(i+1) " " $(i+3) " " $(i+5); if ($i == c "-u00.mp4") u = $(i+1) " " $(i+3) " " $(i+5) }
    if (k != "" && u != "") print k, u }'
}
pct() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.0f", 100 * a / b }'; }
row() { # stage clip
  local p f; p=$(grep -a "POST .*$2-k25.mp4" "$LOG" 2> /dev/null | tail -n 1); [ -n "$p" ] || return 1
  f=$(fields "$p" "$2"); [ -n "$f" ] || { say "$1: POST line not read: $(echo "$p" | cut -c1-200)"; return 1; }
  set -- "$1" $f
  local head dev tail
  if [ "$1" = ref-tail ]; then
    head="end pose (last 28 frames, from a decode of the last 22 latent frames with the reference VAE)"
    dev="the device's latents through the same decode: 0.949 / 0.394 / 0.085 (u00: 0.820 / 0.367 / 0.087)"
    tail="The full 243-frame clip em4_ref_s42_cpu.mp4 follows about 2 h 10 min after this note, the verdict with it."
  else
    head="full 243-frame clip em4_ref_s42_cpu, frames 215-242"
    dev="the device's latents through the same decode: 0.947 / 0.388 / 0.086 (u00: 0.812 / 0.363 / 0.088)"
    tail="The clip goes to em4 with its README entry and the verdict in the task's hand-off."
  fi
  send "$1" "ROWS task 1940, $(now): ErosMax fast seed 42, the fast recipe in the authors' code on CPU (fp32, the device's start noise), $head. Sweater / mouth / wall, k25 export: $2 / $3 / $4 (u00 export: $5 / $6 / $7). The device's own clip: 0.978 / 0.398 / 0.088; $dev. Reference against the device's clip: sweater $(pct "$2" 0.978) %, mouth $(pct "$3" 0.398) %, wall $(pct "$4" 0.088) % (lower is steadier). $tail Sent by the task's watcher on blx04."
}
while :; do
  [ -e "$L/rows.stop" ] && { say "rows.stop: leaving"; exit 0; }
  [ $(($(date +%s) - t0)) -lt 43200 ] || { say "12 h: leaving"; exit 7; }
  if [ -z "${DRY:-}" ] && [ ! -s "$R/p2-up-video.npy" ] && "$TTP" lock --probe --cpu $B > /dev/null 2>&1; then
    timeout 600 "$TTP" lock --cpu $B -- "$TTP" copy -- rsync -a --partial --exclude '*-blk.pt' --exclude '*-blk.json' --exclude '*.part' --exclude '*.part.*' -e "$SSH" "$B:$T/rec/s42/" "$R/" < /dev/null > "$L/pull-up.log" 2>&1
    say "pull of the small files rc $?: p2-up-video.npy $([ -s "$R/p2-up-video.npy" ] && echo home || echo not home)"
  fi
  [ -e "$M/posted-ref-tail" ] || row ref-tail "$TAILCLIP"
  [ -e "$M/posted-ref-full" ] || row ref-full "$FULLCLIP"
  [ -n "${DRY:-}" ] && exit 0
  [ -e "$M/posted-ref-tail" ] && [ -e "$M/posted-ref-full" ] && { say "both rows sent: leaving"; exit 0; }
  sleep 150
done
