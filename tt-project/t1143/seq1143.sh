#!/bin/bash
# seq1143.sh <order file>
# Starts the chains of an order file in its order (chain1143.sh), each once fewer than 3 jobs of task #1143 wait or
# run on blx04 (the spec's limit of 3), one job per start: a chain that used its job with part of its plan still to
# render (a cold kernel cache, a preempt) goes again before any later line, up to its line's number of jobs. So a
# chain's second job never adds a fourth job of ours to the line, which chain1143.sh behind gate1143.sh could.
# Line: <name> <label> <plan> <optional plan|-> <max jobs> [<40-char commit, default chain1143.sh's>]
# Launch: ttp detach --idle-ok "waits on the blx04 broker" t1143-seq -- bash seq1143.sh <order file>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); F=${1:?order file}
exec 9> "$D/.gate.lock"; flock 9  # gate1143.sh's lock, held throughout: no gate starts a chain beside this
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mine() {  # jobs of task #1143 waiting or running on blx04; nothing when the broker gives no answer
  local st; st=$(tt-device-mcp status 2>/dev/null) || return 0
  printf '%s\n' "$st" | grep -q '^RECENT' || return 0
  printf '%s\n' "$st" | awk '/^RECENT/ { exit } /t1143\/run1143/ { n++ } END { print n + 0 }'
}
alive() { kill -0 "$1" 2>/dev/null && [ "$(ps -o stat= -p "$1" 2>/dev/null | cut -c1)" != Z ]; }
jobs_of() { local c; c=$(grep -cE "^$1\.[0-9]+[[:space:]]job[[:space:]]" "$D/$1.state" 2>/dev/null) || true; echo "${c:-0}"; }
mapfile -t LINES < <(grep -vE '^[[:space:]]*(#|$)' "$F")
declare -A TRY PID
while :; do
  left=0; pick=
  for l in "${LINES[@]}"; do
    read -r n label plan opt max sha <<< "$l"; t=${TRY[$n]:-0}
    if [ -n "${PID[$n]:-}" ]; then
      if [ ! -e "$D/$n.done" ] && alive "${PID[$n]}"; then left=1; continue; fi  # its chain waits on its job
      wait "${PID[$n]}" 2>/dev/null; PID[$n]=
      echo "seq: $n ended $(cat "$D/$n.done" 2>/dev/null || echo 'with no exit record') after job $t of at most $max $(now)"
    fi
    if [ "$t" -gt 0 ]; then [ "$(cat "$D/$n.done" 2>/dev/null)" = 16 ] && [ "$t" -lt "$max" ] || continue; fi
    left=1; [ -n "$pick" ] || pick=$l
  done
  [ $left = 1 ] || break
  c=$(mine)
  if [ -n "$pick" ] && [ -n "$c" ] && [ "$c" -lt 3 ]; then
    read -r n label plan opt max sha <<< "$pick"; t=$((${TRY[$n]:-0} + 1)); TRY[$n]=$t; had=$(jobs_of "$n")
    echo "seq: $c jobs of task #1143 wait or run on blx04: $n starts job $t of at most $max $(now)"
    rm -f "$D/$n.done"
    # a chain whose state ends on a job record takes that job up again (it is in the line already): no wait for a new one
    adopt=0; [ "$(tail -1 "$D/$n.state" 2>/dev/null | cut -f2)" != job ] || adopt=1
    T1143_SHA=$sha bash "$D/chain1143.sh" "$n" "$label" "$plan" "$opt" "$t" 9>&- &
    PID[$n]=$!
    [ $adopt = 1 ] && sleep 20 || until [ "$(jobs_of "$n")" -gt "${had:-0}" ] || [ -e "$D/$n.done" ] || ! alive "${PID[$n]}"; do sleep 10; done
    continue
  fi
  sleep 60
done
echo "seq: every line of $F ended $(now)"
