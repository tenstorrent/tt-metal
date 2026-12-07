#!/bin/bash
# Task 1436 (blx04, detached, model-free): continue render A on yyz2-d35u08 after Quad's tray-test smoke (the urgent update
# of 12-07 08:05 PST: paused at 08:09 PST with SIGSTOP; "continue ... when a read-only check over ssh (ps, no kill) has
# shown no tray-test process for 10 minutes after about 09:00 PST").
# Every minute one read-only look (bflook1436.sh on the box: BUSY, CHIP and LIKE lines name work that is not ours).
#   paused:  10 minutes of looks without such a line, the window starting at 09:00 PST or later, at least 5 good looks in
#            it -> bfpause1436.sh cont (signals only to the driver's recorded pid and its own children), then the RATE note
#            with the new estimate, watch/<NAME>.eta moved by the pause, change entry closed, o569 progress.
#            A render found running (continued by hand at a wake) takes the same steps without the signal.
#   running: for 90 minutes after the continue, a CHIP or LIKE line in 2 looks in a row (a smoke that started late) ->
#            bfpause1436.sh stop again, a change entry, a note, marker pause/repaused (the probe wakes the task).
# Files: /home/smarton/fasth3/data/t1436/pause/ (looks.log, state, events.log, *.fail). Safe to start again: it reads its state.
# exit: 0 the render runs and 90 minutes passed without a late smoke; 3 still paused at 11:30 PST; 5 the continue failed 5 times.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1436; D=${BFRESUME_TEST:-/home/smarton/fasth3/data/t1436}; P=$D/pause; W=$D/watch
BOX=yyz2-d35u08; NAME=cpu-served4-s43; RB=/home/smarton/fasth3-ref1436
NOT_BEFORE=${BFRESUME_NOT_BEFORE:-$(date -u -d '2026-12-07 17:00' +%s)}   # 09:00 PST
GIVE_UP=$(date -u -d '2026-12-07 19:30' +%s)                               # 11:30 PST
EVERY=${BFRESUME_EVERY:-60}; QUIET=${BFRESUME_QUIET:-600}
mkdir -p "$P"
ttp() { if [ -n "${BFRESUME_TEST:-}" ]; then echo "ttp $*"; else "$ROOT/tt-project/harness/bin/ttp" "$@"; fi; }
pst() { TZ=America/Los_Angeles date -d "@$1" +'%H:%M PST'; }
ev() { echo "[$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*" | tee -a "$P/events.log"; }
get() { cat "$P/$1" 2> /dev/null || echo "$2"; }
look() { if [ -n "${BFRESUME_LOOK:-}" ]; then bash "$BFRESUME_LOOK"; else timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 "$BOX" bash "$RB/code/bflook1436.sh" < /dev/null 2> /dev/null; fi; }
onbox() { if [ -n "${BFRESUME_TEST:-}" ]; then echo "onbox $*"; bash "${BFRESUME_ONBOX:-/bin/true}" "$@"; else bash "$T/bfrun1436.sh" "$BOX" bfpause1436.sh "$@"; fi; }
[ -e "$P/state" ] || echo paused > "$P/state"
[ -e "$P/paused.at" ] || date -u -d '2026-12-07 16:09:25' +%s > "$P/paused.at"
[ -e "$P/ledger.id" ] || echo 7828 > "$P/ledger.id"
[ -e "$P/eta.base" ] || cp "$W/$NAME.eta" "$P/eta.base"      # the estimate before any pause
[ -e "$P/paused.total" ] || echo 0 > "$P/paused.total"
after_cont() {  # after_cont HOW: the render runs again; the mechanical steps, each once
  local now pa tot eta f4 txt id
  now=$(date +%s); pa=$(get paused.at "$now"); tot=$(( $(get paused.total 0) + now - pa ))
  echo "$tot" > "$P/paused.total"; echo "$now" > "$P/resumed.at"; echo running > "$P/state"; rm -f "$P/quiet.since" "$P/quiet.n"
  eta=$(( $(cat "$P/eta.base") + tot )); f4=$((eta - 1200)); echo "$eta" > "$W/$NAME.eta"
  ev "continued ($1): paused $(pst "$pa") to $(pst "$now"), $(( (now - pa) / 60 )) min; all pauses $((tot / 60)) min; new estimated end $(pst "$eta")"
  txt="RATE: clip A-s43 (old Eros, served recipe, seed 43; the authors' code on the host CPU of $BOX, float32, 26 threads) runs again since $(pst "$now"). It was paused from $(pst "$pa") for $(( (now - pa) / 60 )) min so Quad's tray-test smoke had the box's cores ($1); nothing computed was lost: the kept forwards stay and the forward it was in went on where it stood. Measured before the pause: the first full-size forward took 4161 s (piece 4213 s). New estimate, not measured: forward 4 kept about $(pst "$f4"), the clip with decode and export about $(pst "$eta"). Clip B-q7r on yyz2-b20u20 was not touched. Looks: $P/looks.log"
  if ttp note "$txt" > /dev/null 2>&1; then echo "$txt" > "$P/rate2.txt"; rm -f "$P/rate2.fail"; else echo "$txt" > "$P/rate2.fail"; ev "the RATE note failed"; fi
  id=$(get ledger.id ""); if [ -n "$id" ]; then
    if ttp machines change close "$id" > "$P/ledger.close.out" 2>&1; then rm -f "$P/ledger.id" "$P/ledger.fail"; ev "change entry $id closed"; else echo "close of $id failed" > "$P/ledger.fail"; ev "change entry $id not closed"; fi
  fi
  ttp obligation progress o569 "task 1436: render A (seed 43) on $BOX runs again since $(pst "$now") after a pause of $(( (now - pa) / 60 )) min for Quad's tray-test smoke; estimated end $(pst "$eta"). $P/events.log" --task 1436 > /dev/null 2>&1
}
fails=0; like=0
while :; do
  now=$(date +%s); st=$(cat "$P/state")
  out=$(look); ours=$(echo "$out" | grep '^OURS ' | head -n 1)
  { echo "== $(date -u +%FT%TZ) state=$st"; echo "$out"; } >> "$P/looks.log"
  if [ -z "$ours" ]; then ev "look failed (no OURS line)"; sleep "$EVERY"; continue; fi
  tray=$(echo "$out" | grep -E '^(BUSY|CHIP|LIKE) ' | head -n 3)
  rs=$(echo "$ours" | sed 's/.* render=[^:]*:\([A-Za-z]*\).*/\1/'); ds=$(echo "$ours" | sed 's/^OURS driver=[^:]*:\([A-Za-z]*\).*/\1/')
  if [ "$st" = paused ]; then
    if [ "$ds" != T ] && [ "$rs" != T ] && [ -n "$rs" ]; then after_cont "continued by hand at a wake"
    elif [ -z "$ds" ]; then ev "no driver on the box any more ($ours)"; echo "$ours" > "$P/gone"; exit 5
    elif [ -n "$tray" ]; then
      [ -e "$P/seen" ] || ev "work that is not ours seen: $(echo "$tray" | head -n 1 | cut -c1-200)"
      date +%s > "$P/seen"; rm -f "$P/quiet.since" "$P/quiet.n"
    elif [ "$now" -ge "$NOT_BEFORE" ]; then
      [ -e "$P/quiet.since" ] || { echo "$now" > "$P/quiet.since"; echo 0 > "$P/quiet.n"; }
      n=$(( $(get quiet.n 0) + 1 )); echo "$n" > "$P/quiet.n"
      if [ $(( now - $(cat "$P/quiet.since") )) -ge "$QUIET" ] && [ "$n" -ge 5 ]; then
        if onbox cont > "$P/cont.out" 2>&1 && grep -q ' cont: driver ' "$P/cont.out"; then
          after_cont "no tray-test process in $n looks over $(( (now - $(cat "$P/quiet.since")) / 60 )) min from $(pst "$(cat "$P/quiet.since")"); $( [ -e "$P/seen" ] && echo "the last one was seen at $(pst "$(cat "$P/seen")")" || echo 'none was seen in any look since the pause')"
        else fails=$((fails + 1)); ev "the continue failed ($fails): $(tail -n 2 "$P/cont.out" | tr '\n' ' ' | cut -c1-200)"; [ $fails -ge 5 ] && { echo "continue failed 5 times" > "$P/cont.fail"; exit 5; }; fi
      fi
    fi
    [ "$(cat "$P/state")" = paused ] && [ "$now" -ge "$GIVE_UP" ] && { ev "still paused at 11:30 PST"; exit 3; }
  else
    if [ "$rs" = T ]; then ev "the render is stopped again (by hand?)"; echo paused > "$P/state"; date +%s > "$P/paused.at"
    elif echo "$tray" | grep -qE '^(CHIP|LIKE) '; then
      like=$((like + 1))
      if [ $like -ge 2 ]; then
        hit=$(echo "$tray" | grep -E '^(CHIP|LIKE) ' | head -n 1 | cut -c1-200)
        if onbox stop > "$P/stop.out" 2>&1 && grep -q ' stop: driver ' "$P/stop.out"; then
          echo paused > "$P/state"; date +%s > "$P/paused.at"; echo "$hit" > "$P/repaused"; like=0
          ev "paused again: $hit"
          pids=$(sed -n 's/.* stop: driver \([0-9]*\), render pids: *\([0-9 ]*\);.*/\2 \1/p' "$P/stop.out" | head -n 1)
          ttp machines change add "$BOX" "FastH3 task 1436: render A paused again with SIGSTOP at $(pst "$(date +%s)") (a tray-test process appeared after the continue: $(echo "$hit" | cut -c1-80)); memory stays held" --undo "ssh $BOX kill -CONT $pids" --expires 1d > "$P/ledger.add.out" 2>&1 || echo "add failed" > "$P/ledger.fail"
          ttp machines change list "$BOX" 2> /dev/null | grep 'render A paused again' | tail -n 1 | grep -oE '^#[0-9]+' | tr -d '#' > "$P/ledger.id"
          [ -s "$P/ledger.id" ] || { rm -f "$P/ledger.id"; echo "no id of the second pause's entry" > "$P/ledger.fail"; }
          ttp note "update: render A on $BOX paused again at $(pst "$(date +%s)") by the task's watcher: a tray-test process appeared after the continue ($(echo "$hit" | cut -c1-120)). It continues after 10 minutes without one. $P/events.log" > /dev/null 2>&1
        else ev "the second pause failed: $(tail -n 2 "$P/stop.out" | tr '\n' ' ' | cut -c1-200)"; fi
      fi
    else like=0
      [ $(( now - $(get resumed.at "$now") )) -ge 5400 ] && { ev "90 minutes after the continue without a late smoke: the watcher ends"; exit 0; }
    fi
  fi
  sleep "$EVERY"
done
