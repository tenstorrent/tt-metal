#!/bin/bash
# finish1520.sh: the on_pass_cmd of task 1520's last wait. Runs once landall.sh has ended (its rc file exists).
# Both landings with their notes done: writes the final hand-off to $TTP_RESULT, files the obligation receipt
# (once) and exits 0. Anything else: exits non-zero, which wakes the task. Safe to run twice.
R=/home/smarton/fasth3/tt-metal
W=$R/tt-project/worktrees/t1520
T=$W/tt-project/t1520
TTP=$R/tt-project/harness/bin/ttp
RC=${LANDALL_RC:-$R/tt-project/state/runs/5862/landall2.rc}
rc=$(cat "$RC" 2>/dev/null)
[ "$rc" = 0 ] || { echo "finish1520: landall ended rc=${rc:-none}: see its log and $T/*.checks, *.push, *.pushout"; exit 2; }
[ -n "$TTP_RESULT" ] || { echo "finish1520: TTP_RESULT is not set"; exit 3; }
"$T/final1520.py" > "$TTP_RESULT.tmp1520" || { rm -f "$TTP_RESULT.tmp1520"; echo "finish1520: final1520.py says not yet"; exit 4; }
python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$TTP_RESULT.tmp1520" || { rm -f "$TTP_RESULT.tmp1520"; echo "finish1520: the hand-off is not JSON"; exit 5; }
if [ ! -e "$T/receipt.done" ]; then
  s5=$(cut -c1-12 "$T/5s.landed"); sx=$(cut -c1-12 "$T/x.landed")
  "$TTP" obligation receipt o569 --task 1520 --milestone t1520 \
    "task 1520: ErosMax colour trims landed on ltx-rt for 5 s 1344x768 ($s5) and 4, 6, 8 s 1344x768 ($sx), each with its landed note and its note to sulphur; 15 s, portrait and square miss pass line 1 and stay unlanded with follow-ups; rows of 39 same-noise pairs on three seeds: /home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt" \
    > "$T/receipt.out" 2>&1 && date > "$T/receipt.done"
fi
mv "$TTP_RESULT.tmp1520" "$TTP_RESULT"
echo "finish1520: final hand-off written"
exit 0
