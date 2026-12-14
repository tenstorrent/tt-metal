#!/bin/bash
# t1856: the steps after the landing of bd5ff4ccf50e. Run by the worker inside its run (it needs `ttp note`).
# Each step leaves a stamp in $S and is skipped on a rerun. Stops (exit 3) when ltx-rt does not hold the commit
# under the sha the device job ran on: then the serve line stays and the worker decides.
set -u
SHA=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1856
H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
SERVE=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
S=/home/smarton/fasth3/data/t1856/after-land
mkdir -p "$S"
now() { TZ=America/Los_Angeles date '+%H:%M'; }

git -C "$W" fetch -q origin ltx-rt || { echo "fetch failed"; exit 1; }
if ! git -C "$W" merge-base --is-ancestor "$SHA" origin/ltx-rt; then
    echo "NOT-SAME-SHA: origin/ltx-rt $(git -C "$W" rev-parse --short=12 origin/ltx-rt) does not hold ${SHA:0:12}"
    git -C "$W" log origin/ltx-rt -3 --format='%h %s' --grep 'builds its rotary tables from the distinct coordinates'
    exit 3
fi
echo "landed: ${SHA:0:12} is on origin/ltx-rt ($(git -C "$W" rev-parse --short=12 origin/ltx-rt))"

if [ ! -e "$S/landed-note" ]; then
    ttp note "landed: ${SHA:0:12} minimax_h3: a new prompt or voice length builds its rotary tables from the distinct coordinates (exact; table calls a changed clip 0.132 -> 0.070 s, 9 of 9 clip pairs byte-equal)" && touch "$S/landed-note"
fi

if [ ! -e "$S/serve-line" ]; then
    if head -1 "$SERVE" | grep -q '^serve: dc803793a692cd7a798dd01f82ce621a649d01b4 '; then
        cp -p "$SERVE" "$SERVE.bak-1214-t1856"
        { echo "serve: $SHA  # moved $(now) PST 12-14: a clip with a new prompt or voice length builds its rotary tables from the distinct coordinates (device check t1856 job ab, broker job 066 on yyz2-d30u08: 9 clip pairs byte-equal to dc803793a692)"
          tail -n +2 "$SERVE"; } > "$SERVE.t1856.new" && mv "$SERVE.t1856.new" "$SERVE" && touch "$S/serve-line"
        head -1 "$SERVE" | cut -c1-120
    else
        echo "SERVE-LINE-MOVED: line 1 is no longer dc803793a692, left as it is:"; head -1 "$SERVE" | cut -c1-160
    fi
fi

if [ ! -e "$S/sulphur-note" ] && [ -e "$S/serve-line" ]; then
    TEXT="FastH3 task 1856 landed ${SHA:0:12} on ltx-rt at $(now) PST 12-14; line 1 of LTX-RT-SERVE.txt names it. Nothing to change on your side: no key, no warm-up change, nothing kept on the device. What it saves: on the split recipe a clip whose prompt or voice length differs from the clip before it rebuilds its position tables; the two table calls of such a clip went from 0.132 s to 0.070 s (n 6 / 10; the one between forwards 0.075 to 0.044 s), about 0.05 s a changed clip. Broker job 066 on yyz2-d30u08, host load 60-74, chip clock 1350 MHz, both arms in one job. At that load the whole gap between forwards (0.7-0.9 s) moved more from clip to clip than the saving, so that row does not show it. Steady repeats are unchanged. 9 of 9 clip pairs are byte-equal between the two arms (frames, sound, latent). [Authored by AI]"
    echo "sulphur note: ${#TEXT} characters"
    [ "${#TEXT}" -le 1000 ] && ttp note --to sulphur "$TEXT" > "$S/sulphur-note.out" 2>&1 && touch "$S/sulphur-note"
    tail -2 "$S/sulphur-note.out" | cut -c1-300
fi

# No gap-table row: fasth3-gap-row updates a row in place, and the rows this could go under (ref2va-setup, task 966,
# 0.508 s; beyond-list, task 1812, 0.158 s) hold another task's landing. Nothing is recorded; the hand-off says so.

if [ ! -e "$S/cleanup" ]; then
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
        'rm -rf /mnt/raid/smarton/fasth3-d30u08/t1856 /mnt/raid/smarton/fasth3-d30u08/in/t1856 /mnt/raid/smarton/fasth3-d30u08/bin/job1856.sh; ls -d /mnt/raid/smarton/fasth3-d30u08/t1856 /mnt/raid/smarton/fasth3-d30u08/in/t1856 2>&1 | head -2' \
        > "$S/cleanup.out" 2>&1 && touch "$S/cleanup"
    echo "cleanup rc=$? $(tail -2 "$S/cleanup.out" | tr '\n' ' ' | cut -c1-200)"
fi
ls "$S"
