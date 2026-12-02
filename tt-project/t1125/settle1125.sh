#!/usr/bin/env bash
# t1125: once the push of 9d86674d8c1c + 946933ca6e94 has ended: the landed notes, one note to
# sulphur per commit, the shas into the output folder, the final hand-off. Safe to run twice.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
MARK=$ROOT/tt-project/state/pushes/t1125-20261202-165130-2747068.json
LAND=/home/smarton/fasth3/data/t1125/land
S=/home/smarton/fasth3/data/t1125/settle
OUT=/home/smarton/fasth3/private/turbo-sampler
TMPL=$ROOT/tt-project/t1125/settle1125.result.tmpl.json
mkdir -p "$S"
out=$("$TTP" push --result "$MARK" 2>&1); rc=$?
printf '%s\n' "$out" | tail -8
[ "$rc" -eq 0 ] || { echo "settle1125: push result rc=$rc"; exit 1; }
git -C "$LAND" fetch -q origin ltx-rt || { echo "settle1125: fetch of origin ltx-rt failed"; exit 1; }
A=$(git -C "$LAND" log -1 --since=2026-12-01 --format=%H --fixed-strings --grep='(v1t) runs full attention unless H3_SOL_ATTN=1' origin/ltx-rt)
B=$(git -C "$LAND" log -1 --since=2026-12-01 --format=%H --fixed-strings --grep='(v1t) is built with the full checkpoints' origin/ltx-rt)
if [ -z "$A" ] || [ -z "$B" ]; then echo "settle1125: not on origin/ltx-rt (a='$A' b='$B'): the push did not land both commits"; exit 1; fi
[ -s "$S/when.txt" ] || TZ=America/Los_Angeles date '+%H:%M PST %m-%d' > "$S/when.txt"
WHEN=$(cat "$S/when.txt")
LA=https://github.com/tenstorrent/tt-metal/commit/$A
LB=https://github.com/tenstorrent/tt-metal/commit/$B
once() { local k=$1; shift; [ -e "$S/$k.done" ] && return 0; "$@" || { echo "settle1125: $k failed"; exit 1; }; touch "$S/$k.done"; }
once landed-a "$TTP" note "landed: $A minimax_h3: the ErosMax low-step file (v1t) runs full attention unless H3_SOL_ATTN=1 ($LA)"
once landed-b "$TTP" note "landed: $B minimax_h3: the ErosMax low-step file (v1t) is built with the four speed defaults off unless their flags ask ($LB)"
COSTA=$(cat "$S/cost-a.txt" 2>/dev/null || echo "This piece alone was not timed apart.")
CAV="Caveat: an AI read stills, crops and numbers; nobody watched motion. The front-door clip from f301 already measures 0.35 / 0.26 on this scene, so the gain shows against our own render of job 155, not yet against what f301 serves; FastH3 task #1150 reconciles that."
NA="Request: nothing to set. From your next deploy of ltx-rt the ErosMax low-step file (v1t) runs full attention by default; set H3_SOL_ATTN=1 on a worker only if you want the old sparse attention back. Landed: $LA (FastH3 task #1125; the second piece, $LB, has its own note). What changes: only the file with stem v1t (/home/sulphur/models/v1/v1t.safetensors) on a t2va pipeline. Mystic fuses (v1tm025) and every other file keep their defaults. Check: the landing head with no switch set ran 0 sparse forwards on both clips of blx04 job 187 (8 forwards, 10 s, 1344x768). Cost: $COSTA Both pieces together at the chat agent's front door: 21.9 s on f302 (four off) against 18.2 s on f301 at 8 steps, 11.6 s against 10.2 s at 4. $CAV [Authored by AI]"
NB="Request: nothing to set. From your next deploy of ltx-rt the ErosMax low-step file (v1t) is built with the four speed defaults off (AGMM accurate; the QKV, FF-up and SDPA matmuls at HiFi2). To keep the old behaviour, set before the model is built (worker start): MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=lofi MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi. Landed: $LB (FastH3 task #1125). What changes: only the file with stem v1t (/home/sulphur/models/v1/v1t.safetensors). Mystic fuses (v1tm025) and every other pruned file keep the speed defaults; Mystic with the four off is not rendered yet. Cost in device seconds (8 forwards, 10 s, 1344x768, blx04): steady forward 1.81 s with the four on (job 155), 2.29 s off by switch (job 165), 2.25 s on the landing head with no switch (job 187): about 3.5 to 3.8 s more a clip. At the chat agent's front door: 21.9 s on f302 (four off) against 18.2 s on f301 at 8 steps, 11.6 s against 10.2 s at 4. Gain on the hedgehog start frame, seed 44, by our measures: static flicker text 0.50 -> 0.35, leaves 0.36 -> 0.25; detail against the start picture at frame 24 0.84 -> 0.96. The clip stays about 6 levels darker than the start picture. $CAV [Authored by AI]"
once sulphur-a "$TTP" note --to sulphur "$NA"
once sulphur-b "$TTP" note --to sulphur "$NB"
if [ ! -e "$S/out.done" ]; then
  printf '\nLANDED on ltx-rt (%s), both commits in one push, each its own commit:\n  (a) %s  %s\n  (b) %s  %s\n' "$WHEN" "$A" "$LA" "$B" "$LB" >> "$OUT/DIFF.txt"
  printf '\nLanded on ltx-rt (%s): (a) %s full attention on v1t; (b) %s the four off on v1t.\n' "$WHEN" "$A" "$B" >> "$OUT/TABLE.txt"
  touch "$S/out.done"
fi
[ -n "${TTP_RESULT:-}" ] || { echo "settle1125: TTP_RESULT not set; notes posted, hand-off not written"; exit 1; }
python3 - "$TMPL" "$TTP_RESULT" "$A" "$B" "$WHEN" <<'PY' || { echo "settle1125: writing the hand-off failed"; exit 1; }
import json, os, sys
t, dst, a, b, when = sys.argv[1:6]
if os.path.isdir(dst): dst = os.path.join(dst, "result.json")
d = json.loads(open(t).read().replace("@A@", a).replace("@B@", b).replace("@WHEN@", when))
open(dst + ".tmp", "w").write(json.dumps(d, indent=1)); os.replace(dst + ".tmp", dst)
PY
echo "settle1125: landed a=$A b=$B; notes posted; hand-off written"
exit 0
