#!/bin/bash
# t1599, blx04 side: sends one FastH3 device job at a time to f302 (om-f3-gbh02, a TYO2 serving box) and reads it back.
# Users first: the job enters only through the box's broker by the lane's bin/submit1599.sh (preemptable, at most 600 s,
# exit 75 and nothing sent while a user job runs or waits, a stream holds the box, or a FastH3 job is there). No retry
# loop here: on 75 the caller hands off waiting. Each call is short and takes the box lock only for itself.
# Before a submit, tell sulphur the way its answer to our note names; after the job, `after`, then tell sulphur it ended.
# Usage: send1599.sh check                                  would a submit go now? (read-only)
#        send1599.sh submit <tag> <budget s, 150..570> <label> [<file under tasks/>]
#        send1599.sh wait       a retry_when probe: 0 once the lane's last job has left the broker, 1 while it is there
#        send1599.sh after      read-only: does the serving worker have the box back?
#        send1599.sh rows <label>   the clip's record beside its blx04 twin -> $D/ROWS.txt (BYTES_EQUAL or BYTES_DIFFER)
#        send1599.sh ready      writes READY in the lane folder from $D/ROWS.txt and READY.tmpl, either verdict
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=om-f3-gbh02; D=/home/smarton/fasth3/data/t1599
PLAN=${SEND1599_PLAN:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; CLIP=ex4s-n243-f6-e-s44   # SEND1599_PLAN: a task's own plan (task 1713: three seeds)
case $PLAN in ''|*[!a-z0-9,-]*) echo "send1599: plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ -s $P/t1599/LANE ] || { echo "send1599: no tt-project/t1599/LANE (the folder from sulphur's answer): no lane yet"; exit 75; }
T=$(head -n 1 $P/t1599/LANE)
case $T in *[!A-Za-z0-9_./-]*|*..*) echo "send1599: LANE unreadable"; exit 2 ;; /*) ;; *) echo "send1599: LANE unreadable"; exit 2 ;; esac
mkdir -p $D/send $D/out
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M:%S EST'; }
occ() {  # the harness's own read of the box; today it has no stream source for f302, the lane's hold check is the judge
  local rc; $P/harness/bin/ttp occupancy $BOX --step test > $D/send/occ.out 2>&1; rc=$?
  [ $rc = 0 ] && return 0
  echo "BUSY ttp occupancy rc $rc: $(tail -n 1 $D/send/occ.out | cut -c1-160)"; [ $rc = 75 ] && exit 75; exit 90
}
case ${1:?check, submit, wait, after, rows or ready} in
check)
  occ; $P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX $T/bin/submit1599.sh check
  ;;
submit)
  TAG=${2:?tag}; BUDGET=${3:?budget}; LABEL=${4:?label}; MORE=${5:-}
  case "$TAG$BUDGET$LABEL$MORE" in *[!A-Za-z0-9_./-]*) echo "send1599: tag, budget, label and file: letters, digits, _ . / -"; exit 2 ;; esac
  occ
  # The serving project's read-only warm-cover check, right before the submit (message id 5011): no pass, no submit.
  W=$($P/harness/bin/fasth3-warm-cover $BOX); wrc=$?
  if [ $wrc != 0 ]; then echo "$(now) BUSY warm-cover: $W"; exit 75; fi
  echo "COVER $W"
  OUT=$($P/harness/bin/ttp lock $BOX -- $SSH $BOX $T/bin/submit1599.sh submit $TAG $BUDGET $LABEL $PLAN $MORE 2>&1); rc=$?
  echo "$(now) submit $TAG $LABEL rc=$rc: $(printf '%s\n' "$OUT" | tail -n 1 | cut -c1-240)" | tee -a $D/send/sent.log
  exit $rc
  ;;
wait)
  ST=$($P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX $T/bin/submit1599.sh status 2>&1); rc=$?
  [ $rc = 0 ] || { echo "f302 lane: status not read"; [ $rc = 75 ] && exit 75; [ $rc = 255 ] && exit 255; exit 1; }
  if printf '%s\n' "$ST" | grep -qiE 'Status: *(running|queued|pending|preempting|waiting|starting)'; then echo "f302 lane: its job is still in the broker"; exit 1; fi
  printf '%s\n' "$ST" | tail -n 2 | cut -c1-300
  ;;
after)
  V=$($P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "timeout 20 /usr/local/bin/tt-device-mcp status | $T/bin/submit1599.sh parse; cut -d' ' -f1 /proc/loadavg" 2>&1); rc=$?
  L=$(printf '%s\n' "$V" | tail -n 1); V=$(printf '%s\n' "$V" | grep -E '^(GO|BUSY) ' | head -n 1)
  case $V in
  "GO only the serving worker runs"*) echo "WORKER_BACK $(now): $V; load $L" ;;
  "BUSY job "*" of ltx-host waits") echo "WORKER_WAITS $(now): $V; load $L"; exit 1 ;;
  *) echo "WORKER_NOT_BACK $(now): ${V:-status not read (rc $rc)}; load $L: tell sulphur"; exit 1 ;;
  esac
  ;;
rows)
  L=${2:?label}; case $L in *[!a-z0-9-]*) echo "label"; exit 2 ;; esac
  mkdir -p $D/out/$L
  $P/harness/bin/ttp lock --shared $BOX -- scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || { echo "ROWS_NO: no record of $L on the box"; exit 3; }
  python3 -I $P/t1599/cmp1599.py $D/out/$L/$L-$CLIP.json > $D/CMP.txt || { echo "ROWS_NO: no compare rows"; exit 4; }
  python3 -I - $D/CMP.txt $D/out/$L/$L-$CLIP.json > $D/ROWS.txt <<'PY'
import json, sys
cmp_, rows = None, []
for l in open(sys.argv[1]):
    if l.startswith("CMP "):
        cmp_ = json.loads(l[4:])
    elif l.startswith("ROW "):
        rows.append(json.loads(l[4:]))
n = json.load(open(sys.argv[2])).get("forwards")
for r in rows:
    # reconcile: per-forward x forwards + stages = the call, residue named
    setup = round(r["denoise_s"] - r["forward_s"] * n, 2)
    rest = round(r["call_s"] - r["encoder_s"] - r["denoise_s"] - r["vae_s"], 2)
    r.update(forwards=n, denoise_setup_s=setup, call_rest_s=rest)
    print("ROW " + json.dumps(r))
    print("RECONCILE %s: %s forwards x %s s = %s s + denoise set-up %s s = denoise %s s; + encoder %s s + VAE decode %s s "
          "+ the rest of the call (prepare, export; unsplit) %s s = the call %s s"
          % (r["box"], n, r["forward_s"], round(r["forward_s"] * n, 2), setup, r["denoise_s"], r["encoder_s"], r["vae_s"],
             rest, r["call_s"]))
print("GAP the Flash 10 s first + last clip stands at 15.13 s against the 8.0 s target; this is a proof clip, no cut is measured here")
print("CMP " + json.dumps(cmp_))
bad = [k for k, v in cmp_["equal"].items() if not v]
print(("BYTES_EQUAL" if not bad else "BYTES_DIFFER " + ",".join(bad)), "proof clip on f302 against blx04 job 366")
PY
  tail -n 1 $D/ROWS.txt
  ;;
ready)
  V=$(tail -n 1 $D/ROWS.txt 2> /dev/null | cut -d' ' -f1)
  case $V in BYTES_EQUAL) B="yes" ;; BYTES_DIFFER) B="NO ($(tail -n 1 $D/ROWS.txt | cut -d' ' -f2))" ;; *) echo "READY_NO: no verdict in $D/ROWS.txt"; exit 3 ;; esac
  ST=$($P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "cd $T && cat tree-ba296b215de6/COMMIT && ls -d DONE-* | tr '\n' ' ' && echo && for d in models/flash/fl2va_bf16 models/minimax-h3/vae models/minimax-h3/transformer models/lightx2v-h3-turbo; do if [ -L \$d ]; then echo \"\$d -> \$(readlink \$d) (sulphur's copy, read in place)\"; elif [ -e \$d ]; then echo \"\$d (our own copy)\"; fi; done; cat ROUTE | tr '\n' ' '") || { echo "READY_NO: the lane was not read"; exit 4; }
  python3 -I - $P/t1599/READY.tmpl "$(now)" "$T" "$B" "$ST" $D/ROWS.txt > $D/READY.new <<'PY' || { echo "READY_NO: the text could not be made"; exit 5; }
import sys
tmpl, when, lane, bytes_, st, rows = sys.argv[1:7]
lines = st.splitlines()
proof = " ".join(l.strip() for l in open(rows) if l.startswith(("ROW ", "RECONCILE ")))
out = (open(tmpl).read().replace("@WHEN@", when).replace("@LANE@", lane).replace("@BYTES@", bytes_)
       .replace("@COMMIT@", lines[0]).replace("@MARKERS@", lines[1].strip()).replace("@ROUTE@", lines[-1].strip())
       .replace("@WEIGHTS@", "; ".join(lines[2:-1])).replace("@PROOF@", proof))
assert "@" not in out.replace("[Authored by AI]", ""), "a placeholder is left"
sys.stdout.write(out)
PY
  mv $D/READY.new $D/READY
  $P/harness/bin/ttp lock $BOX -- sh -c "scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX 'mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16'" || { echo "READY_NO: the file did not reach the box"; exit 6; }
  echo "READY_OK $T/READY bytes equal: $B"
  ;;
*) echo "check, submit, wait, after, rows or ready"; exit 2 ;;
esac
