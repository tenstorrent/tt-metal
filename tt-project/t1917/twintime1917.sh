#!/bin/bash
# task 1917: the measured forward-1 time of R4's half-precision twin on yyz2-c31u02 (update 7550.2, step 2).
# Waits for its first 3 blocks, then posts one `ROWS per-forward read, times:` note. It only reads progress.jsonl.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1917/cpu1917; O=$T/ref-fl107-s42-bf16; NB=${NB:-50}
END=$(( $(date +%s) + ${WAIT_S:-14400} )); P=/home/smarton/fasth3/private/t1917; mkdir -p $P
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
while :; do
  [ "$(date +%s)" -ge "$END" ] && { echo "twintime: $(now) the wait is over"; exit 75; }
  o=$(timeout 40 $S $H "cat $T/detach/t1917-r4-bf16.rc 2>/dev/null | sed 's/^/RC /'; grep '\"block\"' $O/progress.jsonl 2>/dev/null | tail -n 12")
  case $o in RC*)
    ttp note "task 1917 twintime $(now): R4's half-precision twin on yyz2-c31u02 ended with code $(echo "$o" | head -n 1 | cut -d' ' -f2) before its 3rd block; log $T/detach/t1917-r4-bf16.log. The next run reads it and restarts it." > /dev/null 2>&1
    echo "twintime: $(now) the twin ended: $o" | head -n 2; exit 3 ;;
  esac
  [ "$(echo "$o" | grep -c block)" -ge 3 ] && break
  sleep 120
done
echo "$o" > $P/twin-blocks.jsonl
T2=$(python3 - $P/twin-blocks.jsonl $NB <<'PY'
import json, sys, datetime, zoneinfo
L = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]; nb = int(sys.argv[2])
L = [l for l in L if l["forward"] == L[-1]["forward"]]
use = L[1:] if len(L) > 2 else L
s = sum(l["seconds"] for l in use) / len(use)
z = zoneinfo.ZoneInfo("America/Los_Angeles")
f = L[-1]["forward"]; left = nb - L[-1]["block"]
e1 = L[-1]["unix"] + left * s
fmt = lambda u: datetime.datetime.fromtimestamp(u, z).strftime("%H:%M PST %m-%d")
print(f"block {L[-1]['block']} of {nb} of forward {f} done, {s:.0f} s a block on 4 threads (load {L[-1]['load1']:.0f}): forward {f} ends about {fmt(e1)}, forward 4 about {fmt(e1 + (4 - f) * nb * s * 1.02)}")
PY
)
[ -n "$T2" ] || { echo "twintime: no estimate"; exit 4; }
N="ROWS per-forward read, times: R4's half-precision twin (plain LightX2V first + last, 107 frames, the authors' code with the transformer in bfloat16, yyz2-c31u02 CPUs 0,3,32,35), measured: $T2. It stops on Quad's word. Its fp32 partner on yyz2-d26u08 is not changed by it. [Authored by AI]"
echo "$N" > $P/note-twin-time.txt
[ ${#N} -le 890 ] && ttp note "$N"
echo "twintime: $(now) posted: $T2"
