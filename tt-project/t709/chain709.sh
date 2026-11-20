#!/bin/bash
# t709 chain: one standard 10Eros H3 e2e (run709.sh e2e) on blx06 through its broker, at most 2 tries, then the
# small results come back to blx04 and each clip's sha256 is compared with #702's hifi2 arm (blx06 job 764: same
# clips and seeds, flag unset, on f54355e39aa). Exit 0: the job left its complete marker, 32 chips after it and
# every clip is byte-identical to job 764's. 21: no complete run. 22: complete, but a clip differs. 40: chip drop.
# It waits on the broker most of its life. Safe to rerun from the start: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t709; R2=/home/smarton/fasth3/data/t702
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain709.done; rm -f "$M"
CHAIN_STATE=$D/chain709.state; CHAIN_LOG=$D/chain709.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=90   # refused while another FastH3 job is queued (#707's two arms)
RES=$D/chain709.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
boot() { $CHAIN_SSH 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null | tr -dc 'a-f0-9-'; }
fetch() { # one folder's small results back to blx04 (the raw frames stay on blx06)
  mkdir -p $R/$1
  rsync -a --delete --max-size=20m --exclude=home --exclude='*.npy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
    g14blx06:$R/$1/ $R/$1/ 2>&1 | tail -2
}
job() { # job <key> <name>: 0 when the job left its complete marker
  local key=$1 j=$2 n ok=no t
  chain_job $key $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$key: not submitted"; return 1; }
  fetch out_$j
  [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n boot=$(boot)"
  ttp progress report result --key "t709-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t709: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}

n=$(chips); note "start: blx06 chips $n boot $(boot)"
[ "$n" = "$CHIPS0" ] || { note "STOP: blx06 shows $n chips before any job of mine"; exit 40; }
job e2e.1 e2e || job e2e.2 e2e || { note "e2e never completed"; exit 21; }
# every saved clip against job 764's record of the same clip
python3 - $R/out_e2e $R2/out_hifi2 <<'PY' | tee -a $RES
import json, pathlib, sys
new, ref = map(pathlib.Path, sys.argv[1:3]); bad = n = 0
for f in sorted(new.glob("gen_*.json")):
    a = json.loads(f.read_text())
    if "warm" in a["tag"]:
        continue
    b = json.loads((ref / f.name).read_text()); n += 1
    v, s = a["video_sha256"] == b["video_sha256"], a["audio_sha256"] == b["audio_sha256"]
    bad += not (v and s)
    print(f"sha {a['tag']}: video {'same' if v else 'DIFFERS'} audio {'same' if s else 'DIFFERS'} | wall {a['wall_s']:.2f}s (764: {b['wall_s']:.2f}s)")
print(f"sha summary: {n - bad} of {n} clips byte-identical to job 764")
sys.exit(1 if bad or n != 4 else 0)
PY
[ "${PIPESTATUS[0]}" = 0 ] || { note "complete, but not every clip matches job 764"; exit 22; }
note "chain finished: e2e passed"
