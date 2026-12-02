#!/bin/bash
# arm1122.sh <chain> <label> <clip name>...: one notify a job as it ends (update of 00:50 PST 12-02: "each remaining arm as its job
# ends"). Waits until the chain has exported after a job (its <chain>.exported marker, newer than this script's start) or has ended
# (<chain>.done), then sends arm1122.py's text: job id and exit, the job's new clips from its records, pairs and crops. CPU only;
# no device call. Launch: ttp detach arm-<chain> --idle-ok "waits on the blx04 broker" -- bash arm1122.sh <chain> <label> <clips>
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
N=$1; LABEL=$2
shift 2
stamp=$D/arm.$N.stamp
touch $stamp
end=$(($(date +%s) + 36000))
while :; do
  [ $D/$N.exported -nt $stamp ] && break
  [ $D/$N.done -nt $stamp ] && break
  [ "$(date +%s)" -ge $end ] && { echo "arm1122 $N: no job of the chain ended within 10 h; no notify sent"; exit 1; }
  sleep 20
done
echo "arm1122 $N: the chain exported or ended at $(TZ=America/Los_Angeles date '+%H:%M PST')"
/home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/arm1122.py $N $LABEL "$@" > $D/arm.$N.notify.txt || { echo "arm1122 $N: no text"; exit 1; }
cat $D/arm.$N.notify.txt
$P/harness/bin/ttp notify --severity normal "$(cat $D/arm.$N.notify.txt)"
echo "arm1122 $N: notify rc=$? at $(TZ=America/Los_Angeles date '+%H:%M PST')"
