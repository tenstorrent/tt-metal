#!/bin/bash
# Task 1936: the checks before each send to om-f3-gbh02, from the project host, as the serving project asked
# (its note d47fb0cb72c3a90d): (1) its read-only customer-pod check (exit 0 = no customer pods; 1 or 3 = no send),
# with its record kept in our own folder; (2) /health on the box: jobs_running 0, queue_depth 0 and last_gen_end
# null or 600 s or more ago. The sender then runs the occupancy and warm-cover checks itself.
# exit 0: send; 75: not now (one line says why).
BOX=om-f3-gbh02
export TYO2_POD_STATE=/home/smarton/fasth3/data/t1936/tyo2_pods
mkdir -p $TYO2_POD_STATE
p=$(timeout 90 python3 -I /home/smarton/sulphur/ltx-server/tt-project/harness/bin/tyo2_pod_check.py $BOX --no-notify 2>&1 | tail -n 1 | cut -c1-200); rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { echo "PRE_NO pod check rc $rc: $p"; exit 75; }
h=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX 'date +%s; curl -fsS -m 8 http://127.0.0.1:19090/health' 2> /dev/null) || { echo "PRE_NO /health unread"; exit 75; }
python3 -I -c '
import json, sys
lines = sys.argv[1].split("\n", 1)
try:
    now = float(lines[0]); h = json.loads(lines[1])
    jr, qd, lg = h.get("jobs_running"), h.get("queue_depth"), h.get("last_gen_end")
    if type(jr) is not int or type(qd) is not int or not (lg is None or type(lg) in (int, float)):
        raise ValueError
except (ValueError, IndexError, AttributeError):
    print("PRE_NO /health does not read"); sys.exit(75)
age = None if lg is None else now - lg
ok = jr == 0 and qd == 0 and (age is None or age >= 600)
print("%s jobs_running=%d queue_depth=%d last_gen_end=%s" % ("PRE_GO" if ok else "PRE_NO", jr, qd,
      "null" if age is None else "%d s ago" % age))
sys.exit(0 if ok else 75)
' "$h" || exit 75
# (3) the serving project's ErosMax leaf is read through our own symlink folder (leaf302.sh; its note
# 6b9bf5a9e6c42eee: read in place, read only). A real file of ours beside the links, a second leaf folder, a broken
# link or a newer file of theirs is the mismatch sign: nothing more is sent (PRE_STOP).
l=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX 'bash -s check' < "$(dirname "$0")/leaf302.sh" 2> /dev/null | tail -n 1)
case $l in
  "LEAF links=531 real=0 folders=1 broken=0 "*" their_newer=0") ;;
  LEAF*) echo "PRE_STOP $l"; exit 6 ;;
  *) echo "PRE_NO leaf check unread"; exit 75 ;;
esac
echo "PRE_GO pods: $p"
