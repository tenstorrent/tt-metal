# t1666: read-only look at a lane folder (arg: folder). No change.
T=$1; cd $T || exit 3
echo "load $(cut -d' ' -f1-3 /proc/loadavg); job.lock $(flock -n job.lock true && echo free || echo held)"
for f in DONE-stage1603 DONE-stage1612 DONE-stage1637 DONE-stage1653 DONE-stage1631 DONE-stage1648 DONE-stage1617 DONE-stage1634; do [ -e $f ] && { echo "== $f ($(wc -l < $f) lines)"; head -n 6 $f | cut -c1-12,65-140; }; done
echo "== bin"; for f in bin/job*.sh*; do echo "$(sha256sum < $f | cut -c1-12) $f old=$(grep -c "trap 'true' TERM HUP INT" $f) stopf=$(grep -c T1205_STOP_FILE $f)"; done
echo "== in"; for f in in/drive*.py in/prof*.py; do [ -e $f ] && echo "$(sha256sum < $f | cut -c1-12) $f stopf=$(grep -c T1205_STOP_FILE $f)"; done
echo "== 1634/1656"; ls -d tree-941295c29c7f t1634c t1656 tmp/stage1634c in/*1634* in/*spike* bin/*1634* bin/*1656* 2> /dev/null | tr '\n' ' '; echo
echo "tasks: $(ls tasks 2> /dev/null | grep -c 1634c) env files; jobs k1634*: $(ls -d jobs/k1634* 2> /dev/null | wc -l); out fl1634*: $(ls -d out/fl1634* 2> /dev/null | wc -l)"
echo "== factor"; find cache -maxdepth 4 -name '*factor*' 2> /dev/null | head -n 8
echo "== procs"; pgrep -u $(id -u) -af 'job1[0-9]+\.sh|pytest' | cut -c1-120 | head -n 6
