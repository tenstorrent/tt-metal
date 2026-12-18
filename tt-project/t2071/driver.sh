#!/bin/bash
# FastH3 task 2071: detached driver on the project host. It copies the result files that are only on exabox in
# chunks (one lock-wrapped rsync per chunk, so the exabox lock is free between them), checks every copy by size
# and sha256, and only then removes the result folders on exabox with the checked removal script; at the end it
# reads the removal log, df and the folder listing. It stops at the first failed step (a down connection is not
# retried); a rerun resumes: chunks with an .ok file are skipped and rsync skips what is there.
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/data/t2071
K=/home/smarton/fasth3/data/exabox-keep
CONN=tt-project/harness/bin/fasth3-exabox-conn
B=/data/smarton/fasth3
LOG=$T/driver.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
rsh() { timeout 150 ttp lock exabox -- $CONN ssh "$1" < /dev/null; }

# 1. the copy, in chunks of about 60 MB
mkdir -p $T/chunks || exit 1
if [ ! -e $T/chunks/.split ]; then
  python3 - $T <<'PY' || exit 1
import os, sys
T = sys.argv[1]
sizes = {}
for ln in open(T + "/manifest.sizes", errors="replace"):
    if ln.startswith("F "):
        _, s, p = ln.rstrip("\n").split(" ", 2)
        sizes[p] = int(s)
chunk, tot, n = [], 0, 0
def flush():
    global chunk, tot, n
    if chunk:
        open("%s/chunks/c%03d.txt" % (T, n), "w").write("".join(p + "\n" for p in chunk))
        n += 1
    chunk, tot = [], 0
for p in sorted((l.rstrip("\n") for l in open(T + "/cmp.unmatched.txt")), key=lambda p: (sizes[p] > 30e6, p)):
    if tot + sizes[p] > 60e6:
        flush()
    chunk.append(p)
    tot += sizes[p]
flush()
PY
  touch $T/chunks/.split
fi
for c in $T/chunks/c*.txt; do
  [ -e $c.ok ] && continue
  timeout 1500 ttp lock exabox -- bash tt-project/t2071/keep-copy.sh $c >> $LOG 2>&1 < /dev/null; rc=$?
  [ $rc = 0 ] || { say "copy of $(basename $c) failed rc=$rc"; exit $rc; }
  touch $c.ok; say "copied $(basename $c)"
done

# 2. every copy against exabox's manifest
tt-project/harness/bin/fasth3-cpu python3 tt-project/t2071/verify.py $T/manifest.sizes $T/manifest.sha256 \
  $T/cmp.unmatched.txt $K $T/copied.tsv >> $LOG 2>&1 || { say "verify failed: nothing more is removed"; exit 3; }
say "verify ok"

# 3. the earlier removals on exabox must have ended. The file system is slow (trees: 4 h for 19 GiB of small
#    files), so the wait is long: one look every 5 minutes. A busy lock (75, 124) or a connection that is down
#    (255: "not yet" by the route's rule) is looked at again; it ends early when the remote script is gone.
rshr() { # a short remote step that is safe to repeat: up to 12 tries, 5 minutes apart, on 75, 124 or 255
  local i rc
  for i in $(seq 12); do
    rsh "$1"; rc=$?
    [ $rc = 75 ] || [ $rc = 124 ] || [ $rc = 255 ] || return $rc
    sleep 300
  done
  return $rc
}
wait_done() { # $1: text of the DONE line, $2: most looks, $3: pid file of the remote script
  local i out rc gone=0
  for i in $(seq $2); do
    out=$(rsh "d=\$(grep -c 'DONE $1' $B/t2071-rm.log); a=0; kill -0 \$(cat $B/$3 2>/dev/null) 2>/dev/null && a=1; echo LOOK d=\$d a=\$a"); rc=$?
    case "$out" in
      *"LOOK d=0 a=1"*) gone=0 ;;
      *"LOOK d=0 a=0"*) gone=$((gone+1)); [ $gone -ge 2 ] && { say "remote script of $3 is gone with no 'DONE $1'"; return 6; } ;;
      *"LOOK d="*) return 0 ;;
      *) [ $rc = 0 ] || [ $rc = 1 ] || [ $rc = 75 ] || [ $rc = 124 ] || [ $rc = 255 ] || { say "ssh rc=$rc while waiting for 'DONE $1'"; return $rc; } ;;
    esac
    sleep 300
  done
  say "no 'DONE $1' after $2 looks"; return 4
}
wait_done "dit_cache" 288 t2071-rm.pid || exit $?
wait_done "t48 " 144 t2071-rm2.pid || exit $?
say "phases 1 and 2 ended on exabox"

# 4. the result folders (their files are on the host: matched by compare.py or copied and verified above)
if ! rshr "grep -q 'DONE score ' $B/t2071-rm.log" ; then
  rshr "test -e $B/t2071-rm3.pid || { nohup setsid bash $B/t2071-rm2.sh score runs t789 t832 t1029 t1424/in > /dev/null 2>&1 < /dev/null & echo \$! > $B/t2071-rm3.pid; }" || { rc=$?; say "start of phase 3 failed rc=$rc"; exit $rc; }
  say "phase 3 started on exabox"
  sleep 60
  wait_done "score " 144 t2071-rm3.pid || exit $?
fi
say "phase 3 ended on exabox"

# 5. the record, then my own helper files there (the removal log stays)
rshr "cat $B/t2071-rm.log; echo ===DF; date -u +%FT%TZ; df -k /data | tail -1; df -h /data | tail -1; echo ===LS; ls -la $B; echo ===DU; timeout 90 du -sm $B/* 2>/dev/null | sort -rn | head -40; echo ===END" > $T/final.txt.new 2>> $LOG || { rc=$?; say "final read failed rc=$rc"; exit $rc; }
grep -q '^===END' $T/final.txt.new || { say "final read incomplete"; exit 5; }
mv $T/final.txt.new $T/final.txt
rshr "rm -f $B/t2071-manifest.sizes $B/t2071-manifest.sha256 $B/t2071-manifest.err $B/t2071-manifest.done $B/t2071-manifest.pid $B/t2071-manifest.sh $B/t2071-rm.sh $B/t2071-rm2.sh $B/t2071-rm.pid $B/t2071-rm2.pid $B/t2071-rm3.pid; ls $B | grep -c t2071" >> $LOG
say "driver done"
