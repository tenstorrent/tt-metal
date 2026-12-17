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

# 3. the earlier removals on exabox must have ended (one look a minute at most)
wait_done() { # $1: text of the DONE line, $2: most looks
  local i out rc
  for i in $(seq $2); do
    out=$(rsh "grep -c 'DONE $1' $B/t2071-rm.log"); rc=$?
    [ $rc = 0 ] && [ "${out:-0}" -ge 1 ] && return 0
    # 75 or 124: the exabox lock is busy, look again; another code (255: the connection) ends the driver
    [ $rc = 0 ] || [ $rc = 1 ] || [ $rc = 75 ] || [ $rc = 124 ] || { say "ssh rc=$rc while waiting for 'DONE $1'"; return $rc; }
    sleep 60
  done
  say "no 'DONE $1' after $2 looks"; return 4
}
wait_done "dit_cache" 150 || exit $?
wait_done "t48 " 60 || exit $?
say "phases 1 and 2 ended on exabox"

# 4. the result folders (their files are on the host: matched by compare.py or copied and verified above)
if ! rsh "grep -q 'DONE score ' $B/t2071-rm.log" ; then
  rsh "test -e $B/t2071-rm3.pid || { nohup setsid bash $B/t2071-rm2.sh score runs t789 t832 t1029 t1424/in > /dev/null 2>&1 < /dev/null & echo \$! > $B/t2071-rm3.pid; }" || { rc=$?; say "start of phase 3 failed rc=$rc"; exit $rc; }
  say "phase 3 started on exabox"
  sleep 60
  wait_done "score " 120 || exit $?
fi
say "phase 3 ended on exabox"

# 5. the record, then my own helper files there (the removal log stays)
rsh "cat $B/t2071-rm.log; echo ===DF; date -u +%FT%TZ; df -k /data | tail -1; df -h /data | tail -1; echo ===LS; ls -la $B; echo ===END" > $T/final.txt 2>> $LOG || { rc=$?; say "final read failed rc=$rc"; exit $rc; }
grep -q '^===END' $T/final.txt || { say "final read incomplete"; exit 5; }
rsh "rm -f $B/t2071-manifest.sizes $B/t2071-manifest.sha256 $B/t2071-manifest.err $B/t2071-manifest.done $B/t2071-manifest.pid $B/t2071-manifest.sh $B/t2071-rm.sh $B/t2071-rm2.sh $B/t2071-rm.pid $B/t2071-rm2.pid $B/t2071-rm3.pid; ls $B | grep -c t2071" >> $LOG 2>&1
say "driver done"
