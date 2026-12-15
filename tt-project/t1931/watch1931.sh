#!/bin/bash
# t1931: wait for a route window to yyz2-d30u08, then bring the rc file, the log and the row files of broker
# job 494 (tag two) into tt-project/t1931/fetch-two. One ssh connection at a time, a try about every 60 s,
# BatchMode, ConnectTimeout 8; no tunnel, login or key of our own. A cut file is kept (<name>.part) and the
# next try goes on from its last byte; every file is sha256-checked against the box. On the box it reads
# only, but for the cmp-*.txt files it writes in our own folder there (t1931/out/two). It ends by itself:
# fetch-two/DONE once every file is whole, or fetch-two/GAVE-UP at the end time (WATCH1931_S, 10 h).
set -u
# WATCH1931_TEST=1 with WATCH1931_T and WATCH1931_F: a dry run against a local folder, no ssh, collect or commit
R=/home/smarton/fasth3/tt-metal; Q=$R/tt-project/t1931; F=${WATCH1931_F:-$Q/fetch-two}; H=$R/tt-project/harness
B=yyz2-d30u08; T=${WATCH1931_T:-/mnt/raid/smarton/fasth3-d30u08}; O=$T/t1931/out/two; RCF=$T/t1931/rc/two
PY=${WATCH1931_PY:-$T/venv/bin/python}; C=$T/t1931/bin/cmp1931.py
END=$(($(date +%s) + ${WATCH1931_S:-36000}))
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$B")
[ -z "${WATCH1931_TEST:-}" ] || SSH=(bash -c)
NAP=${WATCH1931_NAP:-60}
JOB=$(cat "$Q/broker/two.job" 2>/dev/null || cat "$Q/broker/two.job.last" 2>/dev/null || echo 494)
cd "$R" || exit 2
mkdir -p "$F"
rm -f "$F/DONE" "$F/GAVE-UP"
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S') PST $*"; }

# The part that runs on the box, in one connection: the compare of the arms (kept in our folder there once
# the job has its rc file), then one line a file with its sha256 and size.
cat > "$F/remote.sh" <<'EOF'
O=$1; RCF=$2; PY=$3; C=$4; JOB=$5
echo "MANIFEST-BEGIN $(date -u +%FT%TZ)"
if [ -f "$RCF" ]; then echo "RCFILE $(tr '\n' ' ' < "$RCF" | cut -c1-200)"; else echo "RCFILE missing"; fi
echo "STATUS-BEGIN"; timeout 20 tt-device-mcp status -j "$JOB" 2>&1 | head -12 | cut -c1-300; echo "STATUS-END"
echo "LS-BEGIN"; ls -l "$O" 2>&1 | head -90 | cut -c1-200; echo "LS-END"
for p in "off on" "off off2" "on off2"; do
  a=${p% *}; b=${p#* }; f=$O/cmp-$a-$b.txt
  if [ ! -s "$f" ] || [ ! -f "$RCF" ] || [ "$O/rows.jsonl" -nt "$f" ]; then
    { timeout 100 nice -n 19 "$PY" "$C" "$O" "$a" "$b" 2>&1 | tail -n 400; echo "cmp rc ${PIPESTATUS[0]}"; } > "$f.part"
    mv "$f.part" "$f"
  fi
done
# a short excerpt of each arm's own log (stage, skip, PERF and error lines): the whole logs stay on the box
for l in "$O"/*.log; do
  [ -f "$l" ] && [ "$l" != "$O/job.log" ] || continue
  x=$O/excerpt-$(basename "$l" .log).txt
  grep -n -i -E "T1908|T1931|lowres|low-res|upscal|refine|handoff|skip|fall back|WARNING|ERROR|Traceback|PERF|t_factor" "$l" | cut -c1-360 | head -n 500 > "$x.part"
  mv "$x.part" "$x"
done
for f in "$RCF" "$O/job.log" "$O/rows.jsonl" "$O"/cmp-*.txt "$O"/excerpt-*.txt "$O"/*/points.jsonl; do
  [ -f "$f" ] || continue
  s=$(stat -c %s "$f")
  [ "$s" -le 200000000 ] || { echo "SKIP over 200 MB: $f $s"; continue; }
  case $f in
    "$RCF") n=rc-two.txt ;;
    */points.jsonl) n=points-$(basename "$(dirname "$f")").jsonl ;;
    *) n=$(basename "$f") ;;
  esac
  echo "FILE $(sha256sum < "$f" | cut -d' ' -f1) $s $n $f"
done
echo "MANIFEST-END"
EOF

manifest() { # one connection; the list counts only with its end line
  timeout 420 "${SSH[@]}" "bash -s -- '$O' '$RCF' '$PY' '$C' '$JOB'" < "$F/remote.sh" > "$F/manifest.part" 2> "$F/manifest.err" || return 1
  grep -q '^MANIFEST-END$' "$F/manifest.part" || return 1
  mv "$F/manifest.part" "$F/manifest.txt"
  say "window: list taken, $(grep -c '^FILE ' "$F/manifest.txt") files, $(grep '^RCFILE' "$F/manifest.txt")"
}

fetch() { # <sha> <size> <local name> <path on the box>; 0 whole, 1 cut (kept), 2 changed on the box
  local sha=$1 size=$2 lf=$F/$3 rp=$4 have
  [ -f "$lf" ] && [ "$(sha256sum < "$lf" | cut -d' ' -f1)" = "$sha" ] && return 0
  rm -f "$lf"
  have=$(stat -c %s "$lf.part" 2>/dev/null || echo 0)
  if [ "$have" -lt "$size" ]; then
    timeout 300 "${SSH[@]}" "tail -c +$((have + 1)) '$rp'" >> "$lf.part" 2>> "$F/fetch.err"
    have=$(stat -c %s "$lf.part" 2>/dev/null || echo 0)
    [ "$have" -ge "$size" ] || { [ "$have" -gt 0 ] && say "cut: $3 has $have of $size bytes, kept"; return 1; }
  fi
  if [ "$have" = "$size" ] && [ "$(sha256sum < "$lf.part" | cut -d' ' -f1)" = "$sha" ]; then
    mv "$lf.part" "$lf"
    say "whole: $3 $size bytes sha256 ${sha:0:12}"
    return 0
  fi
  say "changed on the box: $3 (have $have, listed $size): the list is taken again"
  rm -f "$lf.part"
  return 2
}

step() { # 0: every file whole; 1: not yet
  [ -s "$F/manifest.txt" ] || manifest || return 1
  local sha size name path left=0
  while read -r _ sha size name path; do
    fetch "$sha" "$size" "$name" "$path" < /dev/null
    case $? in
      0) ;;
      2) rm -f "$F/manifest.txt"; return 1 ;;
      *) left=1; break ;;
    esac
  done < <(grep '^FILE ' "$F/manifest.txt")
  [ $left = 0 ]
}

say "watcher starts: job $JOB, a try about every 60 s until $(TZ=America/Los_Angeles date -d "@$END" '+%m-%d %H:%M') PST"
n=0
while [ "$(date +%s)" -lt "$END" ]; do
  n=$((n + 1))
  if step; then
    say "every file of job $JOB is whole after $n tries"
    # the kit's collect books the box-hours row and the broker record; not needed for the read
    if [ -e "$Q/broker/two.job" ] && [ -z "${WATCH1931_TEST:-}" ]; then
      timeout 240 "$H/templates/broker-box/send.sh" collect "$B" 1931 two "t1931 job two: base LightX2V 2+2 voice clip, split off, on, off again" > "$F/collect.log" 2>&1
      say "collect rc $?"
    fi
    {
      echo "DONE $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S') PST tries $n"
      grep '^RCFILE' "$F/manifest.txt"
      grep '^FILE ' "$F/manifest.txt" | cut -d' ' -f2-4
    } > "$F/DONE.part"
    mv "$F/DONE.part" "$F/DONE"
    # the paths that exist, and broker/two.job, which the collect moves away (tracked: its removal is committed)
    paths=(tt-project/t1931/broker/two.job)
    for p in tt-project/t1931/fetch-two/{DONE,manifest.txt,rc-two.txt,rows.jsonl} tt-project/t1931/fetch-two/cmp-*.txt tt-project/t1931/fetch-two/excerpt-*.txt tt-project/t1931/broker/two.*; do
      [ -e "$p" ] && [ "$p" != tt-project/t1931/broker/two.job ] && paths+=("$p")
    done
    [ -n "${WATCH1931_TEST:-}" ] || "$H/bin/tp-commit" "tt-project: t1931 files of broker job $JOB fetched by the watcher of run 7647

Co-Authored-By: Claude <noreply@anthropic.com>" "${paths[@]}" > "$F/commit.log" 2>&1
    say "commit rc $?"
    exit 0
  fi
  [ $((n % 30)) = 1 ] && say "try $n: not yet ($(tail -n 1 "$F/manifest.err" 2>/dev/null | cut -c1-110))"
  # a window is open while a list exists and a file is cut: go on at once, else wait a minute
  if [ -s "$F/manifest.txt" ] && [ $((n % 5)) != 0 ] && timeout 12 "${SSH[@]}" true 2>/dev/null; then sleep 3; else sleep "$NAP"; fi
done
say "end time reached after $n tries: no whole copy"
echo "GAVE-UP $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S') PST tries $n" > "$F/GAVE-UP"
exit 4
