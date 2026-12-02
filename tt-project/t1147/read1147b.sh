#!/bin/bash
# t1147: the second disk read (13:52 PST 12-02; new files since 12:43 PST). Read-only: deletes nothing, edits nothing.
# Run through fasth3-cpu. One folder a du call, each under `timeout 120`; a timeout is 'unknown' (rc 124).
# Per first-level folder of the data folder, of tt-project/worktrees and for fasth3/private:
#   du.tsv    folder, bytes (du -x, its own total), du rc, seconds
#   du-d1.raw the du -d1 lines (second level) of the data folders
#   new.raw   files whose inode changed after 11:40 PST (ctime, so copies with old mtimes count):
#             512-byte blocks, bytes, link count, ctime, path
D=/home/smarton/fasth3/data
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees
P=/home/smarton/fasth3/private
T=/home/smarton/fasth3/tt-metal/tt-project/t1147/read-1202-1352
mkdir -p "$T"
touch -d '2026-12-02 20:43:00 UTC' "$T/ref-1140"
: > "$T/du.tsv"; : > "$T/du-d1.raw"; : > "$T/new.raw"
start=$(date +%s)
one() { # one <folder> <du depth>
  local f=$1 s out rc b
  s=$(date +%s)
  if [ $(( s - start )) -gt 780 ]; then printf '%s\tnot-read\t-\t0\n' "$f" >> "$T/du.tsv"; return; fi
  out=$(timeout 120 du -x -B1 -d"$2" "$f" 2>/dev/null); rc=$?
  [ "$2" = 1 ] && printf '%s\n' "$out" >> "$T/du-d1.raw"
  b=$(printf '%s\n' "$out" | tail -1 | cut -f1)
  [ "$rc" = 124 ] && b=unknown
  printf '%s\t%s\t%s\t%s\n' "$f" "$b" "$rc" "$(( $(date +%s) - s ))" >> "$T/du.tsv"
  timeout 120 find "$f" -xdev -type f -cnewer "$T/ref-1140" -printf '%b\t%s\t%n\t%C@\t%p\n' >> "$T/new.raw" 2>/dev/null
  [ $? = 124 ] && printf '%s\tfind-timeout\n' "$f" >> "$T/du.tsv"
}
# newest first, so the folders that grew are read before the time cap
for f in $(ls -t "$D"); do one "$D/$f" 1; done
for f in $(ls -t "$W"); do one "$W/$f" 0; done
one "$P" 1
echo "read rc=0 secs=$(( $(date +%s) - start )) $(TZ=America/Los_Angeles date '+%F %T %Z') free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)G" > "$T/done"
