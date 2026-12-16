# Task 1945 use check (after task 1933's usecheck.sh and check2.sh). Read only.
# Run: ssh <box> 'sh -s <folder> [<folder> ...]' < use1945.sh
# Reads cwd, exe, command line, open files and maps of every process it may read. Never a process environment.
echo "host=$(hostname) $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)"
me=$$
for F in "$@"; do
  n=0; ro=0; fdro=0; use=0
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    [ "$pid" = "$me" ] && continue
    n=$((n+1))
    c=$(readlink "$p/cwd" 2>/dev/null); e=$(readlink "$p/exe" 2>/dev/null); a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
    [ -n "$c" ] && ro=$((ro+1))
    [ -r "$p/maps" ] && fdro=$((fdro+1))
    case "$a" in "sh -s "*) continue;; esac
    fd=""
    for l in "$p"/fd/*; do t=$(readlink "$l" 2>/dev/null); case "$t" in "$F"|"$F"/*) fd="$t"; break;; esac; done
    mp=$(grep -m1 -o "$F/[^ ]*" "$p/maps" 2>/dev/null)
    case "$c|$e|$a|$fd|$mp" in *"$F"*) use=$((use+1)); echo "USE pid=$pid user=$(stat -c %U "$p" 2>/dev/null) cwd=$c exe=$(echo "$e" | cut -c1-90) fd=$(echo "$fd" | cut -c1-100) map=$(echo "$mp" | cut -c1-100) cmd=$(echo "$a" | cut -c1-240)";; esac
  done 2>/dev/null
  echo "FOLDER $F: use=$use procs=$n cwd-readable=$ro maps-readable=$fdro"
done
echo "== procs by account (count)"; ps -eo user= | sort | uniq -c | sort -rn | head -12 | tr '\n' ';'; echo
echo "== busiest processes (cpu%, account, command)"; ps -eo pcpu=,user=,pid=,args= --sort=-pcpu | head -8 | cut -c1-200
echo "== end"
