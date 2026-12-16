F="$1"
echo "host=$(hostname) folder=$F $(date -u +%FT%TZ)"
n=0; ro=0
for p in /proc/[0-9]*; do
  n=$((n+1))
  c=$(readlink "$p/cwd" 2>/dev/null); e=$(readlink "$p/exe" 2>/dev/null); a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  [ -n "$c" ] && ro=$((ro+1))
  fd=""
  for l in "$p"/fd/*; do t=$(readlink "$l" 2>/dev/null); case "$t" in "$F"|"$F"/*) fd="$t"; break;; esac; done
  case "$c|$e|$a|$fd" in *"$F"*) echo "USE pid=${p#/proc/} user=$(stat -c %U "$p" 2>/dev/null) cwd=$c exe=$e fd=$fd cmd=$(echo "$a" | cut -c1-300)";; esac
done
echo "procs=$n cwd-readable=$ro"
echo "== not owned by smarton"; find "$F" -xdev ! -user smarton -print 2>&1 | head -5
echo "== mount points"; awk -v f="$F" '$5==f || index($5, f"/")==1 {print $5}' /proc/self/mountinfo | head -5
echo "== dev change (non -xdev dirs)"; d0=$(stat -c %d "$F"); find "$F" -type d ! -type l -exec stat -c '%d %n' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | head -5
echo "== symlinks out"; find "$F" -xdev -type l -printf '%p\t%l\n' 2>/dev/null | while IFS="$(printf '\t')" read -r l t; do r=$(readlink -m "$l" 2>/dev/null) || r=$(readlink -f "$l"); case "$r" in "$F"|"$F"/*) ;; *) echo "$l -> $t";; esac; done > /dev/shm/.sl.$$ 2>/dev/null || true
wc -l < /dev/shm/.sl.$$; head -8 /dev/shm/.sl.$$ | cut -c1-220; rm -f /dev/shm/.sl.$$
echo "== symlinks total"; find "$F" -xdev -type l | wc -l
