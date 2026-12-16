# Task 1945 structure check of our own folders. Read only. Run: ssh <box> 'sh -s <folder> ...' < struct1945.sh
echo "host=$(hostname) $(date -u +%FT%TZ)"
for F in "$@"; do
  echo "=== $F"
  [ -d "$F" ] && [ ! -L "$F" ] || { echo "not a plain directory"; continue; }
  echo "owner=$(stat -c '%U dev=%d' "$F") files=$(find "$F" -xdev -type f | wc -l) dirs=$(find "$F" -xdev -type d | wc -l) symlinks=$(find "$F" -xdev -type l | wc -l) other=$(find "$F" -xdev ! -type f ! -type d ! -type l | wc -l)"
  echo "not owned by smarton: $(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)"
  echo "unreadable dirs: $(find "$F" -xdev -type d ! -readable 2>/dev/null | wc -l)"
  echo "mount points at or under it: $(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)"
  d0=$(stat -c %d "$F"); echo "dirs on another device: $(find "$F" -type d -exec stat -c '%d %n' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | wc -l)"
  echo "hard-linked files (links>1): $(find "$F" -xdev -type f -links +1 | wc -l)"
  echo "symlinks whose own target is outside (one hop):"
  find "$F" -xdev -type l -printf '%p\t%l\n' 2>/dev/null | while IFS="$(printf '\t')" read -r l t; do
    case "$t" in /*) r=$(realpath -m -s "$t");; *) r=$(realpath -m -s "$(dirname "$l")/$t");; esac
    case "$r" in "$F"|"$F"/*) ;; *) echo "  ${l#$F/} -> $t";; esac
  done | cut -c1-200 | head -30
  echo "size by top entry:"; (cd "$F" && timeout 150 du -x -s -BM -- * .[!.]* 2>/dev/null | sort -rn | head -24 | tr '\n' ';'); echo
done
echo "=== links into fasth3-t1841 from our other folders"
for d in /home/smarton/fasth3-t1870 /home/smarton/fasth3-t1876 /home/smarton/fasth3-t1917 /home/smarton/fasth3-t1895 /mnt/raid/smarton/fasth3-t1895 /home/smarton/fasth3-d26u08 /mnt/raid/smarton/fasth3-d26u08 /home/smarton/fasth3-score; do
  [ -e "$d" ] || { echo "  (no $d)"; continue; }
  c=$(timeout 100 find "$d" -xdev -type l -lname '*fasth3-t1841*' 2>/dev/null | wc -l); echo "  $d: $c"
  timeout 100 find "$d" -xdev -type l -lname '*fasth3-t1841*' -printf '    %p -> %l\n' 2>/dev/null | head -12 | cut -c1-220
done
echo "=== our folders in home"; ls -d /home/smarton/fasth3-* 2>/dev/null | tr '\n' ' '; echo
df -h /home/smarton | tail -1
echo "== end"
