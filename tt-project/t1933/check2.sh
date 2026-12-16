F="$1"; shift
echo "host=$(hostname) folder=$F $(date -u +%FT%TZ)"
for p in /proc/[0-9]*; do
  c=$(readlink "$p/cwd" 2>/dev/null); e=$(readlink "$p/exe" 2>/dev/null); a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  fd=""
  for l in "$p"/fd/*; do t=$(readlink "$l" 2>/dev/null); case "$t" in "$F"|"$F"/*) fd="$t"; break;; esac; done
  mp=$(grep -m1 -o "$F/[^ ]*" "$p/maps" 2>/dev/null | cut -d/ -f1-6)
  case "$c|$e|$a|$fd|$mp" in *"$F"*) echo "USE pid=${p#/proc/} user=$(stat -c %U "$p" 2>/dev/null) cwd=$c exe=$(echo $e | cut -c1-80) fd=$(echo $fd | cut -c1-90) map=$mp cmd=$(echo "$a" | cut -c1-230)";; esac
done 2>/dev/null | grep -v "cmd=sh -s " | head -12
echo "== not owned by smarton: $(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)"
echo "== mount points under it: $(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)"
echo "== symlinks pointing outside:"
find "$F" -xdev -type l -printf '%p\t%l\n' 2>/dev/null | while IFS="$(printf '\t')" read -r l t; do r=$(readlink -m "$l"); case "$r" in "$F"|"$F"/*) ;; *) echo "${l#$F/} -> $t";; esac; done | cut -c1-170 | head -24
echo "== symlinks total by top dir:"; find "$F" -xdev -type l -printf '%P\n' | cut -d/ -f1 | sort | uniq -c | tr '\n' ' '; echo
echo "== links into it from our other folders:"; for d in "$@"; do find $d -maxdepth 5 -xdev -type l -lname "*fasth3-t1841*" 2>/dev/null; done | grep -v "^$F/" | head -8
echo "== end"
