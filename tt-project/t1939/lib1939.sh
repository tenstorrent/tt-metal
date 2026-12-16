# Task 1939 (from task 1944), shared part: fed through stdin (ssh <box> 'bash -s' < script). Read-only.
# The folder is named here, never on a command line, so this script's own shell is no "use".
F=/mnt/raid/smarton/fasth3-t1792
FX='/mnt/raid/smarton/fasth3-t179[2]'   # same path as a pattern that does not match its own grep
usecheck() {  # prints USE lines; returns the number of hits. Never reads a process's environment.
  local hits=0 out
  out=$(find /proc/[0-9]*/cwd /proc/[0-9]*/exe -maxdepth 0 -lname "$F*" -printf 'USE link %p -> %l\n' 2>/dev/null | head -20)
  [ -n "$out" ] && { echo "$out"; hits=$((hits+$(echo "$out" | wc -l))); }
  out=$(find /proc/[0-9]*/fd -maxdepth 1 -type l -lname "$F*" -printf 'USE fd %p -> %l\n' 2>/dev/null | head -20)
  [ -n "$out" ] && { echo "$out"; hits=$((hits+$(echo "$out" | wc -l))); }
  out=$(grep -a -l -e "$FX" /proc/[0-9]*/cmdline 2>/dev/null | head -20)
  if [ -n "$out" ]; then
    for c in $out; do p=${c%/cmdline}; echo "USE cmdline pid=${p#/proc/} user=$(stat -c %U "$p" 2>/dev/null) cmd=$(tr '\0' ' ' < "$c" 2>/dev/null | cut -c1-240)"; hits=$((hits+1)); done
  fi
  out=$(grep -l -F -e "$F/" /proc/[0-9]*/maps 2>/dev/null | head -20)
  [ -n "$out" ] && { echo "$out" | sed 's/^/USE maps /'; hits=$((hits+$(echo "$out" | wc -l))); }
  local n=0 ro=0 p
  for p in /proc/[0-9]*; do n=$((n+1)); [ -r "$p/cwd" ] && readlink "$p/cwd" >/dev/null 2>&1 && ro=$((ro+1)); done
  echo "use check: hits=$hits procs=$n cwd-readable=$ro; accounts of the rest (command lines read only): $(for p in /proc/[0-9]*; do readlink "$p/cwd" >/dev/null 2>&1 || stat -c %U "$p" 2>/dev/null; done | sort | uniq -c | sort -rn | head -6 | awk '{printf "%s=%s ", $2, $1}')"
  return $hits
}
outside_links() {  # $1 = direct | full ; prints "name<TAB>target" of symlinks whose target is outside F
  local l t r
  find "$F" -xdev -type l -print0 2>/dev/null | while IFS= read -r -d '' l; do
    t=$(readlink -- "$l")
    if [ "$1" = direct ]; then
      case "$t" in /*) r=$(realpath -ms -- "$t");; *) r=$(realpath -ms -- "$(dirname -- "$l")/$t");; esac
    else
      r=$(readlink -m -- "$l")
    fi
    case "$r" in "$F"|"$F"/*) ;; *) printf '%s\t%s\n' "${l#$F/}" "$t";; esac
  done
}
folder_facts() {
  echo "folder: $(stat -c '%F %A %U:%G' "$F" 2>&1); realpath=$(realpath "$F" 2>&1); parents: $(stat -c '%n %A %U' /mnt/raid /mnt/raid/smarton 2>&1 | tr '\n' ' ')"
  echo "not owned by smarton: $(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)"
  echo "mount points at or under it: $(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)"
  local d0; d0=$(stat -c %d "$F")
  echo "entries on another device: $(find "$F" ! -type l -exec stat -c '%d' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | wc -l)"
  echo "entries: $(find "$F" -xdev 2>/dev/null | wc -l) symlinks: $(find "$F" -xdev -type l 2>/dev/null | wc -l)"
}
