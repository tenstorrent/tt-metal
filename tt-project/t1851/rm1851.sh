# rm1851.sh <folder>: removal of task 1851's own staging folder under the rule of message 5106.
D=$1
case "$D" in /mnt/raid/smarton/fasth3-*/t1851) ;; *) echo "refused: $D"; exit 9;; esac
test -d "$D" || { echo "GONE already: $D"; exit 0; }
test -L "$D" && { echo "refused: the folder itself is a link"; exit 9; }
me=$(id -un)
foreign=$(find "$D" -xdev ! -user "$me" -print -quit | wc -l)
mounts=$(findmnt -rn -o TARGET | grep -c "^$D")
links=$(find "$D" -xdev -type l | wc -l)
pl=$(pgrep -af "$D"); pl=$(printf '%s\n' "$pl" | grep -v "bash -s -- $D\$")   # all but this script's own shells (bash -s -- <folder>)
[ -n "$pl" ] && echo "$pl" | cut -c1-200 | head -5
procs=$(printf '%s' "$pl" | grep -c .)
open=$(lsof -u "$me" 2>/dev/null | grep -c "$D")
echo "check $D: foreign-owned $foreign, mount points $mounts, symlinks $links, processes naming it $procs, own open files $open"
[ "$foreign" = 0 ] && [ "$mounts" = 0 ] && [ "$procs" = 0 ] && [ "$open" = 0 ] || { echo "KEPT: a check failed"; exit 3; }
find "$D" -xdev -type l -delete            # the links themselves, never their targets
left=$(find "$D" -xdev -type l | wc -l); [ "$left" = 0 ] || { echo "KEPT: $left links left"; exit 3; }
rm -rf --one-file-system "$D"; test -e "$D" && { echo "KEPT: removal incomplete"; exit 4; }
echo "REMOVED $D"; df -h /mnt/raid | tail -1
