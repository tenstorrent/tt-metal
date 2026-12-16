# end-of-task removal of this task's (and task 1936's handed-over) folders on a Beanfield box; rule of message id 5106:
# only listed folders, only own files, no mount point, no link to another place left inside, no open file of anyone.
# usage: bash -s -- <dir>... ; prints one LISTING and one REMOVED or SKIP line per folder, then the free space.
set -u
me=$(id -un)
for d in "$@"; do
  case "$d" in /mnt/raid/smarton/fasth3-t1936|/mnt/raid/smarton/fasth3-t1940|/mnt/raid/smarton/fasth3-c21u08/t1940|/mnt/raid/smarton/fasth3-c21u08/t1936) ;; *) echo "SKIP $d: not on the list"; continue;; esac
  [ -d "$d" ] && [ ! -L "$d" ] || { echo "SKIP $d: absent or a link"; continue; }
  mountpoint -q "$d" && { echo "SKIP $d: a mount point"; continue; }
  [ "$(grep -c " $d" /proc/mounts)" = 0 ] || { echo "SKIP $d: a mount inside"; continue; }
  nm=$(find "$d" -xdev ! -user "$me" | wc -l); [ "$nm" = 0 ] || { echo "SKIP $d: $nm entries not mine"; continue; }
  use=$(lsof 2>/dev/null | grep -c -F "$d/"); [ "$use" = 0 ] || { echo "SKIP $d: $use open files"; continue; }
  echo "LISTING $d ($(find "$d" -xdev | wc -l) entries, 0 not mine, 0 open):"
  ls -la "$d" | head -24
  find "$d" -xdev -type l -lname '/*' ! -lname "$d/*" -printf 'UNLINK %p -> %l\n' -delete
  rm -rf --one-file-system -- "$d"; echo "REMOVED $d rc $? still there: $([ -e "$d" ] && echo yes || echo no)"
done
echo "FREE /mnt/raid $(df -BG --output=avail /mnt/raid | tail -1 | tr -d ' ') at $(TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d')"
