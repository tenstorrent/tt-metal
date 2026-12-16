# read-only end-of-task check on yyz2-c21u08 (rule of message id 5106)
R=/mnt/raid/smarton
echo "DF $(df -BG --output=avail /mnt/raid | tail -1)"
echo "PROCS:"; pgrep -u "$(id -un)" -af 'ref1940|rec1940|rig1940|fasth3-t1940|fasth3-t1936|/t1940/|/t1936/' | grep -v 'pgrep\|bash -s' | cut -c1-200
F=$R/fasth3-t1936/v1t.safetensors
echo "FILE: $(stat -c '%h links inode %i %s B' "$F" 2>&1)"
echo "SAMEFILE:"; timeout 120 find $R -xdev -maxdepth 7 -samefile "$F" 2>/dev/null
echo "LINKS-INTO:"; timeout 120 find $R -xdev -maxdepth 7 -type l \( -lname '*fasth3-t1936*' -o -lname '*fasth3-t1940*' -o -lname '*fasth3-c21u08/t1940*' -o -lname '*fasth3-c21u08/t1936*' \) -printf '%p -> %l\n' 2>/dev/null | head -20
for d in $R/fasth3-t1936 $R/fasth3-t1940 $R/fasth3-c21u08/t1940 $R/fasth3-c21u08/t1936; do
  [ -e "$d" ] || { echo "DIR $d: absent"; continue; }
  echo "DIR $d: $(timeout 100 du -sxBM "$d" 2>/dev/null | cut -f1) files $(find "$d" -xdev | wc -l) notmine $(find "$d" -xdev ! -user "$(id -un)" | wc -l) mountpoint $(mountpoint -q "$d" && echo yes || echo no)"
  echo " symlinks out:"; find "$d" -xdev -type l -printf '%p -> %l\n' | grep -v -- '-> [^/]' | grep -v -- "-> $d" | head -8
  echo " submounts: $(grep -c " $d" /proc/mounts)"
done
echo "LSOF:"; lsof 2>/dev/null | grep -E 'fasth3-t1936|fasth3-t1940|fasth3-c21u08/t19(36|40)' | awk '{print $1,$2,$3,$NF}' | sort -u | head -12
echo "USERS-OF-V1T by env/job files:"; grep -l 'fasth3-t1936' $R/fasth3-c21u08/t19[0-9][0-9]/*.env $R/fasth3-c21u08/t19[0-9][0-9]/*.sh $R/fasth3-c21u08/t19[0-9][0-9]/*/*.env 2>/dev/null | head -12
echo END
