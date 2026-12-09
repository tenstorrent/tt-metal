# read-only: processes with a chip open or in Quad's tray-reliability unit (task 1551)
date '+%H:%M:%S %Z'
n=0
for d in /proc/[0-9]*; do
  p=${d#/proc/}
  cg=$(tr '\n' ' ' < $d/cgroup 2>/dev/null)
  chip=0; ls -l $d/fd 2>/dev/null | grep -q '/dev/tenstorrent' && chip=1
  tr=0; case "$cg" in *tray-reliability*) tr=1;; esac
  [ $chip = 1 ] || [ $tr = 1 ] || continue
  n=$((n+1)); [ $n -gt 14 ] && continue
  rss=$(awk '/^VmRSS:/{print int($2/1024)}' $d/status 2>/dev/null)
  echo "pid=$p comm=$(cat $d/comm 2>/dev/null) chip=$chip tr=$tr rssM=$rss ni=$(awk '{print $19}' $d/stat 2>/dev/null) cwd=$(readlink $d/cwd) exe=$(readlink $d/exe) cg=$(echo "$cg" | cut -c1-90) cmd=$(tr '\0' ' ' < $d/cmdline | cut -c1-110)"
done
echo "count=$n"
uptime | sed 's/.*load/load/'
