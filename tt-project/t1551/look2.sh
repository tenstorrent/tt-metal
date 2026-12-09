# read-only look at a borrowed host (task 1551): no sudo, no chip access, no write
echo "host $(hostname) at $(date -u +%H:%M:%SZ) nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
free -g | sed -n 2p
df -h /mnt/raid | tail -1
echo "ours: $(ls -d /mnt/raid/smarton/fasth3-* 2> /dev/null | tr '\n' ' ')"
echo "raid top: $(ls /mnt/raid/smarton 2> /dev/null | head -40 | tr '\n' ' ')"
echo "weka cores: $(for p in $(pgrep -x wekanode 2> /dev/null | head -40); do awk '{print $39}' /proc/$p/stat 2> /dev/null; done | sort -n | uniq | tr '\n' ' ')"
echo "weka affinity: $(for p in $(pgrep -x wekanode 2> /dev/null | head -40); do taskset -cp $p 2> /dev/null | sed 's/.*: //'; done | sort | uniq -c | tr '\n' ';')"
echo "top by cpu (pid user ni psr pcpu rss_mb comm args):"
ps -eo pid,user:12,ni,psr,pcpu,rss,comm,args --sort=-pcpu --no-headers | head -22 | awk '{printf "%s %s ni=%s cpu%s %s%% %dM %s | ", $1,$2,$3,$4,$5,$6/1024,$7; for(i=8;i<=NF&&i<14;i++) printf "%s ", $i; print ""}' | cut -c1-210
echo "busy cores (>20%, 1 s sample):"
a=$(grep '^cpu[0-9]' /proc/stat | awk '{print $1, $2+$3+$4+$7+$8, $5+$6}'); sleep 1; b=$(grep '^cpu[0-9]' /proc/stat | awk '{print $1, $2+$3+$4+$7+$8, $5+$6}')
paste <(echo "$a") <(echo "$b") | awk '{d=$5-$2; i=$6-$3; if (d+i>0 && d/(d+i)>0.2) printf "%s:%d%% ", substr($1,4), 100*d/(d+i)}'; echo
echo "users with processes: $(ps -eo user --no-headers | sort | uniq -c | sort -rn | head -6 | tr '\n' ';')"
