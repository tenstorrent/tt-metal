# read-only inventory of the shared account on the box: names and sizes only, depth 2 at most
set -u
echo "== host $(hostname) at $(date -u +%FT%TZ) user $(id -un) home $HOME"
echo "== df"; df -h "$HOME" /mnt/raid 2>&1
echo "== home ls -la"; ls -la "$HOME" 2>&1
echo "== home du depth 1 (-x)"; timeout 120 du -x -sh "$HOME"/.[!.]* "$HOME"/* 2>/dev/null | sort -k2
echo "== raid ls -la"; ls -la /mnt/raid/smarton 2>&1
echo "== raid du depth 1"; timeout 240 du -x -sh /mnt/raid/smarton/.[!.]* /mnt/raid/smarton/* 2>/dev/null | sort -k2
echo "== raid depth 2 names"; timeout 60 find /mnt/raid/smarton -xdev -mindepth 2 -maxdepth 2 -printf '%M %u %s %TY-%Tm-%Td %p\n' 2>/dev/null | sort -k5 | head -300
echo "== /mnt/raid top"; ls -la /mnt/raid 2>&1
echo "== processes of this account"; ps -u "$(id -un)" -o pid,ppid,lstart,etime,args --sort=start_time 2>&1 | cut -c1-260
echo "== tmp/var-tmp/shm owned by this account"; for d in /tmp /var/tmp /dev/shm; do find "$d" -xdev -maxdepth 1 -user "$(id -un)" -printf '%M %s %TY-%Tm-%Td %p\n' 2>/dev/null | head -50; done
echo "== crontab"; crontab -l 2>&1 | sed 's/=.*/=<value hidden>/' | head -20
echo "== systemd user units"; systemctl --user list-units --type=service,timer --no-pager 2>&1 | head -20
echo "== fasth3 names at depth<=3 on raid"; find /mnt/raid/smarton -xdev -maxdepth 3 -iname '*fasth3*' 2>/dev/null | head
echo "== ltx-server-deploy checkouts at depth<=4 on raid"; find /mnt/raid/smarton -xdev -maxdepth 4 -name 'ltx-server-deploy*' 2>/dev/null | head
echo "== end"
