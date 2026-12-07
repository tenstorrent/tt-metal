# Task 1438: a read-only look at a box for anything that is not ours. Run from blx04 as: ssh BOX bash -s < busy1438.sh
# Prints up to 3 lines and always exits 0:
#   other FastH3 render folder: ...   (another of our renders is on the box)
#   tray test sign: ...               (tt-smi, pytest, burnin, stress-ng: the render leaves at its next saved forward)
#   process not ours: ...             (over 4 GB of memory, or over 100 % cpu and not an archive or copy tool: the
#                                      guard looks again 30 s later and, if it is still there, stops the render at once)
# An archive or copy tool (gzip, tar, rsync ...) on cpu alone is not a sign: on 12-07 10:39 PST Quad's log archive
# (gzip, 101 % cpu, 0 GB) stopped the render under the first version of this look.
T=/home/smarton/fasth3-ref1438
ls -d /home/smarton/fasth3-ref* 2> /dev/null | grep -v "^$T\$" | sed 's/^/other FastH3 render folder: /'
ps -eo pid,pcpu,rss,user,args --sort=-rss | awk -v own="$T" '
  NR > 1 && index($0, own) == 0 && $5 !~ /weka/ && $5 !~ /^(awk|ps)$/ {
    name = $5; sub(/.*\//, "", name); kind = ""
    if ($0 ~ /tt-smi|pytest|burnin|stress-ng/) kind = "tray test sign"
    else if ($3 > 4194304) kind = "process not ours"
    else if ($2 > 100 && name !~ /^(gzip|pigz|tar|xz|zstd|bzip2|zip|rsync|scp|sftp-server|sshd|cp|dd|find|du|sha256sum|md5sum|journalctl|logrotate)$/) kind = "process not ours"
    if (kind == "") next
    printf "%s: pid %s, %s %% cpu, %d GB, user %s, %s\n", kind, $1, $2, $3 / 1048576, $4, substr($5 " " $6 " " $7, 1, 80)
    if (++n >= 3) exit
  }'
exit 0
