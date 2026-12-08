# Task 1469: a read-only look at a box for anything that is not ours. Run from blx04 as: ssh BOX bash -s < busy1469.sh
# or on the box by the job's own watchdog. Prints up to 6 lines and always exits 0. Lines that keep us off the box:
#   quad soak: ...            (Quad's tray soak: unit tray-reliability.service or reliability.sh; stop at once)
#   other FastH3 render: ...  (another of our reference renders runs on the box; a folder alone is no sign)
#   tray test sign: ...       (tt-smi, pytest, burnin, stress-ng: the render leaves at its next saved forward)
#   process not ours: ...     (over 4 GB of memory, or over 100 % cpu and not an archive or copy tool: seen twice
#                              30 s apart it stops the render at once; a warmed serving worker reads like this)
# Lines that only inform (prefix "info:"), learnt from task 1437's three yields on yyz2-d26u02 (12-07):
#   info: our scoring ...     (fasth3-score's processes under /mnt/raid/smarton/fasth3-score, nice 19)
#   info: broker validator ...(tt-device-broker's run_cluster_validation: the box's own periodic check, minutes long)
# An archive or copy tool (gzip, tar, rsync ...) on cpu alone is not a sign (12-07 10:39 PST: Quad's log archive).
T=/mnt/raid/smarton/fasth3-t1469
systemctl is-active --quiet tray-reliability.service 2> /dev/null && echo "quad soak: unit tray-reliability.service is active"
ps -eo pid,pcpu,rss,user,args --sort=-rss | awk -v own="$T" '
  NR > 1 && index($0, own) == 0 && $5 !~ /weka/ && $5 !~ /^(awk|ps)$/ {
    name = $5; sub(/.*\//, "", name); kind = ""
    if ($0 ~ /reliability\.sh/) kind = "quad soak"
    else if ($0 ~ /\/mnt\/raid\/smarton\/fasth3-score/) { if (!sc++) kind = "info: our scoring"; else next }
    else if ($0 ~ /run_cluster_validation/) { if (!va++) kind = "info: broker validator"; else next }
    else if ($0 ~ /ref14[0-9][0-9]\.py/) kind = "other FastH3 render"
    else if ($0 ~ /tt-smi|pytest|burnin|stress-ng/) kind = "tray test sign"
    else if ($3 > 4194304) kind = "process not ours"
    else if ($2 > 100 && name !~ /^(gzip|pigz|tar|xz|zstd|bzip2|zip|rsync|scp|sftp-server|sshd|cp|dd|find|du|sha256sum|md5sum|journalctl|logrotate)$/) kind = "process not ours"
    if (kind == "") next
    printf "%s: pid %s, %s %% cpu, %d GB, user %s, %s\n", kind, $1, $2, $3 / 1048576, $4, substr($5 " " $6 " " $7, 1, 80)
    if (++n >= 5) exit
  }'
exit 0
