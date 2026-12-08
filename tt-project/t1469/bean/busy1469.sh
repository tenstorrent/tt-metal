# Task 1469: a read-only look at a box for anything that is not ours. Run from blx04 as: ssh BOX bash -s < busy1469.sh
# or on the box by the job's own watchdog. Prints up to 9 lines and always exits 0. A process is read with its
# ancestors and its working folder. Lines that keep us off the box (go1469.sh starts nothing while one shows):
#   quad soak: ...            (Quad's tray soak: unit tray-reliability.service or reliability.sh; stop at once)
#   serving worker: ...       (ltx_server.worker, sulphur's H3 worker, which runs under the box's broker; stop at once)
#   other FastH3 render: ...  (another of our reference renders runs on the box; a folder alone is no sign)
#   tray test sign: ...       (tt-smi, pytest, burnin, stress-ng outside the user's own folder and outside the broker:
#                              the render leaves at its next saved forward)
#   process not ours: ...     (over 4 GB of memory, or over 100 % cpu and not an archive or copy tool: seen twice
#                              30 s apart it stops the render at once)
# Lines that only inform (prefix "info:"), one per kind. The box became a shared host on 12-08: the harness' checks,
# our scoring, the broker's validator build and FastH3's device tree all run there.
#   info: broker job ...      (a descendant of the broker's server tt_device_mcp.server, a device job of any project:
#                              the watchdog pauses the render while one shows, see watchdog1469.sh)
#   info: our scoring ...     (fasth3-score's processes under /mnt/raid/smarton/fasth3-score, nice 19)
#   info: broker validator ...(run_cluster_validation, fabric-check or the validator's build in tt-device-broker-stage)
#   info: the user's other CPU work ... (a process, or one below a process, of /mnt/raid/smarton, cpu-spill-wrap.sh or
#                              ttp-check: the harness' checks spilled from blx04, builds; 12-08: its pytest is no tray test)
#                              also the wrapper of the harness' own `ttp detach --remote` (user smarton, it reads
#                              /proc/$$/stat) and what runs below it, unless it names tt-smi, burnin or stress-ng:
#                              12-08 06:22 PST such a wrapper of a spilled check, with pytest in its arguments, read
#                              as a tray test sign and the render left after forward 1
# An archive or copy tool (gzip, tar, rsync ...) on cpu alone is not a sign (12-07 10:39 PST: Quad's log archive).
T=/mnt/raid/smarton/fasth3-t1469
systemctl is-active --quiet tray-reliability.service 2> /dev/null && echo "quad soak: unit tray-reliability.service is active"
{ ls -l /proc/[0-9]*/cwd 2> /dev/null | sed -n 's|^.* /proc/\([0-9]*\)/cwd -> \(.*\)$|cwd \1 \2|p'
  ps -eo pid,ppid,pcpu,rss,user:14,args --sort=-rss; } | awk -v own="$T" '
  function kindof(p,    q, d, s, brk, usr) {
    q = p; d = 0; brk = 0; usr = 0
    while (q != "" && q > 1 && d < 15) {
      s = full[q] " " cw[q]
      if (index(s, own)) return "own"
      if (s ~ /reliability\.sh/) return "quad soak"
      if (s ~ /ltx_server\.worker/) return "serving worker"
      if (s ~ /ref14[0-9][0-9]\.py/) return "other FastH3 render"
      if (q != p && s ~ /tt_device_mcp\.server/) brk = 1
      if (s ~ /\/mnt\/raid\/smarton\/|cpu-spill-wrap\.sh|ttp-check/) usr = 1
      if (us[q] == "smarton" && index(full[q], "/proc/$$/stat 2>/dev/null | cut -d") && full[q] !~ /tt-smi|burnin|stress-ng/) usr = 1
      q = pp[q]; d++
    }
    s = full[p] " " cw[p]
    if (s ~ /tt_device_mcp\.server/) return ""
    if (brk) return "info: broker job"
    if (s ~ /\/mnt\/raid\/smarton\/fasth3-score/) return "info: our scoring"
    if (s ~ /run_cluster_validation|tt-device-broker-stage|fabric-check/) return "info: broker validator"
    if (usr) return "info: the user'"'"'s other CPU work"
    if (full[p] ~ /tt-smi|pytest|burnin|stress-ng/) return "tray test sign"
    if (rss[p] > 4194304) return "process not ours"
    if (cpu[p] > 100 && nm[p] !~ /^(gzip|pigz|tar|xz|zstd|bzip2|zip|rsync|scp|sftp-server|sshd|cp|dd|find|du|sha256sum|md5sum|journalctl|logrotate)$/) return "process not ours"
    return ""
  }
  $1 == "cwd" { cw[$2] = $3; next }
  $1 == "PID" { next }
  { n++; pid[n] = $1; pp[$1] = $2; cpu[$1] = $3; rss[$1] = $4; us[$1] = $5; nm[$1] = $6; sub(/.*\//, "", nm[$1])
    a = $6; for (i = 7; i <= NF; i++) a = a " " $i; full[$1] = a }
  END {
    for (k = 1; k <= n; k++) { p = pid[k]
      if (nm[p] ~ /^(awk|gawk|mawk|ps|ls|sed)$/) continue
      kind = kindof(p)
      if (kind == "" || kind == "own") continue
      if (kind ~ /^info: /) { if (seen[kind]++) continue } else if (++nb > 5) continue
      printf "%s: pid %s, %s %% cpu, %d GB, user %s, %s\n", kind, p, cpu[p], rss[p] / 1048576, us[p], substr(full[p], 1, 90)
    }
  }'
exit 0
