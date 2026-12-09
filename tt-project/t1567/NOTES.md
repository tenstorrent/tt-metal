# t1567: yyz2-d35u08 before its hand-off (account-wide clean-up at sulphur's request)

State after run 5948 (2026-12-08, times EST): **nothing done on the box: ssh to it fails at the route.**

## What was read (records only, on blx04)
- Quad's box-status row (18:24 PST 12-08): `free | no Quad run | MachGen target (user msg #13793): every project stops its own work here`.
- `ttp machines change list yyz2-d35u08` (21:26): open entries are Quad's #7883 (/mnt/raid set-up), tt-buddy's
  #8075 #8086 #8090 #8100 #8115 #8143 #8186 #8310 (device broker), sulphur's #8406 (task 9827 removed the account's
  files in /tmp, /var/tmp, /dev/shm and ~/.local, ~/.ttp-detach at 20:52-20:58). FastH3's own entries
  (7948, 8000, 8073, 8146, 8234, 8250, 8272) are all closed.
- `ttp machines activity yyz2-d35u08`: nothing holds or runs on it; last good logins FastH3 task 1548 18:56,
  sulphur task 9785 19:03, sulphur task 9827 20:52-20:57.
- Task 1548's record (`tt-project/t1548/`): 212 files (1.2G) kept on blx04 under
  `/home/smarton/fasth3/data/t1548-kept/yyz2-d35u08` with equal sha256, `fasth3-dev1452` and `fasth3-score`
  removed by 18:56:02, its own verify clean at 18:56:40. Not re-checked on the box by this run.
- `~/.tt-project/machine-reach.json`: yyz2-d35u08 last reached ok at 21:25:37 (same stamp for yyz2-d26u02, yyz2-b20u20).

## The failure (whole, every try from 21:27 to 21:34, 8 tries, rc 255)
    kex_exchange_identification: Connection closed by remote host
    Connection closed by 127.0.0.1 port 2253
    ssh yyz2-d35u08: route (bridge or tunnel) down: the loopback forward refused the connection; no host-limit backoff
(once: `Connection timed out during banner exchange` / `Connection to 127.0.0.1 port 2253 timed out`)
No pause, hold or guard refused it: the forward on blx04 listens but closes before the ssh banner.

Route evidence: yyz2-d30u08 and yyz2-c31u02 answer through the same bridge (d30u08 also on a fresh connection),
the exabox connection is up. yyz2-d26u02 (port 2254) and yyz2-b20u20 (port 2242) fail the same way: on those two
only a `hostname` route check was tried, nothing was read, nothing removed (coordinator's boundary update, 21:30).
Cause not known: the three MachGen-target boxes tried stopped answering between 21:25:37 and 21:27.

## Nothing changed on the box
No inventory, no removal, no copy, no ledger line, no machine change. `/home/smarton/beanfield-handoff-9445/d35u08`
was not created.

## Exact next step (when `ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-d35u08 true` exits 0)
1. `ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d35u08 bash -s < tt-project/t1567/inv.sh > tt-project/t1567/inv-before.txt`
   (read-only: names and sizes; no credential folder is named or opened).
2. Spec steps 2-6: check no `/mnt/raid/smarton/fasth3-*`, mirror, process or detached job of ours; one-level look
   (names only), then remove home `.cache .local .config .ttp-detach .tt-project .ttp-spill-health` and raid
   `cache pip-cache ttproject-cache t tmp`; any ltx-server-deploy checkout with its `deploy/secrets` first, in place,
   unopened; each rm an absolute path listed first. Keep authorized_keys and shell dotfiles; leave
   `/opt/tt-device-broker`, `/mnt/raid/smarton/tt-device-broker-stage`, `/mnt/weka`. Small unattributable items
   (under 100 MB in all) to `/home/smarton/beanfield-handoff-9445/d35u08` on blx04 first; larger ones stay, listed.
3. `ledger.txt` here, one `ttp machines change add yyz2-d35u08 ... --undo "none: removal at the box's hand-off" --expires 1d`,
   reply to sulphur (`ttp note --reply bb903e013ff80e81`, under 1200 characters) and the same list to Quad.
