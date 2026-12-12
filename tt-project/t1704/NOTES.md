# Task 1704: remove task 1495's staged folder on yyz2-d30u08

What is left of [task #1495](https://github.com/tenstorrent/tt-metal/blob/fasth3-opt/tt-project/t1495/NOTES.md):
the idle folder of its first try, `/mnt/raid/smarton/fasth3-t1495` on yyz2-d30u08 (94 G, no process of
ours; machine change 8178, ends 2026-12-17 13:42 EST). The rule: start nothing on the box while Quad's
row for it reads busy.

## State at 19:19 EST 12-11 (run 6646)

- Quad's row for d30u08 in `/home/smarton/quad/results/yyz2-803/box-status.tsv` reads `busy`
  (#11663 tray-test, since 16:04 PST 12-11, updated 16:12 PST 12-11).
- The shared lock `yyz2-d30u08` is held by ttproject task #11663 since 19:04 EST 12-11, one more waits.
- The ssh route to the box was down on both tries of a read-only look (it is cut every few minutes).
- Nothing was removed, nothing was started on the box, the ledger is unchanged, Quad was sent nothing.
- Change 8178 is still open (`ttp machines change list`).

## The wait

- `retry_when`: `tt-project/t1704/probe1704.sh`. It passes when Quad's row reads free, the shared lock
  `yyz2-d30u08` is free (no device or timing job there: FastH3's own rule of 12-09 is to remove the
  folder at clean-up, not during a timing job) and the ssh route answers. It also passes when the folder
  is cleaned already, and from 2026-12-16 13:42 EST (24 h before change 8178 ends), so that the end step
  then says what holds the removal and a run can extend the change or ask Quad.
  The part that held it last is in `/home/smarton/fasth3/data/t1704/probe.last`.
- `on_pass_cmd`: `tt-project/t1704/finish1704.sh`. It reads Quad's row again, runs
  `tt-project/t1495/bean/clean1495.sh W yyz2-d30u08` under a CPU hold of the shared lock (at most 60 s
  for the lock, 300 s for the clean-up), retries once when the ssh fails, checks that
  `ttp machines change list` no longer lists 8178 and writes the `done` hand-off. Its log:
  `/home/smarton/fasth3/data/t1704/finish.log`. It is safe to run twice.

Exit codes of the end step:

| exit | meaning | what a wake does |
| --- | --- | --- |
| 0 | folder removed, change 8178 closed, Quad told, hand-off written | nothing |
| 3 | the clean-up did not finish (ssh down twice, a tray soak or a process of ours on the box, the close failed, or over 300 s) | read finish.log, hand off waiting again on the same probe |
| 4 | folder removed but the ledger still lists 8178, or the list could not be read | `ttp machines change close 8178 --why "<the line in clean-yyz2-d30u08.done>"`, then run the end step again |
| 5 | Quad's row is not free (only after the probe passed on the date) | extend change 8178 or ask Quad when the box is free |
| 6 | the work is done, no hand-off path was given | write the done hand-off from `clean-yyz2-d30u08.done` |
| 75 | the shared lock was not free within 60 s | hand off waiting again on the same probe |

## Tests in run 6646

- Probe now: exit 1 with its one line.
- End step with the row busy: exit 5, nothing started, no marker written.
- End step against stand-ins for `ttp` and `clean1495.sh` in the run folder: an ssh failure then a
  success gives exit 0 and a correct hand-off; a second run gives exit 0 and sends no second note; a
  ledger that still lists 8178 gives exit 4; no hand-off path gives exit 6.
- `bash -n` and `ttp killscan` pass on both scripts.

## Next step for a wake

Read `/home/smarton/fasth3/data/t1704/finish.log` and the table above. When
`/home/smarton/fasth3/data/t1495/W/clean-yyz2-d30u08.done` exists and `ttp machines change list` has no
8178, the task is done.
