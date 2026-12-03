# Task #1206: blx04 data folder, fourth pass (23:19-23:45 PST 12-02)

Disk only. No device job, no build, no code change, no process stopped. Times are PST. G is GiB.

## Room

- /home free: 384 G at 23:19 PST (the start), 382.3 G at 23:25 before the first delete, 399.3 G at 23:36:31
  after the last one, 399 G at 23:37, 394 G at 23:41, 390 G at 23:44 PST. Other writers took about 9 G in the
  eight minutes after the last delete; tonight's LightX2V tasks had written under 1 G by then
  (`/home/smarton/fasth3/data/t1205` 0.5 G, `/home/smarton/fasth3/private/lx-fl-pops` 5 M), so most of that
  is outside the data folder (not read: outside this task).
- Data folder (/home/smarton/fasth3/data), the sum of its top-level entries read one at a time (an upper
  bound): 1224.2 G at 23:19-23:20 PST (192 entries), 1159.6 G at 23:37 PST (194 entries, none timed out).
  Line 1300 G: 140 G to spare. Files: `pass1/du.tsv`, `pass1-end/du.tsv`.
- The submit check `tt-project/harness/bin/fasth3-blx04-disk` passed (rc 0) at 23:38 PST.

## Step 0

`tt-project/t1147/deleted.log` as task #1198 left it was already committed (d62633a46071) when this run
started; `tp-commit --check` was clean. This pass's nine lines went in one commit each.

## Deletes (nine, the coordinator's decision 2; logged in `tt-project/t1147/deleted.log`)

One at a time, each by its literal absolute path, each right after `check1206.sh` printed `CHECK ok`
(`pass1/check-<task>-<leaf>.txt`).

| PST | Path | G by du | G on disk only there (btrfs Exclusive) | /home free before -> after |
|---|---|---|---|---|
| 23:26:04 | `/home/smarton/fasth3/data/t1100/jit` | 6.0 | 0.9 | 382.3 -> 383.2 |
| 23:26:58 | `/home/smarton/fasth3/data/t1106/jit` | 6.9 | 1.0 | 383.2 -> 383.7 |
| 23:28:01 | `/home/smarton/fasth3/data/t1125/jit` | 10.4 | 1.9 | 383.7 -> 384.9 |
| 23:28:59 | `/home/smarton/fasth3/data/t1131/jit` | 6.5 | 1.5 | 384.9 -> 386.9 |
| 23:30:07 | `/home/smarton/fasth3/data/t1140/jit` | 6.5 | 1.6 | 386.7 -> 388.1 |
| 23:32:21 | `/home/smarton/fasth3/data/t1143/jit` | 4.1 | 1.1 | 388.1 -> 390.8 |
| 23:33:19 | `/home/smarton/fasth3/data/t1143/jit-tip` | 4.3 | 1.1 | 390.8 -> 390.3 |
| 23:35:05 | `/home/smarton/fasth3/data/t1165/jit` | 16.2 | 9.2 | 389.7 -> 397.6 |
| 23:36:31 | `/home/smarton/fasth3/data/t1183/jit-tip` | 4.3 | 2.3 | 397.6 -> 399.3 |
| | sum | 65.2 | 20.6 | 382.3 -> 399.3 (+17.0, others wrote meanwhile) |

The copies share blocks, so Exclusive grows on the ones left as the others go: `t1165/jit` read 5.6 G at the
start and 9.2 G when its turn came, `t1183/jit-tip` 1.1 G and then 2.3 G. The data-folder figure falls by the
full du size (du counts each copy), /home only by the Exclusive part.

Kept from decision 2's list: `/home/smarton/fasth3/data/t1140/jit-tip` (4.3 G by du, Exclusive 0). The scripts
of open tasks name it as the folder they copy their kernels from: `prep1187.sh:46` (task #1187),
`prep1188.sh:54` (task #1188), `prep1194.sh:44` (task #1194), `prep1200.sh:17` (task #1200). Deleting it would
free nothing and break their next prep.

## Weight caches: none could go

States at 23:41 PST (`ttp task FastH3 show <id>`): tasks #1181, #1187, #1188, #1194, #1197, #1200, #925
queued; tasks #1203, #1204, #1205 running; tasks #1191 and #1202 done.

- Sulphur 3 copies in `t1187` and `t1188` (38.6 G each): tasks #1187 and #1188 are both still open.
- `t940`'s v1nm cache (38.6 G): task #1181 is queued.
- `t807`'s v1t cache (38.6 G): task #1191 ended, but the queued tasks #925 and #926 reach it:
  `tt-project/t925/prep925.sh:35` and `tt-project/t926/clip926.sh:39` link
  `/home/smarton/fasth3/data/t828/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln`, whose
  leaf is a symlink into t807's (`pass2/names-t807.txt`, `pass1/links-all.tsv` on disk). It is also the
  ErosMax file as served, which the chained first+last-frame test allowed at 23:41 PST may load tonight.
- Emergency rule (under 330 G): not reached. Its two folders under `/home/smarton/fasth3/data/t1123` now hold
  185.9 G, not the 125.3 G of the spec: `h3-layout` 61.7 G and `dit_cache-v1nm025` 124.2 G (two 62.1 G
  leaves: task #1197's job wrote the second one after task #1198's read).

## What holds the most (du, 23:37 PST)

| Folder | G | Held by |
|---|---|---|
| `t1123` | 193.8 | task #1197 (queued, paused): 185.9 G rebuildable weights (above), jit 7.3 G |
| `t1060` | 118.0 | keep list. LightX2V weight copy 62.1 G (decision 1: stays as evidence); text_encoder, vae and audio caches that task #1200 reads through t1186 |
| `shared` | 77.2 | keep list. ErosMax + Mystic 0.25 caches v1tm025 and v1nm025, 38.6 G each; files of tasks #1187 and #1197 name them |
| `t772` | 70.0 | decision 1. LightX2V leaf 62.1 G and a VAE cache; links of tasks #1194, #1187, #1188, #925 |
| `ltx25` | 66.2 | LTX stop |
| `t1125` | 59.6 | comfy-models, read by task #1188 |
| `t940` 45.2, `t1187` 44.5, `t1188` 43.9, `t807` 39.6 | | one 38.6 G weight cache each (above) |
| `t875` 29.0, `t1189` 24.9, `te0817` 24.5, `t498` 24.5, `t1196` 23.2, `gemma-3-12b-it` 22.7 | | not candidates under this pass's rules |

## Is the 300 G floor at risk tonight?

Not from what is on disk now: 390 G free, 90 G above the floor, and the data folder is 140 G under its line.
- One new 62 G LightX2V leaf: about 328 G free. The check still passes; the emergency line (330 G) is crossed.
- Two 62 G leaves on disk at once (tonight's tasks, or task #1200's one leaf beside it): about 266 G, under
  the floor: the submit check refuses the next job until one is removed. The data folder would be at about
  1284 G, still under 1300 G.
- /home also loses room outside the data folder (about 9 G in 8 minutes around 23:40 PST).

## What frees next

- Under 330 G: task #1197's two weight folders, 185.9 G (the coordinator's emergency rule; first
  `ttp detach --list` and the broker's status must show no job of task #1197).
- Tasks #1187 and #1188 both done: one Sulphur 3 copy, 38.6 G, then the other if no open task names it.
- Task #1181 done or cancelled: t940's v1nm cache, 38.6 G.
- Tasks #925 and #926 done or re-pointed: t807's v1t cache, 38.6 G (after the chained test).

## Could go with the coordinator's word (not on decision 2's list, so left)

JIT caches of tasks that are done (du / Exclusive, G; `pass1-end/jit-left.tsv`): `t1196/jit` 5.8 / 5.8,
`t1122/jit-main` 2.6 / 2.5, `t1189/jit` 8.0 / 1.2, `t1189/jit-tip` 4.6 / 1.4, `t1104/jit` 6.4 / 1.2,
`t1168/jit` 4.2 / 1.4 (its hold ended with task #1191). About 13.5 G of real room together, more as copies go.
On the keep list: `t1029/jit` 12.2 / 12.1, `t1101/jit` 6.2 / 1.4, `t1094/jit` 6.0 / 1.1, `t940/jit` 4.4 / 4.4.

## Method

- Sizes: `bash tt-project/t1147/end1147.sh <out dir>`; weight caches: `bash tt-project/t1198/leaves1198.sh
  <out dir>` (not executable: start it with bash).
- Open tasks: `ttp task FastH3 list --all`, every state but done, cancelled, failed (`pass1/open-ids.txt`, 73
  at 23:19 PST; `pass2/open-ids.txt`, 71 at 23:42 PST). Without `--all` the list is the last 50 tasks of any state.
- Before each delete: `tt-project/t1206/check1206.sh <out dir> <path>` (read-only: ls, du, btrfs figures, the
  lines of open tasks' files that name the task folder, symlinks into the path, processes and open files that
  name it, broker jobs whose command or task files name it). Then `log1206.sh` wrote the log line from the
  check file and the two df readings.
- JIT copies share blocks: read `btrfs filesystem du -s --raw <path>` right before the delete, not from an
  earlier table.

## Notes sent

Three `ttp note` lines went out for the nine deletes where one was meant: the first carried a made-up link
text, the second is the correct one, the third was a test line. One `ttp notify` (normal) at 23:44 PST, as the
spec orders under 400 G with no candidate left.

## Next pass

Started by a probe when /home is under 335 G free:
`a=$(df --output=avail -BG /home/smarton/fasth3/data 2>/dev/null | tail -1 | tr -dc 0-9); [ -n "$a" ] && [ "$a" -lt 335 ] || exit 1`
Then: the states of tasks #1181, #1187, #1188, #1197, #1200, #925, #926; the lists above name what each frees.
