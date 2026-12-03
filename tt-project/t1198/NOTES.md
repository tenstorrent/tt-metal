# Task #1198: blx04 data folder, third pass (22:13-22:25 PST 12-02)

Disk only. No device job, no build, no code change. Times are PST.

## Pass 1 (run 4393)

Room:
- /home: 448 G free at 22:13 PST (the start), 447.7 G at 22:18:18 before the delete, 449.4 G at 22:18:54
  after it, 449 G at 22:23 PST. Submit floor 300 G: 149 G to spare.
- Data folder (/home/smarton/fasth3/data), as the sum of its 190 top-level entries read one at a time (an upper
  bound: hard-linked files count in each folder): 1166.1 G at 22:13-22:14 PST, 1154.6 G at 22:22 PST. Line
  1300 G: 145 G or more to spare. Files: `pass1/du.tsv`, `pass1-end/du.tsv`.
- Since task #1147's read of 21:03 PST (552 G free, 1089.1 G): /home lost 104 G, the data folder grew 77 G.
  t1123 +123.8 G (`h3-layout` 63.2 G and `dit_cache-v1nm025` 62.1 G, written about 21:26 PST for task #1197),
  t1196 +23.2, t1189 +6.2, t1194 +5.4, t1187 +0.5; t1186 -82.2 (its own clean-up, 21:44 PST). About 27 G of
  the loss is outside the data folder (not read: outside this task).

Delete (one, logged in `tt-project/t1147/deleted.log`):
- `/home/smarton/fasth3/data/t1115/jit` at 22:18:34 PST, the coordinator's decision 1. 12 G by du (11.8 G,
  81796 files), but only 2.0 G of it was on disk only there: 9.8 G is shared with reflink copies (t1165/jit and
  the like). /home gained 1.7 G. Checked before: tasks #1115 and #1165 done; only files of finished tasks name
  t1115 (`pass1/names-t1115.txt`); no symlink under the data folder resolves into it (`pass1/links-t1115.txt`,
  empty); no broker job's script names it; lsof showed no open file.

No other candidate under the rule. Who holds each weight cache of 1 G or more:

| Path under /home/smarton/fasth3/data | G | Held by |
|---|---|---|
| `t1123/h3-layout` 63.2, `t1123/dit_cache-v1nm025` 62.1 | 125.3 | task #1197 (queued; broker job 357 queued). Its sequence removes both when row v1nm025hf ends |
| `t1060/dit_cache`: fl2v_turbo transformer 62.1, text_encoder 46.9, vae_decoder 4.6 | 114.1 | never-touch list. text_encoder, vae_decoder and audio_decoder are linked from t1186, which task #1200 reads in place. The transformer is linked only from t1108, t1122, t1124 (all done) |
| `t772/dit_cache`: fl2v_turbo transformer 62.1, vae_decoder 4.6 | 66.7 | symlinks of tasks #1189 (running) and #1194 (queued); vae_decoder also #1187, #1188, #925 |
| `t1125/comfy-models` (ComfyUI text encoder 48 G, VAEs) | 53.4 | not a weight cache; `tt-project/t1188/ref1188.sh` of task #1188 (running) reads it (`D=/home/smarton/fasth3/data/t1125`) |
| `t1187` Sulphur 3 cache (comfy_pruned_s3) | 38.6 | task #1187 (queued; job 355 ran at 22:16 PST); decision 3 |
| `t1188` Sulphur 3 cache, the same content | 38.6 | task #1188 (running); decision 3 |
| `t940/.../comfy_pruned_v1nm_40222982264_resident_adaln` | 38.6 | decision 2: stays while task #1181 is open (queued, starts 12:51 PST 12-03) |
| `t807/.../comfy_pruned_v1t...` | 38.6 | `tt-project/t1191/run1191.sh` and `LEAVES.txt` of task #1191 (queued; job 358 queued) |

Not touched by the keep lines: t1186 (task #1200 reads it in place; update of 22:20 PST), t1168, t1185, t1123,
t875/jit, t1161, t1124, ltx25, clips, frames, pages, pairs, reference outputs, .npy.

## What frees next, and when

- Task #1197's end: 125.3 G (its own sequence removes it). Before that its job 357 writes a second 63 G leaf:
  /home goes to about 387 G.
- Task #1200 may build one 63 G leaf and removes it after its last render. If both leaves are on disk at once:
  about 324 G free, 24 G above the floor. A third 63 G write at that moment would be refused by the check.
- Tasks #1187 and #1188 both done: one of the two Sulphur 3 copies, 38.6 G (decision 3), then the other if no
  open task names it.
- Task #1181 done or cancelled: t940's v1nm cache, 38.6 G (decision 2).

## What could go with the coordinator's word

| Item | G | Why it needs a word |
|---|---|---|
| `t1060/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0` | 62.1 | t1060 is on the never-touch list. A second copy of t772's leaf (task #1147 compared names, sizes and two samples). Only finished tasks link it (t1108, t1122, t1124); t1124 is among the folders this task may not touch, and its link would dangle |
| JIT caches of finished tasks: `t1165/jit` 16.0 (5.6 on disk only there), `t1125/jit` 10.3 (1.9), t1140 jit 6.5 + jit-tip 4.3, t1143 jit 4.1 + jit-tip 4.3, `t1131/jit` 6.5, `t1183/jit-tip` 4.3, `t1106/jit` 6.9, `t1100/jit` 6.0 | about 70 by du, far less freed | not weight caches, folders numbered above 1122 or on the list. Reflink copies of each other: a delete frees only the part held nowhere else (`btrfs filesystem du -s <path>`, column Exclusive) |

## Method

- Sizes: `tt-project/t1147/end1147.sh <out dir>` (one du per top-level entry, 60 s limit each; none timed out).
- Weight caches: `tt-project/t1198/leaves1198.sh <out dir>` (find `dit_cache*` up to depth 3 per task folder).
- Names: `tt-project/t1147/names1147.sh <out dir>` with `open-ids.txt` (68 open tasks at 22:14 PST), plus a
  grep of every `tt-project/t*/` for t1115 and a symlink scan of the data folder. names1147.sh's grep missed
  t1125 (ref1188.sh names it through `D=`): check a folder by its own grep before any delete.
- `ttp detach --list` shows only this task's jobs. Live chains of other tasks were read from the tasks' states,
  the broker's job list and the scripts' names.

## Next pass

Started by a probe when /home is under 380 G free:
`a=$(df --output=avail -BG /home/smarton/fasth3/data 2>/dev/null | tail -1 | tr -dc 0-9); [ -n "$a" ] && [ "$a" -lt 380 ] || exit 1`
Then: states of tasks #1181, #1187, #1188, #1191, #1197, #1200; the table above names what each end frees.
