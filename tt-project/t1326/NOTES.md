# t1326: blx04 data folder clean-up, 2026-12-05 (times PST)

Task: make room in `/home/smarton/fasth3/data` by removing regenerable data of finished tasks numbered below 1100.
Update 05:32 PST (coordinator, message id 3193): the only limit is the refusal of `harness/bin/fasth3-blx04-disk`
(over 1300 G; its comment, lines 5-6: "Exit 75 (not yet; chains retry) with one line when /home has under 300 G free
or the project's data folder is over 1300 G. A size scan that times out is unknown, not a refusal."). Goal: what step 2
gives, and at least 60 G under 1300 G. Step 3 (frames, latent dumps) only if within 60 G of the refusal: not needed.

## Result
- Before: 1129 G (`du -x`, 05:21 PST; `SIZES-before.txt`). After: 1100 G (05:38 PST; `SIZES-after.txt`), 200 G under
  the refusal. `fasth3-blx04-disk` exits 0. /home has 1869 G free.
- Removed (step 2, `REMOVED.txt`): 38.6 G, one folder: t940's reflink copy of the converted Mystic Full (v1nm) weights.
  Its source `/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1nm_40222982264_resident_adaln` exists
  and holds the same extents (`extents-t940-v1nm.tsv`: 530 files same, 2 inline-equal). Restore in seconds:
  `cp -a --reflink=always <source> /home/smarton/fasth3/data/t940/dit_cache/minimax-h3/`.
- The reading fell 29 G, not 38.6 G: tasks running beside this one wrote about 10 G in the same 17 minutes (t1320 1 -> 9 G).
- Step 3: not run (the folder is 200 G under the refusal). Step 4: no ledger entry closed; entry 6613 (t940) stays open,
  only a part of its folder went.
- No removal in the first 15 minutes (first one at 05:30 PST, 19 minutes after the start): every larger candidate
  failed a check.

## Left alone, and why (finished tasks below 1100, 1 G or more)
| Folder | G | Why |
|---|---|---|
| t1060/dit_cache | 115 | run scripts of tasks 1108, 1122, 1124, 1140, 1151, 1160, 1177, 1186, 1200 name data/t1060 (`C60=`); linked from their caches |
| t807/dit_cache | 39 | the ErosMax v1t leaf in use: linked from open tasks 890, 901 and from tasks 1109 to 1318; its old source in sulphur's cache is gone |
| t875/jit | 29 | the folder of open task 925 names data/t875 |
| t498/text_encoders | 25 | LTX (LTX stop); hard-linked with te0817 and ltx25/text_encoders, a delete would not lower the reading |
| t1029/jit 13, its tree and dumps | 17 | scripts of task 1110 and notes of task 1113 name data/t1029 |
| t764/masks | 9 | specs of open tasks 904 and 905 name it |
| t707/vbench_env | 7 | never-touch list (scoring environment) |
| t1094/jit 6, its tree | 6 | scripts of tasks 1100, 1102, 1104, 1106 name data/t1094 |
| t940/jit 4.5, four tree snapshots 0.9 | 5.4 | no script or open task names them and nothing links in, but notes of the earlier passes (tasks 1206, 1209, 1229) list t940/jit as kept, and ledger entry 6613 keeps them for the Mystic Full 10 s text option put to the user. Regenerable; the coordinator decides |
| t828/dit_cache | 4.7 | 261 symlinks from other task folders point into t828 |
| t1060/jit | 2.4 | data/t1060 is named by the scripts above |
| t503/cache | 2.3 | LTX 2.5 converted weights (LTX stop) |
| t511/vae | 1.4 | LTX weight file (LTX stop) |
| t808/weights 0.66, t790/src 0.36, t1022 trees 0.45 | 1.5 | a downloaded weight file; task 923's POLICY.md names data/t790; task 1113's checks.log names data/t1022 |
| exports, out, arms folders (t1081, t1082, t1066, t1098, t1072, t1064, t792, t1020, ...) | about 60 | clips and their dumps: step 3 class, not needed now |

Not eligible by status: t772 (failed, 70 G; about 28 task folders link into its dit_cache), t767 and t809 (failed),
t813 and t958 (superseded), open tasks 890, 901, 915, 923-926. Tasks 1100 and higher hold about 490 G (never-touch).

## How each check was run
- Status: `ttp task FastH3 list --all` (`tasks-all.txt`, `status.txt`). Open ids: `open-ids.txt`.
- Name check: `grep -rIl -E "data/<tN>([^0-9e]|$)" $(cat t1326/grep-dirs.txt)` from tt-project/ (`grep-dirs.txt`: the t<N>
  folders of open tasks and of tasks 1100 and higher, harness/bin, harness/templates). Hits that are only size or link
  listings of the earlier clean-up passes (tasks 1141, 1147, 1198, 1206, 1209, 1229) were read, not counted as a need.
- Links: `links.tsv` (every symlink in the data folder to depth 7). Open files: `open-now.txt` (/proc fd, cwd and maps
  of all processes at 05:29 PST: only t1124/venv-ref, t1306/cpu, t1324, t1257/jit-main, t1321/tmp, t1106/ref).
- Reflink source: `t1209/extents1209.sh <t940 leaf> <sulphur leaf>` (read-only).

## State at the hand-off
- 05:42 PST: the folder reads 1104 G (tasks running beside this one keep writing; 196 G under the refusal).
- `links.tsv` (3.7 MB), `tasks-all.txt` and `entries-fasth3.txt` (the ledger read of step 0) are on disk in this folder,
  not committed: all three can be read again from the box.
- Next room, if the folder nears the refusal again (each needs the coordinator's word, see the table):
  t1060/dit_cache 115 G (named only by scripts of finished tasks numbered 1100 and higher), t940/jit and trees 5.4 G,
  t1029/jit 13 G, t1094/jit 6 G; then the step 3 class (clips' frames and dumps, about 60 G in finished tasks below 1100).
