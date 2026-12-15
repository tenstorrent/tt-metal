# t1891 Flash evidence packet

Built 2026-12-14 17:36 PST on blx04 from files that already existed on yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08/t1891`). Read only: no device job, no render, no rerun.

## Jobs and trees (from rows.jsonl; status receipt where rows have no tree)

| tag | broker job | rc file | model | split (audio_t_shard / key) | tree in rows | status |
|---|---|---|---|---|---|---|
| fA | 367 | `0 160` | flash | False / 0 | c1386094baad14b1d04075ff3d4bfa0448e20296 | completed |
| fB | 378 | `0 155` | flash | False / 0 | 07f7fdc43340 | completed |
| fC | 380 | `0 156` | flash | True / 1 | 07f7fdc43340 | completed |
| p1r2 | 382 | `0 501` | not in rows | True / 1 | not in rows; status command line names tree-95f258fedcf1,c1386094baad | completed |
| p1r3 | 391 | `0 422` | not in rows | True / 1 | not in rows; status command line names tree-5b8e5dee0004,c1386094baad | completed |

Commits resolved in git: c1386094baad=c1386094baad14b1d04075ff3d4bfa0448e20296, 07f7fdc43340=07f7fdc433400515aa6d1992d4f32a91602ecbcd, 95f258fedcf1=95f258fedcf18542fb8cc8d0e1759deefda25963, 5b8e5dee0004=5b8e5dee0004c7c90f9bd250b177716c92866490. 5b8e5dee0004 is on origin/ltx-rt.

## Files

- `arrays/fA-dump-boff/`, `arrays/fB-dump-off/`, `arrays/fC-dump-on/`: 26 `.npy` + `meta.json` + `source.txt` each. All 26 arrays are equal across the three folders, so the `.npy` files were copied once (fA, rsync from the box) and fB/fC are hard links (`cp -l`). `meta.json` and `source.txt` are each folder's own copy from the box.
- `jobs/<tag>/rows.jsonl`, `jobs/<tag>/rc`: job rows and return code file for fA, fB, fC, p1r2, p1r3. `jobs/status-<id>.txt`: text of `tt-device-mcp status -j <id>` run on the box.
- `identity/<tag>.json`: the rows of kind `identity` from rows.jsonl (JSON list). p1r2 and p1r3 have none (empty list).
- `checks/box-sha256.txt`: `sha256sum` run on the box over all dump files, rows and rc files.
- `checks/array-equality.tsv`, `checks/array-verify.tsv`, `checks/finite.tsv`, `checks/overlay-<tag>.tsv`, `checks/bridge.txt`, `checks/job-facts.json`, `checks/secret-scan.txt`.
- `prior-note/`: note.txt, sent.txt, times-note.txt from the worktree `tmp/flashpacket/` (no prompt text in them).
- `MANIFEST.sha256`: sha256sum of every file, relative paths, sorted.

## Results

- Array equality (meta.json content sha256): fA=fB: 26/26, fA=fC: 26/26, fB=fC: 26/26. By `.npy` file sha256 on the box: fA=fB: 26/26, fA=fC: 26/26, fB=fC: 26/26.
- fA-dump-boff: `.npy` file sha256 on blx04 equal to the box 26/26; array bytes sha256 + dtype + shape equal to meta.json 26/26; meta.json and source.txt equal to the box 2/2.
- fB-dump-off: `.npy` file sha256 on blx04 equal to the box 26/26; array bytes sha256 + dtype + shape equal to meta.json 26/26; meta.json and source.txt equal to the box 2/2.
- fC-dump-on: `.npy` file sha256 on blx04 equal to the box 26/26; array bytes sha256 + dtype + shape equal to meta.json 26/26; meta.json and source.txt equal to the box 2/2.
- finite, fA-dump-boff: values 419901461, finite 419901461, nan 0, inf 0.
- finite, fB-dump-off: values 419901461, finite 419901461, nan 0, inf 0.
- finite, fC-dump-on: values 419901461, finite 419901461, nan 0, inf 0.
- overlay fA (tree c1386094baad): 108 in tree, 108 match, 0 differ; 72 not in tree (build dir).
- overlay fB (tree 07f7fdc43340): 108 in tree, 104 match, 4 differ; 72 not in tree (build dir).
- overlay fC (tree 07f7fdc43340): 108 in tree, 104 match, 4 differ; 72 not in tree (build dir).
  - fB differs: `models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py`; the loaded file equals git show of: c1386094baad.
  - fB differs: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
  - fB differs: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
  - fB differs: `models/tt_dit/pipelines/minimax_h3/references.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
  - fC differs: `models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py`; the loaded file equals git show of: c1386094baad.
  - fC differs: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
  - fC differs: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
  - fC differs: `models/tt_dit/pipelines/minimax_h3/references.py`; the loaded file equals git show of: c1386094baad, 95f258fedcf1, 5b8e5dee0004.
- In-tree loaded sources of fB/fC that differ between 07f7fdc43340 and 5b8e5dee0004: 5 of 108 (list in `checks/bridge.txt`).
- Files fB/fC actually loaded against git content at 5b8e5dee0004: fB: 106 of 108 equal, differ: models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py, models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py; fC: 106 of 108 equal, differ: models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py, models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py (`checks/bridge.txt` part e).

## Valid / padding coverage recorded by the dumps

- fA-dump-boff/meta.json: top-level `valid_T` = 255; fields with valid/pad/mask in the name outside `arrays`: valid_T=255, identity.pipeline.voice_pad_to_max=false.
- fB-dump-off/meta.json: top-level `valid_T` = 255; fields with valid/pad/mask in the name outside `arrays`: valid_T=255, identity.pipeline.voice_pad_to_max=false.
- fC-dump-on/meta.json: top-level `valid_T` = 255; fields with valid/pad/mask in the name outside `arrays`: valid_T=255, identity.pipeline.voice_pad_to_max=false.
- Per array, meta.json records only sha256, shape, dtype and src; there is no per-array valid length or padding mask. `plain` field names: in.rate, in.prompt_sha256, in.seed, start.layout, start.layout.sequence_length, start.layout.num_condition_video_rows, start.layout.num_condition_audio_rows, start.scheduler, start.scheduler._shift, start.scheduler.num_inference_steps, start.scheduler._step_index, start.scheduler._begin_index, start.audio_scheduler, start.audio_scheduler._shift, start.audio_scheduler.num_inference_steps, start.audio_scheduler._step_index, start.audio_scheduler._begin_index, start.num_inference_steps, start.num_latent_frames, start.latent_height, start.latent_width, start.num_audio_latents, start.condition_spec, start.reference_kinds, start.lowres_condition_rows, start.lowres_job, start.sampler_noise, start.seed. The dump row in rows.jsonl repeats `valid_T` and `unread: []`. Nothing else about padding is recorded, so this packet states no more than that.

## How each check was computed

- Box hashes: `ssh yyz2-d30u08 'cd /mnt/raid/smarton/fasth3-d30u08/t1891/out && nice -n 19 sha256sum <dump>/*.npy <dump>/meta.json <dump>/source.txt'` for the three dumps, and `cd /mnt/raid/smarton/fasth3-d30u08/t1891 && nice -n 19 sha256sum out/<tag>/rows.jsonl rc/<tag>` -> `checks/box-sha256.txt`.
- Copy: `rsync -a -z --partial --rsync-path="nice -n 19 rsync" yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1891/out/fA/dump-boff/*.npy arrays/fA-dump-boff/`, then `cp -l arrays/fA-dump-boff/*.npy arrays/fB-dump-off/` and the same for fC.
- `array-equality.tsv`: the per-array sha256 from the three meta.json files, plus the box file sha256.
- `array-verify.tsv` and `finite.tsv`: `fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I build.py`: per unique file (inode) hashlib sha256 of the file, `np.load(p, mmap_mode="r")`, sha256 of the array bytes (C order; this is what meta.json's sha256 is, not the .npy file hash), `np.isfinite/isnan/isinf` counts for float arrays (integer arrays: all finite). fB/fC rows reuse fA's numbers after checking the inode is the same.
- `overlay-<tag>.tsv`: the first N lines of source.txt (N = identity.tree.loaded_py = 108; paths are already relative) are the tree's files, the other 72 were loaded from the build dir (identity.build.loaded_py) and are listed "not in tree". sha256 of `git -C <worktree t1891> cat-file --batch` content for `<tree commit>:<path>` (same bytes as `git show`).
- `bridge.txt`: `git ls-tree -r -z <commit>` blob ids.
- `secret-scan.txt`: Python `re` over every non-.npy file, counts only.
- `MANIFEST.sha256`: `fasth3-cpu ... sha256sum <sorted relative paths>` from the packet root.

## Prompt text

- No row and no meta.json holds a prompt string (keys prompt, text, caption, negative_prompt: none with a text value). `inputs.prompt.txt` in the identity rows is already a sha256 of the file. No file was changed: rows.jsonl copies are byte-equal to the box (sha256 checked against `checks/box-sha256.txt`).

## Not in the packet

- No job logs, no run logs, no stacks files.
- No prompts, no credentials.
- No rerun: the Flash arms were not rerun on the final head 5b8e5dee0004.
- p1r2/p1r3 rows carry no identity row and no tree field; their tree is only named in the status receipt command line.

The Flash arms (jobs 367, 378, 380) ran on c1386094baad and 07f7fdc43340 and were not rerun on 5b8e5dee0004. Job 391 ran the LightX2V line sequence on the exact landed head 5b8e5dee0004 with the split on by key; job 382 ran it on 95f258fedcf1. This packet shows one Flash case and qualifies no quality, speed or streaming claim.

