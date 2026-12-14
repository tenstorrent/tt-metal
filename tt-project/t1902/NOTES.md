# Task 1902: voice encode at 60800 samples, first differing encoder layer (no_push)

State 09:20 PST 12-14 (run 7426):
- done: note-first (note 2fea4ef451ba3c87 to ltx-rt-mac); hand-over paragraph correction (commit 7bae430c3c6f,
  reply 33a9b46fd5139530 to 5f603c029aa8d450: it promises a word when the job is sent).
- design: hooks on the loaded encoder module (no forward of our own): wrap the module globals `_zero_tail`
  (pre-mask and post-mask) and `_snake_row_major`, instance `forward` wrappers on trunk convs, encoder blocks,
  residual units and their inner convs, the strided conv, pre_block parts, mean_proj, logs_proj; patch
  `ttnn.transformer.scaled_dot_product_attention` for q/k/v and its output. Per stereo shard read after each op.
- job: ONE broker job on yyz2-d30u08, F=1 (`MINIMAX_H3_AUDIO_T_SHARD=0`), tree-0ef5cfaa8ead, build-a29b7b89691c,
  through `templates/broker-box/send.sh run yyz2-d30u08 1902 loc1 570 ...` under `ttp detach`. Not sent yet.
- box: lane /mnt/raid/smarton/fasth3-d30u08; job folder t1902/ (to stage); device cache
  cache/dit/minimax-h3/audio_encoder_split-weight_wp3; weights models/minimax-h3/audio_vae.
- inputs: saved case randn60800 of /home/smarton/fasth3/data/t1886/edge/edge0a/par.pt (x, a_mean, a_logs, b_mean, b_logs).

Next step: write drive1902.py and box/flash1902.sh here, stage, ledger entry, send the one job, tell ltx-rt-mac.
After the job: fetch rows to /home/smarton/fasth3/data/t1902/, CPU run of the first differing layer (authors'
module) to say which shape moved, replies to cfc436bdf20ece2b, `ROWS voice encode first layer:` note, result.json.

## 09:35 PST: driver written

- `tt-project/t1902/drive1902.py` (test `test_t1902loc`) is written and compiles. Not yet staged on the box.
  Rows go to `<out>/loc.jsonl`: prov (before the device opens), input, load, plain A1/B1 (against task 1892's saved
  bytes), cap per tap, hooked, cmp per tap, first, tensor (sha256 per saved tensor), prov_end. Tensors under `<out>/t/<arm>/`.
  Env beyond drive1886par.py: `T1902_IN` (saved case file), `T1902_SUMS` (tree sums file), `MINIMAX_H3_AUDIO_T_SHARD=0`.
- Next: write `tt-project/t1902/box/flash1902.sh` (copy of the guard/run part of `tt-project/t1886/flash1886.sh`,
  Q=$T/t1902, tree-0ef5cfaa8ead, `-k test_t1902loc`), build `in/randn60800.pt` from
  `/home/smarton/fasth3/data/t1886/edge/edge0a/par.pt`, stage on the box under `/mnt/raid/smarton/fasth3-d30u08/t1902/`
  (bin/ with drive1902.py, drive1842.py and vae_audio_mod.py copied from `../t1886/bin/`, job.env, cwd/, home/, out/, in/),
  ledger entry, then ONE job: `send.sh run yyz2-d30u08 1902 loc1 570 ...` under `ttp detach t1902-job`. Tell ltx-rt-mac when sent.
- The job is NOT sent yet.

## 09:23 PST: launcher written, staged, import check passed; job NOT sent yet

- `box/flash1902.sh` (launcher, exit 0 done / 6 failed / 7 stopped / 75 nothing opened) and `box/dry1902.sh` (CPU-only
  `pytest --collect-only`, devices hidden) written. Driver has the lineage patch.
- Staged on yyz2-d30u08 in `/mnt/raid/smarton/fasth3-d30u08/t1902/` (`bin/drive1902.py` b71c6d48, `bin/drive1842.py`
  873c0df3, `bin/vae_audio_mod.py` 0a32808a, `bin/flash1902.sh` d7044edf, `in/randn60800.pt` b336dded, `job.env`,
  `flash1902.sha256` over those five). Change ledger entry #10507 (undo: rm -rf of that folder).
  If a staged file is edited: copy it again and regenerate `flash1902.sha256`.
- Import check on the box (no device): 1 test collected in 2.8 s, the provenance row is written before the device
  opens (`out/dry/loc.jsonl`): native libs with sha256 (_ttnn.so 89cf6c99, _ttnncpp.so cfa142c5, libtt_metal.so
  bbe81fce, libtt-umd, libtt_stl, libtracy), modules from tree-0ef5cfaa8ead, weights safetensors 52c59e67 (605429340
  bytes), config 9a3c645f, encoder cache digest 5f56e40c over 175 files; the cache folder records no source weights
  (`cache_dict.json` is `{"format": 1}`), so lineage is the driver's bias comparison at the job's end.
- Next: read the broker queue (`ssh yyz2-d30u08 tt-device-mcp status | head`); when short and no job of tasks
  1891/1896/1899 waits, send ONE job:
  `ttp detach t1902-job --idle-ok "waits on the yyz2-d30u08 broker" --step none -- tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1902 loc1 570 "<what>" -- bash /mnt/raid/smarton/fasth3-d30u08/t1902/bin/flash1902.sh loc1`
  then tell ltx-rt-mac it is sent (`ttp note --reply cfc436bdf20ece2b`). After it: fetch `out/loc1/loc.jsonl`, the run
  log and the needed tensors to `/home/smarton/fasth3/data/t1902/`, name the first differing layer, CPU check of that
  layer, rows to ltx-rt-mac, `ROWS voice encode first layer:` note, result.json.

## 09:26 PST: the ONE job is sent: broker job 260 on yyz2-d30u08 (tag loc1); hand-off `waiting`

- Sent 09:24 PST by `ttp detach t1902-job ... send.sh run yyz2-d30u08 1902 loc1 570 ...` (run 7426: log and rc in
  `tt-project/state/runs/7426/t1902-job.{log,rc}`; state in `tt-project/t1902/broker/loc1.*`). It queued behind job 259
  (task 1896), which was running at 09:25 PST; `send.sh run` collects by itself (box-hours row, `broker/loc1.rec`).
- ltx-rt-mac was told it is sent (note abddeb8ef211288f, a reply to cfc436bdf20ece2b), with the one gap named: the
  device cache folder records no source weights.
- Do NOT send a second job unless job 260 failed for a reason outside the question (name the reason). Never resend
  while it waits. Rerun of the same tag after a failure: `... -- bash .../bin/flash1902.sh loc1 again` under a new
  send tag is NOT possible (send.sh adopts by tag): use tag loc2 as launcher argument and send tag.
- Next step at the wake (in this order):
  1. `bash tt-project/t1902/fetch1902.sh loc1` : fetches rows and logs (no tensors) to
     `/home/smarton/fasth3/data/t1902/loc1/` and prints the compact read (`read1902.py`; add `all` for every cmp row).
     On a failure quote the last 20 lines and the first error line of `run-*.log` / `job-260.log`.
  2. From the `first` row: `ch1_first_differing`, `ch1_last_equal_before`; from the cmp rows around it the boundary
     kind (pad rows / conv slice edge / mask (`*_mask_keeps_own_rows`, masked tails) / residual sum / downsample /
     program difference such as the bf16 SDPA at S=604 against S=76). Channel 0 should stay equal everywhere.
     A2/B2 `plain` rows say whether each shape repeats itself (needed for "which shape moved").
  3. CPU check of that one layer: fetch only the tensors needed (`yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1902/out/loc1/t/{A,B}/<i>-<name>.pt`,
     dict ch0/ch1), run the layer in fp32 on the input both arms share (authors' module `bin/vae_audio_mod.py`,
     weights sha256 52c59e67...) off blx04 or via `tt-project/harness/bin/fasth3-cpu`; say which arm is nearer, and
     that "nearer to fp32" is what CPU can tell, not more.
  4. Rows to ltx-rt-mac: `ttp note --reply cfc436bdf20ece2b` (each under 4,000 characters, "ten direct pairs" wording,
     strict equality missed at 60800 and 60801, ends with `[Authored by AI]`); `ttp note "ROWS voice encode first layer: ..."`.
  5. tp-commit the t1902 files, `tp-commit --check`, result.json (`no_push`, `message` for the chat, cells:
     note-first, driver-mode, provenance-row, job, first-layer, note-ltx-rt-mac).
- Provenance row for the report: the `prov`, `load`, `lineage`, `prov_end` and `tensor` rows of `loc.jsonl`.
