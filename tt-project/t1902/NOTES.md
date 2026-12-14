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

## 09:45 PST: job 260 read, CPU check done; answer below (run 7443)

- Job 260 (tag loc1): rc 0, 80 s broker time, box-hours row written by `send.sh`. No second job. Rows and logs in
  `/home/smarton/fasth3/data/t1902/loc1/` (loc.jsonl sha256 8d8c1768124004e85d16bcffad6353d3e9b8e09b9cc995544c276b97aaebdc47);
  all 248 tensors stay on the box under `/mnt/raid/smarton/fasth3-d30u08/t1902/out/loc1/t/{A,B}/` (a `tensor` row each).
- Checks inside the job: input = saved bytes; plain A1 and B1 bit-equal to task 1892's saved encodes; A2 = A1, B2 = B1;
  hooked = plain for both shapes (taps do not change the output).
- **First differing tap, channel 1: `p.proj`** = `pre_block.proj`, Linear 2048 -> 32 on `norm3(x)`. Last equal before
  it: `p.norm3` (own 76 rows bit-equal; A's 528 pad rows non-zero there, max 0.4355). Channel 0 equal at all 135 taps.
  All earlier taps equal on both channels (convs, snakes, residual sums, masks, downsamples of b1-b5, t.snake, t.conv),
  and p.norm1 and every p.attn.* tap too. Differing ch1 taps: p.proj, p.hidden, p.norm2, p.mlp.norm, p.mlp.w0/w1/w2,
  p.out, mean, logs.
- At p.proj ch1: 4 of 2432 values differ (time rows 14, 17, 24, 46), each by one unit in the 10th mantissa fraction
  bit, max abs 0.0078125 (tensor max 18.2). At mean/logs: time rows 14, 17, 24, mean max abs 6.97e-4, logs 4.17e-4.
- **Boundary kind: a program difference.** norm3 and the Linear are row-wise, the own rows of the input are bit-equal
  and the weights are the same, so pad rows, slice edges, masks, residuals and downsamples are out. What differs is
  the matmul program: `_linear` in `models/tt_dit/layers/linear.py` at 0ef5cfaa8ead (`MAX_1D_MATMUL_ROWS = 128`)
  sends at most 128 rows to `ttnn.linear` with a 1D matmul config and more rows to `ttnn.experimental.minimal_matmul`.
  Own length: 76 rows; fixed shape: 604 rows. Read from code and tap shapes; the job did not record the program per tap.
  Under the same rule: p.attn.proj (32 -> 32) and p.mlp.w0/w1/w2: bit-equal wherever their input is equal (ch1
  attn.proj; ch0 all of them, and ch0 p.proj). Not under it: p.attn.qkv (passes `default_block_size=(4, 4, 4)`, so
  minimal_matmul in both shapes). CORRECTION of my earlier wording: qkv is not "under the same switch".
- **Which shape moved: CPU cannot tell** (`cpu1902.py`, `cpu1902b.py`; rows cpu.jsonl 25835e76..., cpu-b.jsonl
  9d5f0344...). fp64 `x @ W.T + b` on the shared input (B's p.norm3; weights of the safetensors, extract
  `w/pre_block_proj.pt` 3b990d7f...): mean abs error A 3.9039e-3, B 3.9027e-3, max 1.975e-2 both; torch fp32 2.9e-7.
  Of the 4 values A is nearer at 2 (rows 14, 24), B at 2 (rows 17, 46). Neither shape equals torch fp32 at any value.
  Both shapes' values carry at most 11 mantissa fraction bits (bulk 10). CPU rounding models (f16/bf16 of x, W, out)
  match at most 261 of 2432 values (bf16 output; 80 with f16 output): the op's arithmetic is not reproduced on CPU.
- Saved accept rows of task 1892 (`/home/smarton/fasth3/data/t1886/{par,edge}/accept.txt`), F=1: every length above
  128 own rows is A==B True (151-153, 255, 531-533, 603, 604 hops); at most 128 own rows: 1, 799, 800, 801, 60000,
  61600 samples True; 60800 and 60801 False. Fits the row rule (misses only where the two shapes take different programs).
- Left to do in this run: replies to ltx-rt-mac (`ttp note --reply cfc436bdf20ece2b`), `ROWS voice encode first layer:`
  note, tp-commit, result.json in run 7443 (`no_push`). Ledger entry #10507 (staged folder on the box) stays open:
  it holds the saved tensors.

## 09:50 PST 12-14: sent, hand-off written (run 7443)

- Replies to ltx-rt-mac's note cfc436bdf20ece2b: 33d6d16d6c3359d1 (the answer, 3798 characters, sha256 dea491b2c66b) and 3ea1e735dc3159ef (provenance row, hashes, the 4 values, 3932 characters, sha256 697f2d619896). Both wait in the inbox until the Mac's daemon calls.
- Result note `ROWS voice encode first layer:` posted.
- Coordinator's update 09:31 PST: `ttp machines change edit 8743 --expires 7d` gave `edited #8743 yyz2-d30u08: task 1663: job body, job folders and fetch records beside ledger 8731 ...` (renewed, not refused).
- Ledger entry 10507 (this task's staged folder on yyz2-d30u08, with the 248 saved tensors under out/loc1/t) stays open.
- Nothing left in this task. No second job, no fix, nothing on ltx-rt. A change of pre_block.proj's matmul program would be a proposal: ltx-rt-mac first, then the coordinator's word.
