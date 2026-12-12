# Task 1495 notes (head dip and repaint: the card's two-pass workflow on the authors' code on CPU)

State on 2026-12-08 02:00 PST (run 5541). No clip rendered yet, no device job, no change to our tree.
The ssh route to the Beanfield hosts is down (the user's Mac sleeps, back about 09:00 PST 12-08).

## Orders in force
- Spec of task 1495, as changed by the coordinator's update of 01:45 PST 12-08 (it wins where they differ):
  at most 2 clips, both seed 43: arm W (the card's workflow as shipped, start picture also fed as
  `ref_image_0`) first, arm N (reference node's picture taken out, what our tree runs) beside it on a
  second host when one is free, never ahead of W. No seed-44 pair. Beanfield hosts only
  (yyz2-d35u08, yyz2-d30u08, yyz2-d35u02), a clip may take up to 32 h there, state saved after each
  forward. No exabox for these clips. One render a host; yyz2-d26u02 holds another render of ours.
- Interim read: when pass 1 ends, decode its small latent as it is (896x512) and look at frames 0-24
  (head over frames 1-8, shop sign at frames 12 and 24); note headed `ROWS head-dip authors-cpu interim`,
  marked as the small pass, no verdict.
- After the first forward: a note with the measured seconds a forward and the corrected estimate.
- The detached render carries a model-free watcher that reads Quad's row for its host every 5 min;
  when the row turns busy or a team asks the box back, the running forward's state saves and it stops;
  then a note to Quad and a resume elsewhere.
- Outcomes are in Addendum 18 of the rule file (below).

## Done
1. Rule addendum (cell `rule-addendum`): Addenda 17 (01:38 PST) and 18 (about 01:55 PST) appended to
   `/home/smarton/fasth3/private/head-dip/RULE.txt`; 630 lines, sha256
   `e5d9b3d16972d9162f28d52fbc53b07af44a9ccf62103c975d1b94200c31bbaa`. Never rewrite that file.
   Thresholds: dips at D >= 6 px, clean under 3 px, between is 'between'; background lost at sign-window
   flicker over 1.0 grey level a frame or a repaint by eye. Small-pass windows = the 1344x768 windows x 2/3
   (sign window 767,200,128; fur window 67,220,213,160, margin 11); a D there is in small-clip pixels and
   also times 1.5, marked.
2. Driver (cell `driver-smoke`): `ref1495.py` (commit 23da5d86eb77, then `--decode-p1` added).
   `--arm N|W`, `--split-attn`, `--tokens-only`, `--decode-p1`, `--max-forwards N` (exit 7 after N new
   forwards), `REF1495_DEADLINE` (exit 8), `REF1495_YIELD_CMD` (exit 9). Each forward's state is saved as
   `{p1,p2}-fwd-{n}.npy/.json` and replayed on a resume. Defaults are the card's: seed 43, 896x512 then
   1344x768, 243 frames, lcm, 8 steps `simple`, 3 refines `linear_quadratic` at denoise 0.3, shift 12 (video)
   and 3 (audio), fp32, whole flow under `torch.inference_mode()`.
   `--decode-p1`: after pass 1, drops the diffusion model, decodes `p1-latent-video` whole to
   `frames-p1/NNNN.png` and writes `frames-p1.json`; the model loads again for pass 2 (about 1 min).
   Compiled only; first real run is on the render host.
3. Smoke on blx04 (4 threads, through `fasth3-cpu`, `smoke1495.sh`; logs `smoke-N.log`, `smoke-W.log`):
   - arm N, tiny (192x128 then 320x192, 22 frames, seed 43): exit 7 as designed; model loaded in 28 s
     (75.5 GB held, 113.0 GB peak); pass-1 sigmas 1.0, 0.988235, 0.972973, 0.952381, 0.923077, 0.878049,
     0.8, 0.631579, 0.0; forward 1 of 8 in 99 s; 151 s in all.
   - arm W, `--tokens-only`: exit 0 in 40 s; node 11 reached the tokenizer with 1 reference item
     (image, 1x128x192x3); the token list has 265 entries, 264 ints and 1 image entry. So the tokenizer
     puts the picture in even though the prompt has no `<Picture 1>` tag.
   - blx04 compute used: about 3.5 of the 10 minutes allowed.
   - Not proven yet: arm W's text-encoder forward with the picture, and a forward with `minimax_refs`.
     Both come in the first minutes on the render host.
4. Weight files (published sha256 by Hugging Face metadata; sizes match the local files):
   - v1t: `TenStrip/10Eros-Max@e2411fbe43e7a4629e271aba9aad68fe3a5c0137`
     `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`, 40,222,982,712 bytes,
     `204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b` (`tt-project/t1437/bffetch1437.sh:82`).
   - text encoder: `Comfy-Org/MiniMax-H3@4b53a35191437de05370da548e59aeabe2a5a09a`
     `text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors`,
     `600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d`.
   - video VAE: same repo, `vae/minimax_h3_video_vae_fp16.safetensors`,
     `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522`.
   - audio VAE: same repo, `vae/minimax_h3_audio_vae_fp32.safetensors`,
     `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48`.
   - upscaler: `LBH-123-AI/Minimax_h3_latent_Upscaler@85a0187096046badc0a71ab6bd6be182ab06c0f4`
     `minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`,
     364,308,928 bytes, `6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909`.
   On the render host each file is fetched by curl from these pinned revisions and checked by sha256 there
   (as `tt-project/t1437/bffetch1437.sh:75-87` does); the check lines go in the job log.

## Findings (sources: the workflow file and the ComfyUI node source)
1. The card's workflow as written feeds the start picture as a reference image.
   Workflow subgraph 'Starting-image two-pass generation', node 11 `MiniMaxH3ReferenceToVideo`
   (widgets "", 1344, 768, 124, "match"): `ref_images.ref_image_0` comes from top-level node 190
   (`ImageResizeKJv2`: the start picture cropped to the final size); the video VAE and the audio
   VAE are connected; width and height are the pass-1 size. Its conditioning (with `minimax_refs`)
   goes through both `MiniMaxH3AddGuide` nodes (181, 182) to both passes.
   Node source: `/home/smarton/fasth3/data/t1125/comfyui/comfy_extras/nodes_minimax_h3.py:307-382`.
   Tasks 1342 and 1437 called node 11 with no reference: that is arm N, what our tree runs
   (our request checks refuse reference pictures with a start picture, `policy.py:635`).
2. Attention on CPU: `comfy/ldm/minimax/model.py:207` calls `optimized_attention`; with the driver's
   options (`--cpu --fp32-unet --fp32-vae --fp32-text-enc --disable-dynamic-vram`) that is ComfyUI's
   `attention_sub_quad` (sliced by memory, same arithmetic), not one unsliced product. The 22-frame and
   107-frame runs of tasks 1342 and 1437 ran the same function. So the earlier worry (1.2 TB for pass 2)
   does not hold as written; pass-2 memory is still unmeasured. `--split-attn` (`attention_split`) stays
   an option if pass 2 runs out of memory. The card's block-sparse attention (10%) runs on CUDA only; the
   CPU run is full attention. A verdict says which attention ran.
3. Time for one 10 s clip (243 frames = 72 latent frames), fp32, ESTIMATE:
   - Pass 1 (896x512): 32,256 tokens a forward, the same count as the 107-frame 1344x768 forwards measured
     at 4,161-4,572 s each on Beanfield hosts at 26 threads (`tt-project/t1437/STATE.md:16`). 8 forwards:
     about 9.6 h.
   - Pass 2 (1344x768): 72,576 tokens, never run. By operation count about 3.85 times a pass-1 forward:
     about 4.6 h each, 13.8 h for 3.
   - Small-pass interim decode about 0.5 h; final decode 1.1 h or more (107 frames at 1344x768 took 1,716 s;
     243 frames is 2.27 times the pixels, its memory peak is not known); text encode, guides, upscaler
     0.3-0.5 h.
   - Total about 25 h a clip at 26 threads (28 threads on cores 4-31: perhaps 7% less).
   - Memory: the 107-frame render held 87 GB (`tt-project/t1437/STATE.md:65`).

## Beanfield procedure (from records; scripts not written yet)
- Model: `tt-project/t1469/bean/go1469.sh` (box checks, Quad note, change record, staging, start by
  `ttp detach --remote <box> --dir <T>/detach <name> -- env CPUS=4-31 THREADS=28 bash <T>/bin/job.sh`,
  guard and watch), with `job1469.sh`, `stage1469.sh`, `watch1469.sh`, `watchdog1469.sh`, `busy1469.sh`.
  On-box fetch as `tt-project/t1437/bffetch1437.sh` (venv, ComfyUI tarball checked by sha256, weights by curl).
- Folder on the box: `/mnt/raid/smarton/fasth3-t1495` (never `/`). Cores 4-31, 28 threads (off 0-3 and 32-35;
  weka polls on cores 1 and 2). At least 220 GB of memory available and 150 GB of disk free.
- Before each start: Quad's row free in `/home/smarton/quad/results/yyz2-803/box-status.tsv`, tt-buddy's
  `/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json`, `ttp occupancy <box> --step test`,
  `ttp machines change list` (task 1469 may hold yyz2-d30u08), `lsblk` and `df` on the box.
  Note to Quad before the start and at the end; `ttp machines change add <box> "task 1495: ..." --undo
  "ssh <box> rm -rf /mnt/raid/smarton/fasth3-t1495" --expires 3d`.
- Route ports on blx04's loopback: yyz2-d30u08 2251, yyz2-d35u02 2252, yyz2-d35u08 2253 (yyz2-d26u02 2254 is
  not for this task). Probe: `ss -ltn | grep -Eq '127\.0\.0\.1:225[1-3] '`.

## Exact next step
1. Write `tt-project/t1495/bean/` (go, stage, job with one forward a piece and the 5-minute watcher on
   Quad's row, status), from task 1469's scripts; `bash -n`, `ttp killscan`, commit.
2. When the route is back: start arm W (`--arm W --decode-p1`) on the first free allowed host; after forward 1
   note the seconds a forward; start arm N on a second host when one is free.
3. After pass 1 of a clip: fetch `frames-p1/0000-0024.png`, read them, send the interim note.
4. Finished clips: measures (D on frames 1-8, sign-window and leaves flicker, background kept, luma and detail
   at frames 0, 8, 24, 120), played with the 8x difference video, then the outcome by Addendum 18 and the
   notes headed `ROWS head-dip authors-cpu`. Remove everything from the hosts; end notes to Quad.

## Added 02:35 PST 12-08 (end of run 5541)
- `bean/` scripts written by a subagent from task 1469's (836 lines: go1495.sh, job1495.sh, watch1495.sh,
  stage1495.sh, busy1495.sh, boxstat1495.sh, watchdog1495.sh, status1495.sh, clean1495.sh). Checked only by
  `bash -n`, `ttp killscan` and a stub test of the piece loop (3 pieces exit 7, then 0; the stop file ends it
  between pieces with exit 75). NEVER RUN ON A BOX and not read line by line by this run: the next standard run
  reads go1495.sh, job1495.sh and stage1495.sh once before the first launch.
  Launch: `tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on
  its render" go1495W -- bash /home/smarton/fasth3/tt-metal/tt-project/t1495/bean/go1495.sh W` (then `N`).
  Markers on blx04 in `/home/smarton/fasth3/data/t1495/<ARM>/`: FWD1, P1-FRAMES, CLIP, FAILED, EXIT, `progress`.
  Leaving a box is graceful only (after the running forward: up to 75 min in pass 1, 4-5 h in pass 2);
  `touch <ARM>/STOP-NOW` on blx04 is the scripted stop at once (untested). Resume on another box is scripted,
  untested. Weights come by curl from the pinned revisions with sha256 checks (job1495.sh:54-123).
- Hosts: yyz2-d35u02 is out for now (`machines.allowed` does not name it; Quad's row reads held until the user
  releases it). Left: yyz2-d35u08 and yyz2-d30u08 (rows free at 02:33 PST, `until` 02:48 and 04:05 PST).
  Route probe for those two: ports 2253 and 2251.
- Card against our tree, this recipe (subagent's table; our side read from origin/ltx-rt 9ef37adb150f
  `models/tt_dit/pipelines/minimax_h3/` and ltx-server `ltx_server/h3.py`): same: 8 steps simple, lcm, shift 12/3,
  no CFG, upscaler weights, 3 refines linear_quadratic denoise 0.3, keyframe aug 0.999. Differs:
  (a) reference feed: card yes (sub11 from n190), ours refused (`policy.py:633-635`) = arms W and N;
  (b) noise: card one seed for both passes, ours seed+1000 in the refine (`pipeline_minimax_h3.py:248-254`);
  (c) keyframe latent: card the VAE mean, ours a seed-42 sample (`tt-project/t1490/drive_t1490.py:19-20`);
  (d) attention: card 10% sparse (n100, CUDA only), ours and this CPU run full;
  (e) files: card quantized (n30, n15, n3), ours v1t bf16, this CPU run fp32;
  (f) sizes: card default 0.3 MP then 1 MP, ours and both arms 896x512 then 1344x768 (the served sizes);
  (g) post: card RTX x1.3 and film grain 0.005, ours a temporal filter; the arms measure lossless frames, no post.
  (b) and (c) are on the authors' side in both arms; they are the first suspects for the compare if N is clean.
- Spend: this run used about $31 of the task's $40 (two subagents took about $18).

## Added 05:35 PST 12-08 (run 5606: the launch)
- Route back at 05:24 PST: ssh answers on yyz2-d35u08 (517 GB available, load 3.3) and yyz2-d30u08.
- Quad's rows at 05:24 PST: d35u08 free, until open; d30u08 busy (reliability soak, pid 3443843, until unknown);
  d35u02 held (lent to SYSENG until the user releases it). So one host only: arm W on yyz2-d35u08; arm N has no
  second host yet (d26u02 holds another render of ours and is in NEVER).
- Read go, job, stage, watchdog, busy, watch, boxstat, status: no defect found that blocks a launch.
- Watcher change (commit d44de2747b93): one `ttp progress report result --key t1495-<ARM>-p<pass>-<n>` per kept
  forward (files in `<ARM>/reported/`), so obligation o569 stays on time during the render.
- Launched 05:26 PST: `ttp detach --resumable --step none --idle-ok ... go1495w -- bash .../bean/go1495.sh W`
  (pid 2618583; log and rc in `tt-project/state/runs/5606/go1495w.{log,rc}`; the chain's own log is
  `/home/smarton/fasth3/data/t1495/W/go.log`). Its first look refused d35u08 on tt-buddy's stale row (05:17 PST,
  unreachable); tt-buddy's row of 05:27 PST reads reachable, free. The chain looks again every 4 min.
- One-line state, no ssh: `bash tt-project/t1495/bean/status1495.sh W` (and `N`).

## Added 05:36 PST 12-08 (run 5606: the chains that wait now; this replaces the launch above)
- No host could be taken at 05:32 PST. Quad's rows (file of 05:29 PST): d35u08 `free` but only until 05:56 PST
  (next Quad task #15240, moving tray-test caches off the root disk, files only); d30u08 `busy` (run.sh pid 879,
  until unknown); d35u02 held (lent to SysEng) and not in `machines.allowed`. The chain takes a box only when the
  row reads free and `until` is open or at least 2.5 h ahead (`TAKE_S`=9000). Nothing started on any box: no
  staging, no machine change record, no start note to Quad yet (the chain does those when it takes a box).
- `go1495w` (the first launch) was stopped by its pids (my own; rc 143) and replaced, because its 3 h search was
  too short. `go1495.sh` now takes `FIND_S` and `WAITW_S` from the environment (commit 8c4b35ce9835).
- Running detached on blx04 since 05:32 PST (logs and rc in `tt-project/state/runs/5606/`):
  - arm W: `ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" go1495wb --
    env FIND_S=43200 bash /home/smarton/fasth3/tt-metal/tt-project/t1495/bean/go1495.sh W` (chain pid 3112771 in
    `W/chain.pid`): looks every 4 min for 12 h (until about 17:32 PST), then exit 7.
  - arm N: `... go1495nb -- env WAITW_S=64800 FIND_S=86400 bash .../bean/go1495.sh N` (chain pid 3141580):
    waits up to 18 h for W's `started=` line, then looks up to 24 h for a second host. Never ahead of W.
- Note to Quad 0acf8ca89d189f07 (05:33 PST): may a CPU-only render run on d35u08 through file-only tasks such as
  #15240, and can the row show that. An answer changes nothing by itself: only the row decides a start.
- Note to the coordinator at 05:33 PST: no Beanfield host free, with the reasons (update, point 1).
- Markers in `/home/smarton/fasth3/data/t1495/<ARM>/`: `go.state` (box taken), `FWD1` (the watcher sends the
  `RATE:` note itself), `P1-FRAMES` (frames 0-24 of the small pass are in `<ARM>/frames-p1/`), `CLIP` (clip in
  `<ARM>/out/`, checked), `FAILED`, `EXIT` (the chain's exit code).
- Next step by marker:
  - `W/EXIT` 7 or 6 (no box): read Quad's rows, say so in a note, launch the same command again.
  - `EXIT` 2 (left, state saved in `<ARM>/state`): tell Quad, launch again with `RESUME=1` in the env.
  - `EXIT` 5 or 1: read `<ARM>/go.log`, `FAILED` and the job log's first error line; fix; launch again. Arm W's
    text-encoder forward with the picture and a forward with `minimax_refs` are unproven until the first minutes
    on the box.
  - `W/P1-FRAMES`: read `W/frames-p1/0000..0024.png` (head over frames 1-8, sign at 12 and 24, windows x 2/3),
    send the note headed `ROWS head-dip authors-cpu interim` (small pass, no verdict), wait on `W/CLIP`.
  - `W/CLIP`: the measures of step 3, the outcome by Addendum 18; if W dips, stop N by its recorded pid.
  - At the end of each arm: `bash tt-project/t1495/bean/clean1495.sh <ARM>`, end note to Quad, close the machine
    change record, `ttp obligation receipt o569`.
- Wait probe of a hand-off: `bash tt-project/t1495/bean/wake1495.sh` (exit 0 on a marker not listed in `<data>/handled`, or a chain gone without its exit code; 1 while none).

## Run 5620 (12-08, 05:50-06:20 PST): first take lost, new rules in the chain

What happened
- 05:37 PST arm W's job bean1495w started on yyz2-d30u08; its set-up ended 05:43:54 PST. Quad asked the box back
  (its repair check #15302 ran there); job stopped 05:48 PST with rc 75, 0 forwards saved, nothing to fetch.
  Quad's note 6569967569b1609e: our folder /mnt/raid/smarton/fasth3-t1495 can stay. Machine change #8178 stays open.
- Coordinator's orders of 05:50 and 06:07 PST 12-08, now in go1495.sh (commits be722edc5072, 54eb3851b8d3):
  a box is taken only after Quad's row reads free with others_device_ok yes on two reads 3 minutes apart
  (from two different writes of the row); the guard reads the row every 2 minutes and stops the render at once
  (STOP-NOW, TERM to the driver, rc 76, the forward under way is lost) when the row is no longer free; a near
  `until` or others_device_ok not yes is a soft leave (the forward under way is saved first, rc 75).
  tt-buddy gets a note before each start beside Quad's. Per-box hold file `$DA/hold-<box>` (text = reason).
- /home/smarton/fasth3/data/t1495/hold-yyz2-d35u08 exists: no CPU render there while task 1486's timing jobs run.
  Remove it only once task 1486 has ended (`ttp task FastH3 show 1486`).
- Task 1446 read at 06:09 PST: all cells done, no folder and no process of it on yyz2-d30u08. So yyz2-d30u08 is
  task 1495's once Quad's row reads free twice. yyz2-d26u02 (task 1469's render until about 11:30 PST, a shared
  host with a broker) is in NEVER: using it needs the coordinator's word and task 1469's pause logic.
- loop1495.sh W|N: runs go1495.sh with RESUME=1 and launches it again after each exit 2 (left, state saved).
  Ends with go1495.sh's rc otherwise; exit 8 = 4 leaves in a row with no new saved forward (stalled) or 40 launches.
- Arm N is not launched: `N/chain` is in $DA/handled so the wake probe skips it. N starts only while W renders or
  after W's clip (w_ahead in go1495.sh) and needs a second box; none is open now (d35u08 held, d35u02 lent away).
  To launch N later: remove the `N/chain` line from $DA/handled, then the same detach line with N.

Launch line (arm W)
  tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" \
    --results '../data/t1495/W/state/p*-fwd-*.npy' go1495we -- \
    env FIND_S=43200 bash /home/smarton/fasth3/tt-metal/tt-project/t1495/bean/loop1495.sh W

Wait probe: bash tt-project/t1495/bean/wake1495.sh (exit 1 while it waits). Next step by marker under
/home/smarton/fasth3/data/t1495/W: P1-FRAMES -> look at frames 0-24, send `ROWS head-dip authors-cpu interim`, add
`W/P1-FRAMES` to handled; CLIP -> measures, 8x difference video, Addendum 18 outcome, clean1495.sh W; EXIT -> read
the tail of W/go.log (8 = stalled: say so to the coordinator; 7 = no box in FIND_S: launch again); FAILED -> its text.

Open risk, told to the coordinator: with an at-once stop whenever Quad's row turns busy, a forward (about 75 min
in pass 1, 4-5 h in pass 2) only finishes in a gap of that length between Quad's runs on the box. Ways out: a save
inside a forward (driver change), or yyz2-d26u02 after task 1469's render with its pause logic.
(run from the project root; the results glob must be relative. Launched so at 06:11 PST 12-08 as go1495we, pid 2598238,
log and rc in tt-project/state/runs/5620/. A later launch takes a new name.)
Sent in run 5620: the `update:` acks of the 05:50 and 06:07 PST orders, the state note of 06:15 PST (no host free, the
risk above), obligation progress o569. Not yet sent: the interim rows, the final rows, the obligation receipt.

## Run 5649 (12-08, about 06:50-07:10 PST): the chain looks at every listed Beanfield host
Coordinator's order of 06:46 PST 12-08 (user message id 3833: 'but move device and cpu work to other available boxes
when possible.'): do not wait for yyz2-d30u08 alone.
- `bean/go1495.sh` (commit 591ba017a0d5): the candidates are the Beanfield hosts of `ttp config FastH3 machines.allowed`
  at launch, yyz2-d30u08, yyz2-d26u02, yyz2-d35u08 first (today also yyz2-c31u02). Left out by name: the serving boxes
  yyz2-c28u02, yyz2-c28u08, yyz2-b20u20 (Quad's and tt-buddy's rows: sulphur and tt-buddy only), and any host whose
  Quad row says "serving box" or "stream box". A host is taken only when: Quad's row reads free with others_device_ok
  yes on two reads 3 minutes apart, tt-buddy's row reads free=True, the look on the box finds no other FastH3 render
  and no tray test, and the cores it would take are idle over 3 s (`busy1495.sh cores <list>`: avg <= 10 %, no core
  over 50 %). Cores: 4-31 with 28 threads; on yyz2-d26u02 6-31 with 26 threads (4, 5 and 36-41 are our push checks').
  The notes to Quad and tt-buddy, the machine change record and the start note name the host and its cores; the chain
  sends them at the start (one each). The guard stops the render at once when the row turns busy or names it a
  serving or stream box.
- `bean/busy1495.sh`: new mode `cores <list>`; a push check of ours on the box (cwd under
  /mnt/raid/smarton/fasth3-checks or `/ttp-check.`) is an info line, not a foreign process.
- yyz2-d26u08 (Quad's note bf3f77901b5c291e: its tray test ended): not a candidate. machines.allowed does not name
  it, tt-buddy's `never` list has it, and Quad's row says others_device_ok no (tray 1 ASIC 5 fault, DIIM-915).
- Hosts as read 06:55-07:01 PST: yyz2-d26u02 has task 1469's reference render (pid 1809752, ref-s44, 145 GB): one
  render per host, so it waits; yyz2-d30u08's Quad row turned free at 07:01 PST (tt-buddy's row of 06:59 PST still
  not free; it refreshes about every 10 min); yyz2-d35u08 held by our file for task 1486 (still running) and Quad's
  row gave it only until 07:01 PST; yyz2-c31u02 others_device_ok no (tray 4 PCIe fault).
- The old chain (detach go1495we, run 5620) was stopped with `ttp detach --stop`; the new one is detach `go1495wf` of
  run 5649 (rc file tt-project/state/runs/5649/go1495wf.rc), same launch line as above, FIND_S=43200 (12 h).
- Machine change #8178 (yyz2-d30u08, staged files under /mnt/raid/smarton/fasth3-t1495) stays open: the chain uses
  the staging again when it takes that host; `clean1495.sh W` at the end covers every box of go.state.
Next step: the wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker as in "Run 5620" above (P1-FRAMES:
interim rows; CLIP: measures, 8x difference video, Addendum 18 outcome, clean-up; EXIT 7: launch again; EXIT 8: read
the tail of W/go.log). Arm N: remove the `N/chain` line from /home/smarton/fasth3/data/t1495/handled, then the same
detach line with N (it never starts ahead of W and takes a second host).

### Run 5649, later (07:06-07:10 PST)
- The first round on yyz2-d26u02 was refused on "the box's lock is held": a push of ours (task 1457, `ttp push`) holds
  that lock in shared mode while its checks run there. Commit 7d4ffe01ad51: the lock is read with
  `ttp lock --probe --shared` (our checks run beside the render; an exclusive holder, rc 75, is a wait and not a
  counted refusal), and a host left out after 5 refusals comes back after an hour.
- The idle-cores read works on the hosts: yyz2-d30u08 `cores=4-31 n=28 avg=0 max=2`, yyz2-d26u02
  `cores=6-31 n=26 avg=82` (task 1469's render).
- Chains now running, both from run 5649: arm W = detach `go1495wg` (FIND_S=43200), arm N = detach `go1495nb`
  (FIND_S=86400 WAITW_S=43200; `N/chain` is no longer in $DA/handled). N looks at no host until W's render runs,
  then takes a second host (one render a host).
- /home/smarton/fasth3/data/t1495/hold-yyz2-d35u08 stays while task 1486 is open (queued at 07:03 PST); remove it
  once `ttp task FastH3 show 1486` reads done.

## Run 5671 (12-08, 07:24-07:35 PST): staging refused yyz2-d26u02, fixed, chain launched again
- Woken by W/FAILED: the chain took yyz2-d26u02 at 07:23 PST (Quad's row free twice, tt-buddy free, cores 6-31 idle;
  notes to Quad and tt-buddy sent, machine change #8207 recorded), then `bean/stage1495.sh` refused it: it still had
  the first three-host list (yyz2-d35u08, yyz2-d30u08, yyz2-d35u02). Nothing was copied to the host.
- Commit e4d613782668: `stage1495.sh` and `clean1495.sh` take any yyz2-* host that machines.allowed names, never
  yyz2-c28u02, yyz2-c28u08, yyz2-b20u20 or yyz2-d26u08. `clean1495.sh` removes only /mnt/raid/smarton/fasth3-t1495
  (our push-check and scoring folders on yyz2-d26u02 stay).
- W/FAILED moved to W/FAILED.<epoch>. Arm W's chain runs again as detach `go1495wh` of run 5671 (same launch line,
  FIND_S=43200; rc file tt-project/state/runs/5671/go1495wh.rc). Arm N's chain (detach go1495nb, run 5649) still runs
  and waits for W's render.
- 07:29 PST: no host passes yet. yyz2-d26u02: cores 18, 20, 21, 25 at 100 % (4 processes, most likely our own scoring
  or push checks; not read further), so "not idle"; yyz2-d30u08: Quad's row free on the first of two reads;
  yyz2-d35u08 held by our file for task 1486; yyz2-c31u02 closed by Quad. The chain reads again every 4 minutes.
- Machine changes open: #8178 (yyz2-d30u08, staged folder) and #8207 (yyz2-d26u02, nothing on the host yet); both
  close with `clean1495.sh W` at the end.
Next step: wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker as in "Run 5620".

## Run 5765 (12-08, 10:35-11:00 PST): yyz2-d35u08 opened by the coordinator's update of 13:35 EST

State at the start: no clip, no saved forward (three starts on yyz2-d30u08 were stopped by Quad's row, see above).
The update: task 1486's timing chain on yyz2-d35u08 is over, our hold file goes, the host may take the render with
room left for task 1517's device jobs, gone by 22:00 EST 12-08 (Quad's task #15376 starts there 22:15 EST), change
record with `--expires 2026-12-10`.

Done
- `hold-yyz2-d35u08` removed from the data folder (it was ours).
- go1495.sh, commit 6142adb627c7:
  - `cores_of`: yyz2-d35u08 gets cores 8-31, 24 threads (cores 0-7 and every sibling thread stay free).
  - `TAKE_S` 14400, `LEAVE_S` 6600, new `HARD_S` 1500: a box with an until time is taken with 4 h or more ahead; the
    stop file (no new forward) is written 110 min before the until time; STOP-NOW (driver stopped at once, saved
    forwards kept) 25 min before it. On yyz2-d35u08 today: leave asked 17:25 PST, hard stop 18:50 PST (21:50 EST).
  - `until_of`: the earlier of Quad's until cell and our own file `<data>/until-<box>` (one line, the cell's format;
    ignored once 3 h past). `until-yyz2-d35u08` holds `19:15 PST 12-08` in case Quad's row changes.
  - the notes to Quad and tt-buddy give the end time instead of "about 25 hours"; the change record of yyz2-d35u08
    expires 2026-12-10.
- Old chains stopped with `ttp detach --stop` (go1495wh of run 5671, go1495nb of run 5649), both relaunched from
  run 5765: go1495wi (arm W) and go1495nc (arm N), same launch lines as above (N: `--results` on N/state,
  `FIND_S=86400 WAITW_S=43200`).

What one slot on yyz2-d35u08 gives (ESTIMATE): set-up about 1 h, then first-part forwards of about 80 min at 24
threads: 4 or 5 of the 8 by 18:50 PST. The clip needs about 25 h in all, so it goes on from the saved forwards on the
next free host (the loop relaunches go1495.sh with RESUME=1; yyz2-d35u08 again once its row reads free with 4 h ahead).

Exact next step: unchanged. Wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker under
/home/smarton/fasth3/data/t1495/W: P1-FRAMES -> interim rows, CLIP -> rows and look, outcome by Addendum 18,
`clean1495.sh W` (closes the change records of yyz2-d30u08 #8178, yyz2-d26u02 #8207 and the one of yyz2-d35u08),
end notes to Quad. After 19:15 PST 12-08 remove `until-yyz2-d35u08` only when the coordinator or Quad's row says the
host is free again (the file ignores itself after 22:15 PST).

State at the hand-off of run 5765 (10:50 PST = 13:50 EST 12-08): yyz2-d35u08 was NOT taken. Chain W's first free
read of it was at 10:39:53 PST; at 10:45 PST Quad's row turned to `cpu-only` (Quad CPU-only test shard, no device,
pid 2515699, until unknown, others_device_ok yes), so check_box refuses it ("Quad's row is not free (cpu-only)"),
as the update orders (a row that is not free wins). Nothing staged there, no change record for it. Other hosts:
yyz2-d30u08 busy (Quad), yyz2-d26u02 task 1469's render, yyz2-c31u02 busy. 0 clips, 0 saved forwards.
With TAKE_S=14400 and the cap of 19:15 PST in `until-yyz2-d35u08`, that host can still be taken today only if its row
reads free again (two reads) before about 15:15 PST; after that another host or another day.
Chains alive: go1495wi (pid file W/chain.pid, FIND_S=43200 from 10:39 PST) and go1495nc (N/chain.pid).

## Run 5866 (12-08, 15:18-15:25 PST = 18:18-18:25 EST): the ten boxes of user message id 4245 are out
The update: the owner of ten Beanfield boxes asked for all workloads on them to stop (yyz2-b20u08, c28u02, c31u08,
d27u08, c21u02, d30u20, b20u20, d35u08, d26u02, c28u08). Hosts left for this task: yyz2-d30u08 and yyz2-c31u02.

Done
- Hold files `hold-<box>` for the ten in /home/smarton/fasth3/data/t1495 (check_box reads them each round).
- Commit 44bb0f666bf6: go1495.sh `NEVER` names the ten, `PREF` is "yyz2-d30u08 yyz2-c31u02"; stage1495.sh refuses
  the ten. The chain's host list is now `yyz2-d30u08 yyz2-c31u02` (go.log line of 15:20:18 PST).
- Old chains stopped with `ttp detach --stop` (go1495wi, go1495nc of run 5765). New ones from run 5866:
  go1495wj (arm W, FIND_S=172800 = 48 h from 15:20 PST) and go1495nd (arm N, FIND_S=259200 WAITW_S=172800); launch
  lines as in "Launch line (arm W)" above, N with `--results` on N/state.
- Nothing of ours on the ten: yyz2-d26u02 never got a file (stage1495.sh refused it before any copy at 07:23 PST,
  go.state has no staged line for it; the coordinator read at 18:12 EST that the folder is not there and no process of
  ours runs). Machine change #8207 closed with that evidence. yyz2-d35u08 was never taken, no change record.
  ssh to yyz2-d26u02 is refused by the hook now (known outage: withdrawn), so no read of our own was made.
- Still open: machine change #8178 (yyz2-d30u08: staged folder /mnt/raid/smarton/fasth3-t1495, no process); the
  chain uses it when it takes that host; `clean1495.sh W` removes it at the end.
- `until-yyz2-d35u08` in the data folder is dead text now (the hold file and NEVER win).

State: 0 clips, 0 saved forwards. 15:20 PST: yyz2-d30u08 busy (Quad #15165 parity, next check 15:21 PST),
yyz2-c31u02 busy (Quad #15372 run.sh; others_device_ok no: tray 4 PCIe fault until DC's DIIM-916 repair, which the
chain's check also refuses). The chain reads both every 4 minutes.

Exact next step: unchanged. Wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker under
/home/smarton/fasth3/data/t1495/W: P1-FRAMES -> interim rows, CLIP -> rows and look, outcome by Addendum 18,
`clean1495.sh W`, end notes to Quad. EXIT 7 (no box in 48 h) -> launch again; EXIT 8 -> read the tail of W/go.log.
If the user hands one of the ten back: remove its `hold-<box>` file and take it out of NEVER in go1495.sh and of the
case line in stage1495.sh, then launch the chains again.
Budget: the task had about $17 left at the start of this run; the reading run after a clip (rows, look, outcome) needs
most of that, so a second arm's reading may need more budget from the coordinator.

## Run 5923 (12-08, 17:46-17:52 PST = 20:46-20:52 EST): blx04 rebooted, chains launched again
- blx04 rebooted at 17:43 PST (20:43 EST; a power cycle its device broker announced). Both chains of run 5866 died
  with it (W/EXIT and N/EXIT read 143; `ttp detach --list`: go1495wj and go1495nd lost). The daemon did not start
  them again itself (relaunches 0), it woke the task.
- Nothing was lost: 0 clips and 0 saved forwards before the reboot, no box taken, no process of ours on any host.
- Launched again from run 5923 with the launch lines above: go1495wk (arm W, FIND_S=172800 = 48 h from 17:47 PST)
  and go1495ne (arm N, FIND_S=259200 WAITW_S=172800). Host list unchanged: yyz2-d30u08, yyz2-c31u02 (the ten boxes
  of message id 4245 stay out through their hold files and NEVER).
- First read at 17:47:41 PST: yyz2-d30u08 Quad's row free (the first of two reads 3 minutes apart), yyz2-c31u02 busy.
- Open machine change: #8178 (yyz2-d30u08, staged folder /mnt/raid/smarton/fasth3-t1495, no process).

Exact next step: unchanged. Wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker under
/home/smarton/fasth3/data/t1495/W: P1-FRAMES -> interim rows, CLIP -> rows and look, outcome by Addendum 18,
`clean1495.sh W`, end notes to Quad. EXIT 7 -> launch again; EXIT 8 -> tail of W/go.log; EXIT 143 or a chain gone
after a reboot -> launch both again with the lines above (a new detach name each time).
Budget: about $15 of the task's $70 is left at the end of this run; the reading run after a clip needs most of it.

## Run 6029 (01:10 EST 12-09): yyz2-d26u08 and yyz2-c21u08 added, Quad asked, chains relaunched

Orders: coordinator's updates of 00:45 and 00:51 EST 12-09 (message ids 4346 and 3618): do not wait on one host;
the next waiting render goes to the host CPUs of yyz2-d26u08, 24 threads on the highest cores at nice 19, into
`cpu1495/` inside the lane folder task 1594 made there, and only once the box's lock is free or Quad says by note
that a nice-19 CPU render beside its tray test is fine.

- State: 0 clips, 0 saved forwards. Both chains wait, model-free: detach `go1495wl` (arm W, FIND_S=172800 = 48 h
  from 22:02 PST 12-08) and `go1495nf` (arm N, FIND_S=259200 WAITW_S=172800), both of run 6029, launch lines as in
  "Launch line (arm W)". The old ones (go1495wk, go1495ne of run 5923) were stopped with `ttp detach --stop`.
- Host list now (machines.allowed at launch): yyz2-d26u08, yyz2-d30u08, yyz2-c31u02, yyz2-c21u08. First read at
  22:02 PST: Quad's rows busy on d30u08, c31u02 and c21u08; on d26u08 others hold the lock (Quad task 15456).
- yyz2-d26u08 (host bh-glx-803-d26u08) is a box all projects share for device tests under its ttp lock: 64 threads,
  no /mnt/raid, root disk 417 GB free, about 500 GB memory available, weka polls on cores 1 and 2. What the scripts
  do for it (`SHARED` in go1495.sh):
  - folder `/home/smarton/fasth3-d26u08/cpu1495` (`set_t`, passed on as `T1495`; job1495.sh, stage1495.sh,
    watch1495.sh, boxstat1495.sh, busy1495.sh and watchdog1495.sh read `T1495`, default unchanged);
  - cores 40-63, 24 threads (`cores_of`; job1495.sh allows 40-63 only with that folder), nice 19, idle I/O;
  - no box lock taken for the staging, Quad's and tt-buddy's rows do not gate it and the guard does not stop on
    Quad's row there;
  - gate (check_box): it starts only when our file `/home/smarton/fasth3/data/t1495/quad-ok-yyz2-d26u08` is there
    (Quad's yes; the on-box watchdog is then off, WATCHDOG=0), or when `ttp lock --probe yyz2-d26u08` reads free on
    two reads 30 minutes apart (watchdog on: a tray-test sign stops it at the next saved forward); plus root disk
    300 GB free, load at most 32, memory 220 GB, cores 40-63 quiet, no other FastH3 render;
  - stop: `touch /home/smarton/fasth3/data/t1495/stop-yyz2-d26u08` (the guard stops the driver at once, saved
    forwards kept; while the file is there the box is not taken again).
- Quad was asked at 01:04 EST (note 05f08e9eb222c772: host, cores, nice, folder, "say stop and we stop at the saved
  state"). On Quad's yes: `touch /home/smarton/fasth3/data/t1495/quad-ok-yyz2-d26u08`; the chain reads it within
  4 minutes, tells Quad at the start and needs no relaunch. On a no: nothing to do (the lock gate stays).
- Light files staged at nice 19 at 01:08 EST: 17 files, arm W, under 1 MB (stage1495.sh no longer lists
  yyz2-d26u08 as closed; it takes it only with `T1495` set to that folder). Machine change #8478 (undo
  `ssh yyz2-d26u08 rm -rf /home/smarton/fasth3-d26u08/cpu1495`, expires in 4 days; W/go.state has
  `change.yyz2-d26u08`, so the chain records no second one). #8178 (yyz2-d30u08) is still open.
- Not done: clean1495.sh still refuses yyz2-d26u08 and knows only /mnt/raid/smarton/fasth3-t1495. To clean that
  box: check that no process of ours runs there, run the ledger's undo command, `ttp machines change close 8478`.
- At 21:56 PST the daemon started the lost resumable jobs go1495wj and go1495nd again; each ended with rc 3 (a
  chain ran already): the "loop: launch 1 ended with rc 3" lines in both go.log files are theirs, nothing else.

Exact next step: unchanged. Wait probe `bash tt-project/t1495/bean/wake1495.sh`; by marker under
/home/smarton/fasth3/data/t1495/W: P1-FRAMES -> interim rows, CLIP -> rows and look, outcome by Addendum 18,
clean-up, end notes to Quad. EXIT 7 -> launch again; EXIT 8 -> tail of W/go.log; EXIT 143 or a chain gone after a
reboot -> launch both again (a new detach name each time).

### Run 6029 addendum (01:10 EST 12-09): yyz2-d26u08 load, order o634, the tyo2 hosts

- yyz2-d26u08 read at 01:12 EST: cores 40-63 quiet (avg 0, max 6), but the box's load was 42.53 (over half of its
  64 cores) and Quad's lock is held (Quad task #15456). The gate refuses (load <= 32, lock); the old wait stands.
  On the free-lock path task 1594's lane process (venv python, about 1 core) reads as "process not ours" and blocks a
  start until it ends; with Quad's yes (the quad-ok file) that line is dropped.
- Order o634 (user msg #4379, relayed 01:04 EST: device jobs off blx04, "what's wrong with tyo2 boxes??"): this task
  has no device job and no render on blx04; only the two waiting loops (sleep, ssh reads) run here. Nothing to take out.
- tyo2 read at about 01:22 EST, from blx04 as smarton (ssh works with no extra config): f201 (om-f2-gbh01) 64 CPUs,
  load 4.4, 520 GB memory free; f202 (om-f2-gbh02) 32 CPUs, load 4.2, 490 GB free; om-f3-gbh01/02 32 CPUs each (the
  machine list says sulphur's ErosMax serving: left alone); f102 has the serving tag: left alone. On f201/f202:
  occupancy "free - may run", lock free, Python 3.10 with venv, huggingface.co answers.
  Against a 25-32 h render there now: (1) / (with /home/smarton) has 83 GB free on f201 and 164 GB on f202, the
  render folder takes up to 100 GB; the big disks are /data_models (8.8 TB free), /srv/ltx, /home/ubuntu/Resources
  and /data_bh, none of them ours; (2) both run live LTX processes (f202: ltx-host python at 118 % CPU with 217 GB,
  qemu ltx-edge; f201: qemu ltx-edge, ubuntu's run.sh), and which cores they need is not written down; (3) the chain
  knows only yyz2 hosts. Not started there in this run (budget; no folder or core setting for these hosts).
- To add f201 (best fit: 64 CPUs): a folder on a big disk with its owner's word (sulphur for f201, Quad for f202) and
  the cores LTX leaves free; then in go1495.sh add the host to the BOXES line (it greps only yyz2 names), to SHARED,
  cores_of and set_t; the host and folder cases in stage1495.sh and job1495.sh; the free-disk gate on the folder's
  disk (busy1495.sh facts reads only /); the start note to the host's owner; relaunch both chains under new names.
- Next step: unchanged, by marker (section "Run 6029" above). Quad's answer to note 05f08e9eb222c772 is still open.
- 01:17 EST 12-09: Quad's note 1a301fdced0801d6 (relayed): its run on yyz2-d26u08 ended 00:44 EST, the lock is free.
  The chain read the lock free at 01:06 EST; its second read is due 01:36 EST, then it starts arm W there by itself if
  load <= 32, memory >= 220 GB, / >= 300 GB free and cores 40-63 are quiet (watchdog on, since no quad-ok file).
  Commit a3569f6fbbb1: a process of FastH3's own lane folder on the box (task 1594's venv python, 101 % cpu) no longer
  counts as another owner's process, in the chain's gate (go1495.sh) and in the on-box watchdog (watchdog1495.sh).
  Chains relaunched for it at 01:12 EST as go1495wm (W) and go1495ng (N); go1495wl and go1495nf are stopped.
  User's words of 01:10 EST (order o634, msg #4386): f201 gets the latest ltxserver set up to serve: no render of ours there.

## Run 6064 (01:48-02:10 EST 12-09): Quad's yes for yyz2-d26u08, chain W fixed and relaunched

- Update acted on: Quad's answer of 01:15 EST 12-09 (relayed by the coordinator): the CPU-only render may run on
  yyz2-d26u08 on cores 40-63, nice 19, idle I/O class, no device access, beside its tray test; if Quad asks, pause at a
  saved state (`touch /home/smarton/fasth3/data/t1495/stop-yyz2-d26u08` stops the driver, saved forwards kept).
- 01:51 EST: `/home/smarton/fasth3/data/t1495/quad-ok-yyz2-d26u08` created (the chain's sign of Quad's yes: no lock
  read, on-box watchdog off).
- 01:52 EST: chain W (go1495wm, run 6029) ended rc 1: `go1495.sh: line 204: st: unbound variable`. With the quad-ok
  file the shared-box gate passed every check for the first time, and the facts line read Quad's row variables that
  are only set for the other boxes. Fixed with defaults in commit 7e5af5db638b (temp file renamed over the script).
- 01:55 EST: W relaunched as `go1495wn` (run 6064: `tt-project/state/runs/6064/go1495wn.log` and `.rc`; chain pid in
  `W/chain.pid`), FIND_S=172800. Chain N (`go1495ng`, run 6029) is unchanged and waits for W.
- 01:56 and 02:00 EST: the gate refused yyz2-d26u08 only for "the cores 40-63 are not idle now": FastH3's own lane
  job of task 1594 ran there (`job1594.sh flash b1-065526 570 flashon-d26b ...`, pytest at nice 5 on cores 0-63, at
  most 570 s). The chain reads again every 240 s and starts arm W by itself at the first read with those cores idle
  (avg <= 10 %, no core hot for 3 s). Once the render runs, the guard no longer reads the cores: a lane job that
  starts later shares cores 40-63 with our nice-19 threads (its seconds rows carry the host load, about 24 more).
- Checked for the shared path: `ttp occupancy yyz2-d26u08 --should-stop bean1495w` exits 1 (no stop); stage1495.sh,
  job1495.sh, watch1495.sh and boxstat1495.sh take the folder from T1495, which go1495.sh's `set_t` exports;
  job1495.sh allows cores 40-63 only in that folder. Never run end to end there: after the first start read
  `W/go.log`, `W/stage-yyz2-d26u08.log` and `W/start-<job>.log` for a new error.
- Not done for yyz2-d26u08 yet: clean1495.sh knows only /mnt/raid/smarton/fasth3-t1495. Clean-up there is the undo
  of machine change #8478 (`ssh yyz2-d26u08 rm -rf /home/smarton/fasth3-d26u08/cpu1495`), then
  `ttp machines change close 8478`.
- If the cores gate never passes because lane jobs run back to back (W/progress says so for over an hour): let the
  gate on the shared box leave out FastH3's own lane processes, as commit a3569f6fbbb1 did for the look gate, and
  relaunch W under a new detach name.
- Next step: by marker, as in "Run 6029" (P1-FRAMES: interim rows; CLIP: rows and look, outcome by Addendum 18,
  clean-up, end notes to Quad; EXIT 7: launch again; EXIT 8: tail of W/go.log; chain gone: read the detach log,
  fix, launch again under a new name). 0 clips, 0 saved forwards.

### Run 6064, 02:02-02:10 EST 12-09: the render did not start on yyz2-d26u08, the root disk is short

- Chain W's gate at 02:04 EST (`/home/smarton/fasth3/data/t1495/W/why-yyz2-d26u08.txt`):
  "261 GB free on the box's root disk, 300 needed (the folder takes up to 100)". At 01:52 EST the same disk
  had 345 GB free. FastH3's own lane of task 1594 on that box wrote an 84 GB cache with its first Flash job
  (`/home/smarton/fasth3-d26u08/cache`, about 01:55-02:02 EST); the lane folder now holds about 260 GB
  (models 164 G, cache 84 G, tt-metal 8 G, uv-cache 4 G). Root disk: 879 G total, 69 % used.
- Our folder needs about 100 GB (te 51.5, v1t 35-40, vae 5.2, avae 0.6, upscaler 0.4, venv). The lane's
  models are diffusers shards, so nothing can be shared by hard link with ComfyUI's single files.
- The 300 GB gate (go1495.sh line 193) was NOT lowered. Starting would leave about 160 GB (18 %) on a disk
  that kubelet and containerd of the box use too (default eviction below about 88 GB free, image clean-up
  at 85 % used); one more lane cache of 84 GB would cross that, on a box Quad tests. Not mine to risk.
- Other hosts at 02:04 EST: yyz2-d30u08 busy in Quad's row (#15399); yyz2-c31u02 busy (#15422);
  yyz2-c21u08 busy in Quad's row, load 36, and FastH3's own CPU render cpu1542 runs there (one render a host).
- What starts the render: (a) the lane (task 1594) frees or caps its space on yyz2-d26u08 so 300 GB is
  free: chain go1495wn then starts within 240 s by itself; (b) the coordinator's word for a lower gate
  (then: `MIN_ROOT` is not a variable, edit line 193 by temp file + rename, tp-commit, the chain re-reads the
  script only at its next launch: stop go1495wn with `ttp detach --stop`, launch a new name); (c) one of the
  other three hosts reads free: the chain takes it by itself.
- Chains alive at 02:06 EST: W go1495wn (go1495.sh pid 3486421, FIND_S=172800, so it looks until about
  01:55 EST 12-11), N go1495ng (pid 3557948, waits for W). wake1495.sh wakes on a marker or a dead chain,
  not on a gate that keeps refusing.

## Run 6409 (17:05-17:20 EST 12-09): blx04 rebooted at 17:02 EST, chains launched again; arm W renders

- Arm W has rendered on yyz2-d26u08 since 08:33 EST 12-09 (job bean1495wr3, pid 2982760 there; 24 threads on cores
  40-63, nice 19, idle I/O, folder /home/smarton/fasth3-d26u08/cpu1495; machine change #8478). The 300 GB gate passed
  after task 1594 removed its lane cache at 08:31 EST (378 GB free). The render is detached on the box and was not
  touched by blx04's reboot: `ttp detach --check --host yyz2-d26u08 .../detach/bean1495wr3` read "running" at 17:07 EST.
- Forwards of pass 1 (896x512, fp32, the authors' ComfyUI code): 4669, 4642, 4503, 4894, 4815, 5060 s; 6 of 8 saved
  by 16:40 EST; process memory 75.8 GB, peak 140.1 GB. Estimate (watch.log RATE line, not a promise): forward 8 ends
  about 19:30 EST, the P1-FRAMES marker (frames 0-24 of pass 1) follows; the clip about 13:00 EST 12-10
  (conservative 18:00 EST 12-10; pass 2 forwards are estimated at 3.85 times a pass-1 forward and were never run).
- Both chains died with the reboot (W/EXIT and N/EXIT 143; go1495wn and go1495ng "lost"). Launched again from run
  6409: `go1495wo` (arm W, FIND_S=172800; its first line: "box yyz2-d26u08, job bean1495wr3, this launch: watch")
  and `go1495nh` (arm N, FIND_S=259200 WAITW_S=172800). rc files in tt-project/state/runs/6409/.
- Arm N at 17:07 EST: yyz2-c31u02 busy in Quad's row; yyz2-c21u08 free on the first of two reads; yyz2-d30u08 is
  refused as "arm W holds it" because W's staged folder of 12-08 is still there (machine change #8178; its `arm`
  file says W, so stage1495.sh would refuse N too). Quad's row for yyz2-d30u08 reads busy anyway. If that box is the
  only free one later: remove W's folder there (undo of #8178), append `cleaned.yyz2-d30u08=<time>` to W/go.state.
- Quad was sent the window as a reply to its note 5ad3b21eb548f8b5 (our note 659f5cc954720db3): start, expected
  end, cores 40-63, nice 19, no chip access, pause at the next saved forward on request.
- Update item (1) (seven uncommitted bean scripts): `tp-commit --check` lists none; they were committed in run 6064.
- 0 clips so far. Next step by marker, unchanged: wait probe `bash tt-project/t1495/bean/wake1495.sh`;
  W/P1-FRAMES -> interim look at frames 0-24 and `ROWS head-dip authors-cpu interim` (add `W/P1-FRAMES` to
  `handled`); W/CLIP -> measures, 8x difference video, the outcome by Addendum 18, clean-up, end notes to Quad;
  EXIT 143 or a chain gone after a reboot -> launch both again with the lines of this section under new names.
- Budget: about $13 of $85 left after this run; the interim look and the clip's rows need more than that for two arms.
- Coordinator's update of 17:11 EST 12-09 (Quad's note 9a7802e0d17737fe), acted on at 17:13 EST with this task's own
  hold files in /home/smarton/fasth3/data/t1495 (go1495.sh reads `hold-<box>`, the text is the reason):
  `hold-yyz2-c21u08` (nothing of ours until Quad's word: remove the file only on that word; N's first free read of
  17:07 EST was dropped, N had taken nothing), `hold-yyz2-c31u02` (Quad's comparison about 19:25-22:00 EST; the
  detached timer `hold1495c31` of run 6409 removes the file at 22:05 EST 12-09; after a reboot remove it by hand
  once 22:00 EST is past or Quad said so), `hold-yyz2-d30u08` (no render there by the worker rules: a device lane).
  f201 is not on the chain's list. So arm N can start only on yyz2-c31u02 after 22:05 EST when Quad's row reads
  free twice, or on yyz2-d26u08 after arm W's clip (loop1495.sh N waits for W there).

## Run 6456 (20:00-20:25 EST 12-09): interim read of arm W's pass 1, rows script for the finished clip

- Wake: `W/P1-FRAMES` (frames 0000..0024 of pass 1, 896x512, from yyz2-d26u08 job bean1495wr3) and three updates.
- Updates acted on: (a) the timer `hold1495c31` of run 6409 (pid 690164) would have removed `hold-yyz2-c31u02` at
  22:05 EST; stopped by its pid at 20:01 EST. The coordinator's line of 19:53 EST is in that file (Quad task 15539,
  tray test and tt-diagnose, 4-5 h): the file stays until the coordinator removes it; nothing of ours starts there,
  no copy or staging either. (b) `hold-yyz2-c21u08` now reads: the box is back (Quad's note ca3b86119fee00b2), task
  1659's render goes first; remove the file once that render has ended. Arm N has no host until then (yyz2-d26u08
  only after W's clip: `loop1495.sh N` waits for W).
- Interim read (Addendum 18: measured on the small pass, no verdict, not one of the 2 clips), script
  `tt-project/t1495/interim1495.py`, files /home/smarton/fasth3/private/head-dip/t1495/interim-W-p1.json,
  interim-W-p1.jpg, interim-W-p1-whole.jpg:
  - head dy over frames 1-8 = +2 +5 +4 +1 -4 -10 -16 -16 small px (-16 is the search bound; match rms 14-48, the
    face changes). D = 5 small px = 7.5 px times 1.5, at frame 2; then the head rises.
    Our tree with the same draws (task 1490, C-s43, 1344x768): dy 4 8 11 13 12 8 2 -6, D 13 px. Same early motion by
    eye (eyes closed, mouth opens in frames 1-4, eyes open by frame 8), smaller and shorter in W's small pass.
  - background: the wall sign and the green poster stay readable at frames 12, 18 and 24 with a slow camera push-in.
    No dissolve at frame 12, no repaint by frame 24 (our tree's C-s43: wall sign fades at frame 12, a shop aisle
    replaces the scene by frame 24). The rule's flicker (frames 24..last) cannot be read from 25 frames.
  - luma 123.6 | 125.9 | 126.4 | 124.5 at frames 0 | 8 | 12 | 24.
  Sent as `ROWS head-dip authors-cpu interim` at 20:06 EST; `W/P1-FRAMES` is in `handled`.
- Rows script for a finished clip: `tt-project/t1495/rows1495.py` (the code of task 1490's rows: look1490.read for
  D on the export and the lossless frames, measure1431 for sign and leaves flicker, fur detail, luma, the bands tool,
  the over-diff video, a beside video, two look sheets). Checked on our tree's C-s43 clip turned to PNG frames: D 13 |
  13, dy [4, 8, 11, 13, 12, 8, 2, -6] (as on record), sign flicker 5.8728 (record 5.8672), fur detail 1.41 2.05 3.10
  (record 1.40 2.03 3.17); 22 s. The test folder is removed.
- At `W/CLIP` (one command, about half a minute; then open the two sheets before a number is used):
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1495/rows1495.py
  /home/smarton/fasth3/data/t1495/W/out/frames /home/smarton/fasth3/data/t1495/W/rows W-s43
  /home/smarton/fasth3/private/head-dip/t1490/job/v1tp-ex4s-10-f8-2c-s43.mp4`
  then copy rows-W-s43.json, look-W-s43*.jpg and clips/ to /home/smarton/fasth3/private/head-dip/t1495/, read the
  outcome by Addendum 18 (dips at D >= 6 px, clean under 3 px; background lost at sign flicker over 1.0 or repainted
  by eye), send `ROWS head-dip authors-cpu`, and: W as ours -> stop N by its recorded pid (N has no box yet: stop the
  chain go1495nh, pid in tt-project/state/runs/6409/detached.json, and write N off as not rendered); W clean -> N
  still needs a host. End of an arm: `bash tt-project/t1495/bean/clean1495.sh <ARM>`, end note to Quad, close machine
  change #8478, `ttp obligation receipt o569` once the outcome is sent.
- Chains at 20:05 EST: go1495wo (pid 119241) and go1495nh (pid 144351) alive, both of run 6409. W: pass 2 forward 1
  of 3 running since 19:57 EST. Estimate unchanged: clip about 13:00 EST 12-10, conservative 18:00 EST 12-10.
- 0 of at most 2 clips so far. Budget: about $77.5 of $85 spent after this run; the W clip's read fits in what is
  left only because of rows1495.py, arm N's read does not.

## Run 6555 (06:00-06:30 EST 12-10): arm W stops at its piece boundary for Quad's power cycle of yyz2-d26u08

- Why: Quad power-cycles yyz2-d26u08 (chip 0000:08:00.0 of tray 1 fell off PCIe; Quad's note a4f21dec9e011457, the
  coordinator's update of 05:58 EST 12-10). Our reply: note 6b13bd1e9023af28 (yes; stop at the piece boundary, about
  07:45 EST 12-10; a second line follows when nothing of ours runs there).
- What was stopped, and when: arm W's job `bean1495wr3` on yyz2-d26u08, by its own stop file
  `/home/smarton/fasth3-d26u08/cpu1495/STOP`, written 06:03 EST 12-10 (box epoch 1796900617). Nothing was killed. The
  job reads the file after the forward under way (pass 2 forward 2 of 3, begun 01:51 EST; forward 1 took 21,226 s) and
  exits 75 with the forward saved: about 07:45 EST. On blx04: `W/LEAVE-REQUEST`, `W/STOP.sent` and a
  `leave.bean1495wr3=` line in `W/go.state`, so the chain's guard sends no stop of its own.
- Hold: `/home/smarton/fasth3/data/t1495/hold-yyz2-d26u08` (06:03 EST) keeps both chains off the box until the cycle
  is over. Lifted by `cycle1495.sh resume` (moved to `W/hold-yyz2-d26u08.lifted`), never by hand before the box is back.
- Saved state: `/home/smarton/fasth3/data/t1495/W/state` got the 9 forwards saved so far at 06:10 EST (pass 1 all 8,
  pass 2 forward 1; it was empty before: the state lived only on the box). At the job's end the chain's watch adds
  pass 2 forward 2, `fwd.sha256` and `spent`, checks the sha256 and writes `fetched.bean1495wr3=` and
  `left=... yyz2-d26u08 bean1495wr3 rc 75` to `W/go.state`.
- From which piece it goes on: pass 2 forward 3 of 3 (then decode and export), as job `bean1495wr4`, started by the
  waiting chain (`loop1495.sh W`, pid in `W/chain.pid`; it looks every 4 minutes for 48 h) once the hold is lifted.
  Same settings: 24 threads on cores 40-63, nice 19.
- The waits, all model-free, in `tt-project/t1495/bean/cycle1495.sh` (each step adds a line to `W/cycle.md`):
  1. `stopped` (probe): the `left=` line of bean1495wr3 is in `W/go.state` (or W/FAILED, W/EXIT, a dead chain, or
     09:15 EST 12-10 passed).
     `free` (step): `left=` ends in rc 75, `fetched.` says p1 8, p2 2 and sha256 equal, the copy in `W/state` checks
     again, no process of task 1495 on the box (3 looks 30 s apart) -> the second reply to Quad's note, once
     (`W/quad-free.sent`, `W/quad-free.txt`). Exit 3: state or job end not as expected; 4: processes left or no ssh;
     5: the reply failed. Each wakes a model run and nothing was sent.
  2. `back` (probe, one ssh): boot time after 1796900617 and up for 10 minutes (or 12:00 EST 12-10 passed).
     `resume` (step): box cycled, folder whole (setup.ok, MANIFEST, models, venv, 2 pass-2 forwards), the box's
     `out-W/fwd.sha256` equal to blx04's and checked on the box, chain alive -> hold lifted. Exit 3: not cycled, or
     folder or state not whole (the hold stays; read Quad's replies); 4: chain dead (launch line below, then lift).
  3. `restarted` (probe): the last `started=` of `W/go.state` is no longer bean1495wr3 (or 60 minutes passed).
     `running` (step): records the new job. Exit 3: not started; read `W/wait.txt` (the chain's own gates: Quad's
     row, occupancy, load, memory, disk).
  4. `bash tt-project/t1495/bean/wake1495.sh`: the usual wake at `W/CLIP` (or a failure marker).
  `bash tt-project/t1495/bean/cycle1495.sh look [sha]` prints the box's boot time, the folder state and our processes.
- If the box does not come back with our folder whole: the state on blx04 (`W/state`, 10 forwards with sha256) is
  enough to go on elsewhere; `RESUME=1 go1495.sh W` stages a box again and pushes it. The chain does that by itself on
  any other box that passes its gates; none did at 06:00 EST.
- Launch line (arm W), only if `W/chain.pid` is dead: `ttp detach go1495wo2 --idle-ok "waits on a Beanfield box and
  on its render" -- env FIND_S=172800 bash /home/smarton/fasth3/tt-metal/tt-project/t1495/bean/loop1495.sh W`.
- Untouched: arm N's chain (go1495nh, still no host), Quad's files and processes, the box's chips. No sudo, reset or
  power cycle of ours. Machine change #8478 ends 01:03 EST 12-13: no renewal needed yet.
- Estimate: stop about 07:45 EST, second reply to Quad about 07:50-07:55 EST; restart within about 15 minutes of the
  box being back; then 5.9 h for the last forward and 1-2 h decode and export. Clip W about 17:00 EST 12-10 if the box
  is back by 09:00 EST (each later hour moves it one hour). The interim look of pass 1 stays an interim look.
- At `W/CLIP`: as in "Run 6456" above (rows1495.py line, the two look sheets, outcome by Addendum 18).

## Run 6580 (08:39-08:55 EST 12-10): arm W had not restarted after the power cycle; disk rule fixed, render live again

- What had happened (cycle1495.sh, model-free): `free` 07:45 EST (job bean1495wr3 left with rc 75, 10 forwards on
  blx04, sha256 equal; second reply to Quad's note a4f21dec9e011457 sent), box booted 07:54 EST, `resume` 08:05 EST
  (folder whole, hold lifted). Then the chain found no box for 40 minutes.
- Cause (`W/wait.txt`): "yyz2-d26u08: 282 GB free on the box's root disk, 300 needed (the folder takes up to 100)".
  That is `check_box`'s rule of my own go1495.sh for a shared box. It is a rule for a first staging. Our folder
  (95 GB) is already in what is used; FastH3's lane `models` folder on the same disk had grown to 164 GB, so free
  space went from 378 to 282 GB. No hold, no Quad row and no load gate was in the way.
- Fix: go1495.sh asks 60 GB once `staged.<box>` is in the arm's go.state, 300 GB before (commit c2e88ad0abc2 on
  fasth3-opt, local). A running bash had the old function parsed, so the chain was stopped by its own process group
  (pgid 119241, run 6409's go1495wo2) and launched again as `go1495wo3` (log and rc in run folder 6580; launch line
  as above with that name).
- Render: job `bean1495wr4` on yyz2-d26u08 since 05:41:53 PST = 08:41:53 EST 12-10, cores 40-63, 24 threads,
  nice 19, from pass 2 forward 3 of 3 ("forwards saved p1 8/8 p2 2/3, 82938 s of 115200 s used, 516 GB of memory
  available"). `cycle1495.sh running` recorded it in `W/cycle.md` (08:44 EST).
- Notes to Quad: the chain's start note 8287720fe2c51168 (08:41 EST) and the short reply to Quad's note
  0ab73e73e3a8a2c3 that the update ordered (a16415bb0ee530b5: resumed 08:42 EST, end about 16:30 EST).
- Estimate: forward 3 of pass 2 takes about 5.9 h (forward 1 took 21,226 s), so about 14:40 EST; decode and export
  1-2 h; clip W about 16:30 EST 12-10 (conservative 18:00 EST).
- Risk: the job's own time limit. 32,262 s of the 115,200 s are left; the limit is checked only before a piece, so
  the forward runs to its end (about 104,200 s used then), and the pieces after it have about 3 h. If decode and
  export need more, the job ends rc 77 at a piece boundary with state saved, go1495.sh writes `W/FAILED` and the wake
  fires. The 32 h are the order's cap for a clip (spec update: "at most 32 hours"), so a run then does not raise
  the limit by itself: it says how much is left (decode and export only, state saved) and asks for the extra hours.
- Untouched: arm N's chain (go1495nh, pid 144361, still no host; it never starts ahead of W), Quad's files and
  processes, the box's chips. No sudo, no reset. Machine change #8478 ends 01:03 EST 12-13.
- Next step at `W/CLIP` (wake1495.sh exits 0): as in "Run 6456" (rows1495.py line, the two look sheets, outcome by
  Addendum 18); a wake on `W/FAILED` or `W/EXIT` reads `W/go.log` and the last 20 lines of the box's job log first.

## Run 6642 (15:39-16:10 EST 12-11): arm W's clip is rendered; fetch over the cut route, first read, no verdict yet

- What had happened: job bean1495wr4 ended rc 0 at 15:43 EST 12-10 ("DONE: 243 frames ... 108263 s of driver
  time"; done.json: arm W, seed 43, 243 frames, p1 896x512 `simple 8`, p2 1344x768 `linear_quadratic 3 at denoise
  0.3`, lcm, shift [12.0, 3.0], split_attn false; ref.json: the start picture fed as reference, latent
  [1,24,1,32,56]). The chain's fetch of the clip then failed 4 times on the route to yyz2-d26u08 (cut every few
  minutes), wrote `W/FAILED` and `W/EXIT` (1) and ended. The render is whole on the box in
  `/home/smarton/fasth3-d26u08/cpu1495/out-W` (606 files in `out.sha256`). `W/FAILED`, `W/EXIT` and `W/chain` are
  now in `handled`.
- Fetch: `bean/fetch1495p.sh W yyz2-d26u08 /home/smarton/fasth3-d26u08/cpu1495/out-W 150`, detached as
  `fetch1495wp` (run folder 6642; one rsync stream gets about 23 KB/s, so 6 streams for the frames). Markers, each
  written only after the sha256 check: `W/FRAMES-FIRST` (frames 0-24 and 120; there since 15:56 EST), `W/FRAMES`
  (all 243 frames, json, logs; 290 MB), `W/FETCHED` (the rest). Progress: `W/fetch.progress`, `W/fetch.log`,
  `W/fetch/<stream>.txt`. It never writes `W/CLIP`. A rerun resumes.
- Rows: `bean/after1495.sh W W-s43 <run 6642>/fetch1495wp.rc <t1490 job>/v1tp-ex4s-10-f8-2c-s43.mp4`, detached as
  `rows1495w`: waits for `W/FRAMES`, runs rows1495.py through fasth3-cpu, writes `W/ROWS` (rows and sheets in
  `W/rows/`, log `W/rows.log`) or `W/ROWS-FAILED`. It decides nothing.
- First read (first1495.py, lossless frames 0-24 and 120 only; files `rows-W-s43-first.json`,
  `look-W-s43-first*.jpg` in private/head-dip/t1495): D 6 px (the reader hit its 24 px search edge on the rise),
  dy 1-12 = 4 6 5 2 -5 -13 -22 -24 -24 -24 -24 -24, dx = 2 5 8 12 16 19 23 23 24 24 24 22; sign window against
  frame 0: 0.24 (f8), 0.16 (f12), 0.03 (f24), 0.05 (f120); luma 122.5 | 123.1 | 122.1 | 119.9 at 0 | 8 | 24 | 120.
  By eye: the head lowers a little over frames 1-3, then rises as the eyes open; the shop sign and the green poster
  stay readable at frames 12 and 24 (ours dissolves by 12); the camera pushes in from about frame 4, and frame
  120 is framed closer with new small posters on the wall. Our tree on record (C-s43): D 13 | 13, sign flicker
  5.87, repainted by frame 24.
- Not decided: D 6 px is the rule's 'dips' line exactly and the export read can differ by a pixel; the camera
  push-in may count as "the camera drifts off". The outcome is read only on all 243 frames (export and lossless
  rows, sign and leaves flicker, fur detail, the clip over its 8x difference video).
- Untouched: arm N's chain go1495nh (pid 144361, run 6409; it starts only on `W/CLIP`, which nothing of this run
  writes before W's outcome is read), Quad's files, the box's chips. Machine change #8478 ends 01:03 EST 12-13.
- Next step at `W/ROWS`: read `W/rows.log`, `W/rows/rows-W-s43.json`, the sheets `look-W-s43.jpg` and
  `look-W-s43-late.jpg` and frames of `clips/W-s43-over-diff.mp4` (1x crops before numbers); copy them to
  private/head-dip/t1495; outcome by Addendum 18. (1) W as ours: `ttp detach --stop go1495nh --why ...` (run
  6409), arm N written off as not rendered, rows to the user. W clean: write `W/CLIP` so arm N starts, renew
  change #8478, note to Quad. 'Between': 'unclear', rows as they are. Then, once `W/FETCHED`:
  `bash tt-project/t1495/bean/clean1495.sh W`, end note to Quad, close #8478 unless N uses the box.
  At `W/ROWS-FAILED`: read `W/rows.log`, `W/fetch.log` and `W/fetch/*.txt` first; relaunch the two scripts
  detached (they resume).

## ROWS head-dip authors-cpu (run 6645, from 18:30 EST 12-11): arm W read, outcome (1) of Addendum 18
Clip: arm W = the card's workflow as written (start picture also fed as reference image, node
MiniMaxH3ReferenceToVideo: `W/out/ref.json`, run.log cond keys `minimax_refs`), seed 43, hedgehog ex4 start picture,
243 frames, 1344x768. 8 LCM forwards at 896x512 (simple 8), learned upscaler x1.5, 3 LCM refines at 1344x768
(linear_quadratic, denoise 0.3), shift 12/3 (`W/out/done.json`). Reference: the authors' ComfyUI code on CPU
(yyz2-d26u08, cores 40-63, 24 threads), fp32, full (dense) attention, unquantized v1t file
`10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`, pass 2 without split attention. Forwards: pass 1 4,503-5,060 s each
(10.5 h), pass 2 20,177-21,226 s each (17.4 h); ended 15:43 EST 12-10. The 266 frame and record files on blx04 are equal
to the box's by sha256 (`W/FRAMES`).

Rows (`/home/smarton/fasth3/private/head-dip/t1495/rows-W-s43.json`, `rows-W-s43.log`; script `rows1495.py`):
| row | W-s43 (authors' code, feed on) | ours C-s43 (task 1490, device, no feed, ComfyUI's noise) | as served s43 | read on |
|---|---|---|---|---|
| D, largest downward head shift, frames 1-8 | 6 px | 13 px | 9 px | W: raw export (x264 veryfast crf 17) 6, lossless frames 6 |
| dy frames 1-8 | 4, 6, 5, 2, -5, -13, -22, -24 | 4, 8, 11, 13, 12, 8, 2, -6 | 2, 5, 7, 9, 8, 4, -1, -6 | same; W's reader is at its 24 px search edge on the rise (frames 7-8), the downward part is not touched by it |
| sign-window flicker, frames 24-242 (grey levels a frame) | 2.70 | 5.87 | 0.35 | raw export |
| leaves flicker | 4.48 | - | - | raw export |
| sign window correlation to frame 0 at f8 / f12 / f24 / f120 / f242 | 0.24 / 0.15 / 0.03 / 0.05 / 0.02 | - | - | raw export |
| fur detail against the start picture f8 / f24 / f120 | 1.96 / 2.08 / 2.81 | 1.40 / 2.03 / 3.17 | 1.54 / 2.04 / 2.08 | raw export, fixed window 100,330,320,240 |
| whole-frame luma f0 / f8 / f24 / f120 / f242 | 122.6 / 123.2 / 122.2 / 120.0 / 118.7 | - | - | raw export |
Also in the json: dx frames 1-12 = 2, 5, 8, 12, 16, 19, 23, 23, 24, 24, 24, 22 px (the picture slides sideways: the
push-in), fur-window luma against the start picture -4.2 / -18.6 / -20.1 / +8.8 at f0 / f8 / f24 / f120 (the fixed
window slides off the fur during the push-in: not a darkening, whole-frame luma stays flat), band detail finest
1.10 / 1.26 / 1.40 / 1.37.

Look by eye (1x crops and whole frames from the lossless frames: `look-W-s43.jpg`, `look-W-s43-late.jpg`; frames 2, 8,
24, 60, 120, 180 of the 8x difference clip: `overdiff-sheet-W-s43.jpg`; clips in `clips/`: `W-s43.mp4`,
`W-s43-over-diff.mp4`, `W-s43-beside.mp4` = W left, task 1490's served clip `v1tp-ex4s-10-f8-2c-s43.mp4` right):
- Head: lowers a little over frames 1-3 (4, 6, 5, 2 px), then rises as the hedgehog opens its eyes and lifts its arms.
  Half of our tree's 13 px, and the shape differs (ours stays down through frame 6).
- Background: the camera pushes in from the first frames (the difference clip lights every background edge at frames
  2, 8, 24 and 60). By about frame 60 the framing is much closer, the shop sign at the right is cut off by the frame
  edge and small posters that the start picture does not have are on the back wall. From about frame 120 the camera
  is still and only the characters move. The sign stays readable at frames 12 and 24 (in our tree's clip it dissolves
  by frame 12 and the scene is repainted by frame 24). The prompt asks for a steady shot ('The camera frames a
  steady, well-lit medium shot of a wooden display counter.'), and the as-served clip at this seed keeps the camera
  still (0.35).
- Picture: sharp and clean to the last frame, no darkening.

Verdict by Addendum 18 (`/home/smarton/fasth3/private/head-dip/RULE.txt:564-632`, not rewritten): W dips (D 6 px, the
line is D >= 6 px) and loses the background (sign-window flicker 2.70, the line is 1.0; by eye the camera drifts off).
W is 'as ours' -> outcome (1): the behaviour is the recipe's own on this draw. The reference-image feed of the card's
workflow does not give a clean clip on the authors' own code at seed 43. No product change and no compare job is named.
Arm N (no feed) is not rendered: outcome (1) asks for none, and its chain had ended by itself (rc 7, 14:08 PST 12-11,
'arm W did not render in 48 h: arm N not started'; nothing of N was staged or run).
What the verdict rests on, and what is not known:
- One seed (43), one scene, one clip. D sits exactly on the line (6 px against ours 13 and served 9).
- The form differs from ours: a camera push-in with a readable sign against our dissolve and repaint. The rule counts
  both as background lost; whether the authors' code without the feed dissolves the sign as our tree does is not known
  (arm N not rendered).
- Reference hardware and precision are not the card's: CPU fp32 with full attention and the unquantized file here; the
  card runs 10% block-sparse attention on CUDA with quantized files (workflow nodes n100, n30, n15, n3). Whether the
  card's own path gives the same clip is not known.
- Not the card's defaults in two places, on purpose: sizes 896x512 then 1344x768 (the served sizes; card 0.3 MP then
  1 MP), and no post (card: RTX x1.3 upscale and film grain 0.005).
Model-card line: card = 8 steps simple, lcm, shift 12/3, no CFG, learned upscaler, 3 refines linear_quadratic at
denoise 0.3, keyframe aug 0.999, reference feed on (sub11 from n190), one seed for both passes, keyframe latent the VAE
mean; our tree = the same steps, sampler, shift, upscaler and refines, reference feed refused (`policy.py:633-635`),
seed+1000 in the refine (`pipeline_minimax_h3.py:248-254`), keyframe latent a seed-42 sample, full attention, v1t bf16.
Arm W ran the card's side of each of these except attention, files, sizes and post (above).
Sources: the card's workflow file as staged (`W/stage/.../fasth3-t1495/in/`), nodes as cited in the table of 12-08
above (lines 135-146); our side read from origin/ltx-rt 9ef37adb150f.

### State at 18:55 EST 12-11 (run 6645, saved before the end steps)

Done: the rows above, notes 1/3 and 2/3, obligation progress. The full fetch `fetch1495wp` is stopped (the rest, about
975 MB of saved forwards and inputs, would take about 11 h at the 25 KB/s the route gives; the read needs none of it).
`bean/fetch1495k.sh` runs as detached job `fetch1495k` of run 6645: the small records, then `p1-latent-video.npy`,
`p2-up-video.npy` and `p2-latent-video.npy` (progress: `/home/smarton/fasth3/data/t1495/W/fetch/keep.progress`).
Next, in this order: stop `fetch1495k` (`ttp detach --stop fetch1495k --why ...`), check what arrived against
`W/out/out.sha256`, delete partial files (`cond-p1.pt`, `p1-fwd-0.npy`, `p2-fwd-0.npy`, `out/frames-p1/` too), write
`W/KEPT.txt`; on yyz2-d26u08 check that no process of ours runs in `/home/smarton/fasth3-d26u08/cpu1495`, remove that
folder (the undo of ledger entry 8478), check it is gone, `ttp machines change close 8478`; end note to Quad; note
3/3; `ttp obligation receipt o569`; hand-off `done` with the answer in `message` (outcome (1); arm N in
`cells_unrunnable`). `bean/clean1495.sh` refuses yyz2-d26u08: do not use it for this.

### State at 19:00 EST 12-11 (run 6645, after the 4th compaction)

- The chat answer is drafted in `/home/smarton/fasth3/data/t1495/tmp/end6645/msg.md` (slots `@SHA@`, `@KEPT@`, `@BOX@` are
  filled by the result generator beside it).
- `fetch1495k2` still runs (pass-1 result, upscaler output, final latent). It is stopped before the box folder is removed,
  whatever it has by then.
- Next, in this order: stop the fetch and check what arrived by sha256; `W/KEPT.txt` and `W/CLIP`; `bean/rm-d26u08.sh` and
  close machine change 8478; the end note to Quad; note 3/3; the receipt of o569; `result.json` (done, outcome (1)).
- yyz2-d30u08: the staged folder of the first attempt (94 G, machine change 8178) stays while Quad's row for the box reads
  busy; a `continue:` follow-up removes it with `bean/clean1495.sh W yyz2-d30u08`.

### End state at 19:10 EST 12-11 (run 6645): the task is done, outcome (1) of Addendum 18

- Answer: arm W (the card's workflow as written, reference feed on, authors' code on CPU, seed 43) dips (D 6 px) and loses
  the background (sign-window flicker 2.70; the camera pushes in and cuts the shop sign off): it reads 'as ours', so the
  behaviour is the recipe's own on this draw. Arm N is not rendered; whether the authors' code without the feed dips is not
  known. No product change, no compare job, no device job. The full answer is run 6645's hand-off message
  (drafted in `/home/smarton/fasth3/data/t1495/tmp/end6645/msg.md`).
- Kept on blx04: `/home/smarton/fasth3/data/t1495/W/out` (all 243 final frames and the records, equal to the box's by
  sha256; `W/KEPT.txt` lists them, `W/CLIP` is written), and the clips, rows and crops in
  `/home/smarton/fasth3/private/head-dip/t1495/`. Not fetched and gone with the box folder: the saved forward states, the
  pass-1 result, the upscaler output and the final latent (about 0.9 GB; `fetch1495k2` was stopped with none of the three
  latents complete, the partial files deleted).
- yyz2-d26u08: `bean/end-d26u08.sh` (commit b9a8e6a901c7) ran at 19:04 EST: Quad's row free, no tray soak, no process of
  ours; `/home/smarton/fasth3-d26u08/cpu1495` removed (STATE gone), machine change 8478 closed, Quad told (note
  3244dec6464912d6). Marker: `W/clean-yyz2-d26u08.done`. The first two tries got ssh rc 255 (route down for about a minute).
- yyz2-d30u08: the idle staged folder of the first attempt (`/mnt/raid/smarton/fasth3-t1495`, 94 G, machine change 8178,
  ends 12-17 13:42 EST) is NOT removed: Quad's row for the box reads busy (#11663 tray-test). Follow-up in the hand-off:
  once the row reads free, `tt-project/t1495/bean/clean1495.sh W yyz2-d30u08`.
- Notes 1/3 to 3/3 headed 'ROWS head-dip authors-cpu' are sent; the receipt of o569 is recorded.
- Scratch removed: `W/rows/W-s43.yuv`, `tmp/look6645`, two rate files in /tmp. Stale markers kept as history: `W/FAILED`,
  `W/EXIT`, `N/FAILED`, `N/EXIT` (arm N never started a render).
- Proposal left to the coordinator (not ordered by the rule): arm N at seed 43 and the feed at a second seed, each about
  28 h on 24 CPU cores.
