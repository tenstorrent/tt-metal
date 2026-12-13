# task 1749: voice overhead table (msg 5191) and the ErosMax card's reference file

gap (written first, never rewritten): a warm clip with an audio reference within 0.5 s of its fl2v twin on the
same box and seed; a first request with a new reference length within 1.0 s of warm.

Order: msg 5116 ('with what overhead vs fl2v?'), update msg 5191 (01:23 PST 12-13): ONE chain on one box, per
recipe (LightX2V, ErosMax), seeds 42-44, rows a (plain first+last), b (reference route, no sound), c (sound, new
voice), d (same voice again); trees: as served today, the ltx-rt tip (encoder kept), cut-4 head if usable.
Due 04:00 PST 12-13. Cells: table-lightx2v, table-erosmax, earlier-figures, card-read, card-job.

## State at 01:35 PST 12-13 (run 6887, after its 3rd compaction)
Done: read task 1735/1744 logs and scripts; rows1749.py prints the rows. Nothing sent to a box yet.

### Earlier figures, where each came from (whole-clip total_s of the pipeline call)
- task 1744, yyz2-d30u08, tree f262f850d736, build a29b7b89691c, serving's order, seed 42, LightX2V:
  kept: first sound clip 13.785 (encode 1.299, encoder load 0.384, 101 first-use compiles), 2nd voice 13.175
  (0.740), same voice again 12.511. off: 14.353 (1.869, load 0.417), 13.528 (1.067, load 0.388), 12.464.
  ErosMax kept 15.169 / 14.137 / 13.324, off 15.323 / 14.503 / 13.393.
  -> reload 0.39-0.42 s on this box; first sound clip of a process +0.56 s: the source of "0.35 to 0.56 s".
  No first+last twin and no no-sound reference clip in those jobs.
- task 1735 job 712 (lx-ref), blx04, tree a03c58046a92, encoder NOT kept (set after build = no effect), host
  load 23-37: new voice 15.18-15.56 (encode 2.69-3.02, encoder load 2.00-2.33); no-sound ref 12.31-12.37;
  repeated voice 12.50-12.52.
- job 721 (lx-fl, first+last twin), blx04, load 43-51: 11.96-11.99 (first clip 12.325).
- job 727 (lx-w), blx04, encoder truly kept: no-sound ref 12.36-12.51; new voice 13.20-13.33 (+0.69..0.83
  against no-sound ref); repeated 12.50-12.54 (+0.14..0.15).
- Why they disagree: +0.05..0.21 (repeated) and +0.76..0.94 (new) are against the no-sound clip of the
  REFERENCE route in the same job; +0.4..0.5 is against the first+last twin job (the reference route itself is
  0.35-0.40 s slower than first+last; sound clip runs 79872 rows against 77824); +3.3 s = new voice with the
  2.0-2.3 s reload on loaded blx04 against first+last. ErosMax figures (+1.0..1.2, +0.4..0.5): eros-ref/eros-fl
  on yyz2-d35u02 (rows not yet printed: data/t1735/out/eros-*/results.jsonl).

### Facts for the chain
- Driver modes: fl = task t2va (fl2v adapter), ref = task ref2va (ref2v adapter): a cannot share a model load
  with b, c, d -> one job = fl process then ref process (serving also uses two models).
- Tip b81e9c0ca24f vs staged f262f850d736: 3 files differ; transformer_minimax_h3.py has 6 lines (floor rows per
  balanced flag), the other two are Flash files. Not Flash-only: stage the tip's 3 files over a hard-link copy.
- keep_audio_encoder default at the tip: None -> kept when coresident and vae_residency_mode == "keep" and not
  (trace_denoise and audio_t_shard) (pipeline_minimax_h3.py:933, 2395-2402); read at __init__ (set on class).
- Serve line: private/serve/LTX-RT-SERVE.txt = b81e9c0ca24f (set 01:07 PST 12-13, task 1747). What the fleet
  runs now is not confirmed: ask sulphur; stand-in = keep off on the tip tree, labelled.
- Box paths: /mnt/raid/smarton/fasth3-d30u08 {build-a29b7b89691c, t1744/tree-f262f850d736, t1725/tree-*,
  t1707/in/ref-a5.wav ref-a8.wav, in/t1663, models/v1/v1t.safetensors, models/card (ledger 9862)}.
- Voices of task 1735: voiceA-ref.wav (LibriSpeech 61, man), voiceB-ref.wav (121, woman), voiceA-2nd.wav.

### Next step
1. scripts patch1749.py / job1749.sh / send1749.sh / chain1749.sh from task 1744's; stage t1749 on the box
   (ledger entry); gates (ttp occupancy, bin/fasth3-warm-cover); start chain detached.
2. card read (web-fetch), card file sha check on the box, one card job after the chain.
3. Note 'ROWS voice overhead table', then result.json.

## State at 01:45 PST 12-13 (after the 4th compaction)
### Card read (done; web-fetch of https://huggingface.co/TenStrip/10Eros-Max, its README, /tree/main, the blob page)
- The card has no headings and names versions, not files. v1.0 paragraph: "mainly for multi-image reference or
  single image first-last frame inputs", "with an option to reference audio for vocal timbres". No sentence names
  a file for reference jobs with sound; only the listing's commit message "Add ErosMax v1 Ref2VA Orthfix BF16
  checkpoint (#102)" ties 10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors (40.2 GB) to reference jobs.
- Other v1.0 files: ..._ref2va_orthfix_int8 20.2 GB, ..._ref2va-native_int8_mseclip_local_HQ 22.9 GB,
  8stepTurbo_v1.0_hybrid 40.2 GB (+int8_HQ 22.9 GB), raw_v1.0_ref2va 40.2 GB (+int8 20.2 GB).
- Settings quoted: v1.0 "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks
  with start at 0.2."; "Using an upscale pass like in the workflows is still optimal but single pass is better
  than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality."; beta_7:
  "12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions.", "The 8 step turbo covers
  6-12 steps"; beta_5: "LCM/simple 6-8 steps (best turbo audio)", "Non-turbo full step audio will always be
  better than audio on turbo versions."; "No cache or spectrum if doing reference, they cause accuracy loss."
  CFG, sigmas, fps, the meaning of "orthfix": not stated.
- Published sha256 de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b, 40222934056 bytes; the
  file on the box has that size under its final name (fetch-card.sh renames only on a sha match), 01:05 PST.
- Open: what v1t was built from; our settings beside the card's.

### What the fleet serves (Explore over records): not on record
- 19:00 PST 12-12 serve line named 2e1ce1686eb7 (no keep commit). Update 22:48 PST to task 1735: "keep_audio_encoder
  is on no serving box yet; f201 takes a03c58046a92 at about 01:10 PST". sulphur note a7c3a6efe525ad02 (00:16 PST):
  f201 moves to a23a4f6660ac with keep_audio_encoder=True, fleet after an hour of clean serving. Plans only.
  Fleet moves at 03:00 and 19:00 PST (sulphur note 624a6cec1f04faea). -> one note to sulphur; stand-in arm.

### Chain design (to write: job1749.sh, send1749.sh, chain1749.sh; box folder $T/t1749)
- drive1749.py = byte copy of $T/t1744/drive1744.py. tree-b81e9c0ca24f = hard-link copy of
  t1744/tree-f262f850d736 + the tip's 3 files + COMMIT. in/: three 5.0 s cuts (first 160000 frames @32 kHz of
  voiceA-ref, voiceB-ref, voiceA-2nd) so every c has the same length; card job: man's picture set + voiceA-ref.
- job1749.sh <tag> <budget<=570> <lx|eros> <tip|off|cut4>: process 1 mode fl, no T1717_WARM, plan
  wfl-s42,fl-s42,fl-s43,fl-s44 -> out/<m>-<arm>-fl; process 2 mode ref, T1717_WARM=77824:anc,79872:anc, plan
  anc-s42,va-s42,va-s42,anc-s43,vb-s43,vb-s43,anc-s44,vw-s44,vw-s44 -> out/<m>-<arm>-ref.
  tip = tree-b81e9c0ca24f keep default; off = same tree T1744_KEEP=off (stand-in for "as served today":
  2e1ce1686eb7 has no warmup(rungs=)); cut4 = $T/t1725/tree-51525eaa9edc read only, last, dropped if it fails.
- chain order: lx-tip, eros-tip, lx-off, eros-off, lx-cut4, eros-cut4, then the card job.
- Card job: ErosMax settings, tip tree, two ref processes (v1t, then the card file as XFILE), man's picture,
  voiceA-ref.wav, plan va-s42,va-s43,va-s44. Measures on yyz2-c31u02 with t1735/judge1735.py.

## State at 01:50 PST 12-13 (after the 5th compaction): decisions before the scripts
- Note to sulphur sent: id ea2eac3fd2fbbc09 (which ltx-rt commit the fleet serves, is keep_audio_encoder passed).
  Not a wait. `ttp note --status ea2eac3fd2fbbc09`.
- Box yyz2-d30u08 at 01:40 PST: READY, no HOLD, lock free, load 2.3, 20T free, card file present (40222934056
  bytes). cache/dit has NO LightX2V first+last (fl2v turbo) leaves: the fl process builds them in the job
  (resumable, rc 7 = send again). So each job runs the REFERENCE process first, then the fl process.
- Voices are NOT cut: seed 42 c = voiceA-ref.wav (6.375 s), seed 43 c = voiceB-ref.wav (6.755 s), seed 44 c =
  voiceA-2nd.wav (6.075 s): each c is a new recording of a new length (the gap line's "new reference length").
  Seed 42's c also carries the process's first encoder use: report per seed.
- ref plan: wanc-s42,anc-s42,va-s42,va-s42,anc-s43,vb-s43,vb-s43,anc-s44,vw-s44,vw-s44 (b = anc-sN, c = first
  v?-sN, d = its -r2), T1717_WARM=77824:anc,79872:anc. fl plan: wfl-s42,fl-s42,fl-s43,fl-s44 (a = fl-sN).
- Tree arms: tip (tree-b81e9c0ca24f, keep default = kept), off (same tree, T1744_KEEP=off: labelled stand-in
  for "as served today"), cut4 ($T/t1725/tree-51525eaa9edc, read only, last, left out with a line if it fails).
- warm-cover tool: tt-project/harness/bin/fasth3-warm-cover (exits 0 for a box that is not a serving box).
- Ledger entry for $T/t1749 on yyz2-d30u08 is still to make (before the hand-off).
- Next: write job1749.sh / send1749.sh / chain1749.sh / stage1749.sh, commit, stage, gates, ttp detach the chain.

## State at 02:05 PST 12-13 (after the 6th compaction): scripts written
- Run 6887 began about 01:23 PST; its wall clock ends about 03:23 PST. The chain outlasts it: hand off `waiting`.
- Scripts: job1749.sh <tag> <budget> <lx|eros|card> <tip|off|cut4> [both|ref] (on the box; exit 0 done, 7 send
  again, 6 failed, 3 file missing, 75 busy), send1749.sh (one job under `ttp lock yyz2-d30u08`, warm-cover right
  before the submit, brings back logs and rows, no clips), chain1749.sh (steps lx:tip:both eros:tip:both
  lx:off:ref eros:off:ref lx:cut4:ref eros:cut4:ref card:tip:both; goes on after a failed step; last line of
  /home/smarton/fasth3/data/t1749/chain.log = "CHAIN END ran: ... failed: ..."), stage1749.sh (files only),
  hdr1749.py (card file's header against v1t's: first line same|differs -> $Q/card.hdr).
- Row a (first+last) is measured once per recipe, in the tip step (parts both); the off and cut4 steps run the
  reference process only (the keep switch is not read on the first+last route; cut-4 differs from the tip in
  warmup() only). Say so under the table.
- Card job runs only when $Q/card.sha256 holds the published sha and card.hdr says same; else rc 3 -> the one line.
- Timed-row check at the read: program_cache_misses 0 on a, b, d; c's count per seed.
- Rows: cd /home/smarton/fasth3/data && python3 .../t1749/rows1749.py t1749/out/*/results.jsonl | cut -c1-330
- Next: stage (bash stage1749.sh), ledger entry, gates, `ttp detach t1749chain --idle-ok ... -- bash chain1749.sh`.

## 02:25 PST 12-13: the 01:54 PST update (served tree) and what changed for it

- Update 01:54 PST (wins): every serving H3 box serves ltx-rt 54bc1bd94258 (sulphur's note e15c11f3337f26a3, read
  01:50 PST); f201 moves to b81e9c0ca24f in that hour. The 'as served today' arm runs on 54bc1bd94258 itself. The
  stand-in (tip, keep_audio_encoder off; arm `off`) runs only if that tree fails.
- No build is needed: `fasth3-build --key 54bc1bd94258` is a29b7b89691c, the build already staged on yyz2-d30u08.
  The tip's key is 7521c0d87053 (differs by the dispatch_s kernel commit only). All arms run on a29b7b89691c.
- The served tree against the staged f262f850d736 tree: 14 files under models/ (10 changed, 4 not there yet).
  stage1749.sh makes both trees ($Q/tree-b81e9c0ca24f, $Q/tree-54bc1bd94258) as hard-link copies with those files
  sent as new files and checked by sha256 against git.
- Driver on the served tree: its imports exist there; warmup() has no `rungs` argument, so the driver's rung
  warm-up records why_not and the plan's w clips warm both sizes; no keep_audio_encoder and no kept reference rows
  there (2e1ce1686eb7 is missing), so d should cost about what c costs. _forget_sound returns 0 there.
- New arm `srv` in job1749.sh (KEEP=default). Its reference plan:
  wanc-s42,wvw-s41,anc-s42,va-s42,va-s42,anc-s43,vb-s43,vb-s43,anc-s44,nvw-s44,vw-s44
  (sound size warmed with seed 44's recording; check seed 44's c shows a full encode).
- Chain default: lx:tip:both lx:srv:both eros:tip:both eros:srv:both lx:cut4:ref eros:cut4:ref card:tip:both.
  cut4 runs the reference process only (row a taken from the tip step; say so under the table).
- Table head line: trees by commit; "fleet at 54bc1bd9425 as read 01:50 PST 12-13; f201 moving to b81e9c0ca24f
  in that hour"; build a29b7b89691c for all arms.
- Next: run stage1749.sh; ledger entry for $Q; gates; `ttp detach t1749chain --idle-ok "waits on the yyz2-d30u08
  lock" -- bash tt-project/t1749/chain1749.sh`; progress note; hand off waiting on 'CHAIN END' in
  /home/smarton/fasth3/data/t1749/chain.log. At the wake: rows1749.py over out/*/results.jsonl, the table note
  'ROWS voice overhead table', the earlier-figure lines, the card job's measures.
