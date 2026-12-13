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
