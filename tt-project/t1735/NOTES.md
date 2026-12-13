# t1735 notes (voice matching with an audio reference, message id 5116)

## State at 22:29 PST 12-12 (run 6805, compaction 3)
Done:
- Rule: /home/smarton/fasth3/data/voice-match/RULE-voice.txt (written 22:20 PST before any clip; dated addenda only).
- Test set: /home/smarton/fasth3/private/voice-ref/set/ (first.jpg, last.jpg, prompt.txt, line.txt,
  voiceA-ref.wav = LibriSpeech speaker 61 (man), voiceB-ref.wav = speaker 121 (woman), *-2nd.wav, manifest.json).
- One urgent note to sulphur with the set: a4351d596b2a3ff8. Nothing more is sent (coordinator update 22:25 PST).
- CPU host yyz2-c31u02: /mnt/raid/smarton/fasth3-t1735 (venv with speechbrain, faster-whisper, jiwer; models in dl-*;
  set/ with ten more utterances a voice). measure1735.py not written yet.
- Obligation o691 progress noted about 22:27 PST.

Facts for the device job:
- Tip tree /home/smarton/fasth3/data/t1717/tree-a03c58046a92, build /home/smarton/fasth3/data/builds/7521c0d87053,
  DiT cache /home/smarton/fasth3/data/t1444/dit_cache, default JIT cache (no HOME or TT_METAL_CACHE override).
- Base files: /home/smarton/fasth3/data/t1717/job/{drive1717.py,run1717t.sh,blx04-submit-tip.sh,chaintip1717.sh,unset.inc}.
- The tip keeps encoded soundtracks by content (32 entries): a voice is new only at its first use in a process.
  So the 79872 rung is warmed with a third recording (voiceA-2nd.wav), and each voice's first timed clip is its new row.
- keep_audio_encoder is a pipeline attribute: set it True after create_pipeline.
- ErosMax with references stays on blx04 (v1t file); 1707's body: /home/smarton/fasth3/data/t1707/eros/{run1707e.sh,drive1707e.py}.

Next step:
1. Write /home/smarton/fasth3/data/t1735/job/{drive1735.py,run1735.sh,blx04-submit.sh,chain1735.sh}; check mode; launch
   `ttp detach chain1735 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1735/job/chain1735.sh`.
2. While it runs: measure1735.py on c31u02, anchors on the recordings.
3. Rows by 00:30 PST, verdict by 02:30 PST. Hand-off waiting on the chain's done file if jobs outlast the run.

## 22:38 PST 12-12: the LightX2V device jobs are sent (run 6805, compaction 4)

- Scripts (copies here; they run from `/home/smarton/fasth3/data/t1735/job/`): `drive1735.py` (1717's driver patched by
  `patch1735.py`: voice arms va/vb/vw, prefix `n` = forget kept soundtracks before the clip so the voice is new, prefix `w` =
  untimed warm-up, the raw sound of each clip saved as `out/<label>/wav/<name>.npy`, the round trip of each voice through the
  tree's own sound encode+decode as `out/<label>/rt/<arm>.npy`, a clip whose mp4 and wav exist is skipped in a re-sent job,
  `keep_audio_encoder` on), `run1735.sh` (one broker job: `<budget> <label> <ref|fl> <plan> [check]`, tip tree
  a03c58046a92 on build 7521c0d87053, exits 0 whole / 7 send again / 6 failed), `chain1735.sh <name> <label:mode:plan[:body]>...`
  (up to 4 jobs a step while 7; runs `after1735.sh <label>` after each job if it exists; writes `<name>.done`),
  `blx04-submit.sh` (the template, names changed, the blx04 reason set).
- Launched 22:37 PST: `ttp detach chain1735 ... chain1735.sh chain-lx lx-ref:ref:<P1> lx-fl:fl:<P2>`; log and rc in
  `tt-project/state/runs/6805/chain1735.{log,rc}`; done file `/home/smarton/fasth3/data/t1735/chain-lx.done`; rows in
  `/home/smarton/fasth3/data/t1735/out/lx-ref/results.jsonl` and `out/lx-fl/results.jsonl`.
  P1 = wanc-s42,wvw-s42,va-s42,vb-s42,anc-s42,va-s42,vb-s42,nva-s43,nvb-s43,anc-s43,va-s43,vb-s43,nva-s44,nvb-s44,anc-s44,va-s44,vb-s44
  P2 = wfl-s42,fl-s42,fl-s43,fl-s44,fl-s42,fl-s43,fl-s44
  Verdict clips (new voice): va-s42, vb-s42, nva-s43, nvb-s43, nva-s44, nvb-s44; repeated rows: va-s42-r2, vb-s42-r2, va-s43,
  vb-s43, va-s44, vb-s44 (read `voice_new` from each row, a re-sent job makes its first use new again); controls anc-s4x.
- Next: (1) `measure1735.py` on yyz2-c31u02 (`/mnt/raid/smarton/fasth3-t1735/scripts`), anchors on the recordings first;
  (2) `after1735.sh` to copy rows, wav and rt files there after each job; (3) the ErosMax body (a patched copy of
  `/home/smarton/fasth3/data/t1707/eros/drive1707e.py` on the tip tree, 6 forwards) as a second chain `chain-eros` after
  `chain-lx.done`; (4) ROWS notes, sheet, result.json. Hand off `waiting` on the chain's rc file if jobs outlast 23:40 PST.

## 22:43 PST 12-12: state after compaction 5

Done since the launch:
- CPU measure script `measure1735.py` (here; runs on yyz2-c31u02 as /mnt/raid/smarton/fasth3-t1735/scripts/measure1735.py):
  `anchors` (recordings only, plus the round trip of each voice when an rt dir is given) and `clips` (per wav: whisper
  medium.en text, WER against the line and against each reference's transcript, ECAPA cosine to A and B on the whole
  track and on the speech span). One row per clip, appended; a rerun skips names it has.
- Anchors on the recordings (c31u02 work/anchors.json): S_same(A) 0.8323 (ten more utterances 0.63 / 0.79 / 0.86),
  S_same(B) 0.4712 (ten more 0.60 / 0.67 / 0.74), S_other 0.3116 (highest of 144 pairs; the two references 0.0019).
- Rule addendum of 22:39 PST in /home/smarton/fasth3/data/voice-match/RULE-voice.txt, written before any clip:
  a clip is "matches" only if it also passes every "partly" line (B's own bar would lie under the partly bar).
- `after1735.sh <label>`: after each broker job the chain copies wav/, rt/ and results.jsonl to c31u02, starts the
  measures there and copies measures-<label>.jsonl and anchors-<label>.json back to out/<label>/. Not yet run end to end.
- The route to the Beanfield hosts (loopback forward) was refused at about 22:38 PST and came back; no tunnel of ours.

Open:
- The LightX2V chain (detached, chain1735.rc in run 6805) has been refused by blx04's gate 7 times by 22:42 PST
  (another FastH3 job, then another owner's job waiting). chain_job retries every 60 s, 150 tries.
- ErosMax: drive1735.py has no ErosMax support. Port from /home/smarton/fasth3/data/t1707/eros/drive1707e.py:
  XFILE / FORWARDS from env, _NEED, CLS = pm.MiniMaxH3Pipeline if XFILE, refs order (the caller's references first),
  create_pipeline without the adapter arguments, the model_load row. Body run1735e.sh = run1735.sh with the exports of
  /home/smarton/fasth3/data/t1707/eros/run1707e.sh (TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1707/eros/dit_cache,
  T1707_FORWARDS=6) on the tip tree and build 7521c0d87053. Then chain `chain-eros` once chain-lx.done exists.
- judge script (rule + addendum per clip and per recipe), sync proxy, sheet, ROWS notes, overhead rows, hand-off.

Next step: check /home/smarton/fasth3/data/t1735/chain-steps.log; when lx-ref has run, read out/lx-ref/results.jsonl
and measures-lx-ref.jsonl, send the first ROWS note and `ttp obligation progress o691`.

## 22:50 PST 12-12: state after compaction 6
- LightX2V chain (chain1735, launched 22:37 PST) is still refused by blx04's gate (try 10 at 22:45 PST: another FastH3
  job runs or waits there). chain_job retries every 60 s for 150 tries. Nothing rendered yet.
- No lane for this task: yyz2-d35u02 has the tip tree, build and the ref2v adapter, but no `models/minimax-h3/transformer_ref`
  folder and no LightX2V DiT cache leaf; its job.lock was held by task 1736. Overhead rows also need the twin on the same box.
  So every clip stays on blx04.
- ErosMax job written: `patch1735e.py` makes `drive1735e.py` from drive1735.py (T1707_XFILE = the fused file v1t,
  T1707_FORWARDS=6, MiniMaxH3Pipeline, the voice before the two pictures, no adapter); body `run1735e.sh`
  (cache /home/smarton/fasth3/data/t1707/eros/dit_cache, serving's fidelity keys, MINIMAX_H3_LOWRES_STEPS=0).
  Collect-only check: ref mode 1 test collected; fl mode fails at collection (being read now).
- Next: fix fl collect; launch chain-eros after chain-lx.done:
  `bash chain1735.sh chain-eros eros-ref:ref:<P1>:run1735e.sh eros-fl:fl:<P2>:run1735e.sh` (P1, P2 as for LightX2V),
  detached with `ttp detach chain1735e --idle-ok "waits on the blx04 broker"`.
- Then: read out/<label>/results.jsonl and measures-<label>.jsonl, judge by RULE-voice.txt, ROWS notes, sheet, overhead rows.
