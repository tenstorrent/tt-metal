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

## 23:02 PST 12-12: state after compaction 7

Chains (all detached from run 6805, all on blx04 through its broker, one job at a time):
- `chain1735` (chain-lx): step lx-ref is job 712, submitted 22:52 PST, rendering; then lx-fl. Rows in
  `/home/smarton/fasth3/data/t1735/out/lx-ref/results.jsonl`.
- `chain1735e` (chain-eros): waits for `chain-lx.done`, then eros-ref and eros-fl (body run1735e.sh, 6 forwards).
- `chain1735t` (chain-tag, launched 22:58 PST): waits for `chain-eros.done`, then lx-tag and eros-tag: the same
  clips with `set/prompt-tag.txt` (the guide's form: `<Audio 1> is the voice-timbre reference for <Subject 1> (S1).`
  and the line in `<d>[English] ...</d>`), plan `wanc,wvw,nva,nvb,anc` at seeds 42, 43, 44. Queued ahead of the
  first verdict because the model card read (below) says the prompt has to name the clip, and our set's prompt
  (plain prose, like a user's) does not.
- `after1735.sh` (the hook after every job): copies sound and rows to yyz2-c31u02, starts the measures there, brings
  back every label's measures made so far, runs `cpu/judge1735.py` into `out/<label>/judge.md` + `judge.json`, and
  reports a result for obligation o691. A job's own measures arrive with a LATER call: by hand
  `bash /home/smarton/fasth3/data/t1735/job/after1735.sh lx-ref`.

First device rows, LightX2V ref2v 4 forwards, job 712, blx04, tree a03c58046a92, keep_audio_encoder on, 0 kernel
builds, host load 23-34:
- reference route, no sound: 12.31-12.44 s; repeated voice 12.51-12.52 s (+0.2 s); NEW voice 15.18-15.56 s
  (+2.9 to +3.2 s), all of it in the reference encode (`vae_encode` 2.70-2.82 s against 0.005 s). Task 1707 read
  +0.77 to +0.89 s for a new soundtrack: to be set beside it with the host load of each (the encode is on the host).
- `n` in the plan forgets every kept soundtrack, so at seeds 43 and 44 the clip `va-sNN` after `nvb-sNN` is new
  again (same noise and reference as `nva-sNN`: a free repeat check); `voice_new` in the row is the truth.

Model card and authors' pipeline (step 6's read, done): at most 3 audio clips of 2-15 s (README.md:75); no
transcript needed; the prompt must name the clip (`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md:100-103`, card example
README.md:388) and give the line as `<Subject N> (S1) says, <d>[English] ...</d>` (`:260-266`); weights
`transformer_ref`, no audio adapter; no audio guidance or reference strength (CFG-distilled); the LightX2V card's
Ref2VA row never mentions audio; the ErosMax advanced workflow's note: "Audio references work; reliable voice
cloning is not established." Our pipeline adds only the bare label `<Audio j>: ` (packing_ref2va.py:606-643).

Coordinator update 22:51 PST: serving sends its served rows on my set (its note dffb4716b18d4bd7) with the clips of
its rows 2 and 3 for my scoring: same measure and anchors, labelled by the model that ran; a served "LightX2V" row
from before its front-door fix is a HyperFlow reference-route clip, kept apart. Check: my clips feed the reference
as serving does (32 kHz; mine are 6.4 s and 6.8 s, under the clip length, so no cut applies).
yyz2-d35u02 was looked at twice: its dit cache has no LightX2V and no ErosMax leaf and its model folder no
`transformer_ref`, so nothing of this task can run there; everything stays on blx04. Order o694: nothing changed.

Next step: when job 712 ends, `bash job/after1735.sh lx-ref` until `out/lx-ref/measures-lx-ref.jsonl` has 15 rows,
read `out/lx-ref/judge.md`, send `ttp note "ROWS ..."` (first rows due in chat by 00:30 PST), `ttp obligation
progress o691`. Then the sync look, the sheet, serving's clips, the overhead rows beside 1707's.

## 23:05 PST 12-12: state after compaction 8 (hand-off `waiting`)

Done:
- lx-ref is rendered whole: blx04 job 712 (22:52:03 to 22:59:36 PST, exit 0), 17 clips with 2 warm-ups, about 7.5
  box-minutes, tree a03c58046a92, 0 kernel builds, host load 23-37. Rows: `/home/smarton/fasth3/data/t1735/out/lx-ref/results.jsonl`.
- Finding: `keep_audio_encoder` was NOT in effect in job 712. The driver set it on the built pipeline, but the
  residency table is filled in `__init__` (pipeline_minimax_h3.py `_register_residency`), so every new voice reloaded
  the audio encoder (reference encode 2.70-2.82 s). The row's `keep_audio_encoder: True` is wrong for job 712.
  Job 712's new-voice seconds read as "as served today" (the switch is on no serving box yet).
- Fix (drive1735.py, drive1735e.py, copies here): `CLS.keep_audio_encoder = True` before `CLS.create_pipeline(`, and the
  model_load row has `audio_encoder_evictable` (must read False). lx-fl is not affected (no audio encoder in t2va);
  eros-ref, lx-tag and eros-tag run with the encoder truly kept. For ErosMax this is untested on the device.
- First LightX2V rows (pipeline call seconds, against the no-sound clip of the reference route at the same seed):
  no sound 12.312 / 12.325 / 12.367 s (seeds 42 / 43 / 44); repeated voice 12.516 / 12.508 / 12.504 s = +0.20 / +0.18 /
  +0.14 s; new voice, encoder not kept, 15.460 / 15.273 / 15.255 s = +3.15 / +2.95 / +2.89 s, all in the reference encode.
  Stage split va-s42 (new): text encoder 0.390 + reference encode 2.816 + denoising 10.606 + audio 0.058 + video decode
  1.420 + untracked 0.071 = 15.361 s. anc-s42: 0.360 + 0.005 + 10.415 + 0.057 + 1.434 + 0.041 = 12.312 s.
  Beside task 1707: repeated -0.04 to +0.26 s there (agrees); new with the encoder kept +0.77 to +0.89 s there; its
  "no cuts" row +2.6 s (reload 2.1 + encode 0.6) agrees with job 712.
- The hook after1735.sh was rebuilt (copy-back of every label's measures, judge table, progress report). It ran after
  job 712 at 23:00:50 PST: 15 tracks copied to c31u02, measures 0 then (the measure started; host load there 102-108).

Running, detached, resumable (rc files in the run folder of run 6805):
- chain1735 (chain-lx): lx-ref done, lx-fl waits for blx04's gate (refused at 23:00:57 PST: another FastH3 job there).
- chain1735e waits for `chain-lx.done`, then eros-ref and eros-fl. chain1735t waits for `chain-eros.done`, then
  lx-tag and eros-tag (the prompt that names the clip, `prompt-tag.txt`).
- c31u02: the lx-ref measure under `work/measure-lx-ref.lock`, log `work/measure-lx-ref.log`.

Next step, exactly:
1. `bash /home/smarton/fasth3/data/t1735/job/after1735.sh lx-ref` (fetches the measures made so far, rewrites
   `out/lx-ref/judge.md`); read `judge.md`. 15 rows in `out/lx-ref/measures-lx-ref.jsonl` = whole.
2. `ttp note "ROWS LightX2V ..."` with the verdict word, per-clip similarities, anchors, WER (due in chat by 00:30 PST).
3. Check va-s43 against nva-s43 by `frames_sha256` / `audio_sha256` (same noise and reference, both new).
4. As jobs end: `audio_encoder_evictable` False and a new voice's `vae_encode` about 0.6-0.9 s in eros-ref / lx-tag.
5. Sync proxy or look on 3 clips a recipe, the sheet in `/home/smarton/fasth3/private/voice-ref/`, serving's clips
   (its note dffb4716b18d4bd7, rows 2 and 3) scored with the same measure and labelled by the model that ran.
6. Verdict by 02:30 PST; `ttp obligation receipt o691` when the answer exists (progress due every 2 h).

## 23:12 PST 12-12: LightX2V voice rows are in (verdict partly: 5 matches, 1 does not)

- The lx-ref measure failed at first: `set/line.txt` was missing on c31u02. Copied; the measure ran whole (15 tracks).
  Rows: `/home/smarton/fasth3/data/t1735/out/lx-ref/measures-lx-ref.jsonl`, table `out/lx-ref/judge.md`, `judge.json`.
- Voice A: s_A 0.713 / 0.748 / 0.734 (seeds 42 / 43 / 44), s_B -0.044 / 0.015 / -0.042, no reference -0.037 / -0.054 / -0.023: matches x3.
- Voice B: s_B 0.559 / 0.035 / 0.647, s_A 0.047 / 0.050 / -0.025, no reference -0.021 / 0.003 / -0.001: matches, does not, matches.
- WER of the line: A 0 / 0 / 1.91 (words added after the line), B 0.91 (words added before) / 0 / 0.18. The line is whole in all 6.
- Same noise and reference twice = same clip by `frames_sha256` and `audio_sha256` (va-s43 = nva-s43, va-s44 = nva-s44, the -r2 pairs).
- The hook takes over 2 min by hand (its ssh steps): run it with `timeout 100 ... &`-free small steps instead:
  `rsync` of `work/measures-<label>.jsonl` from c31u02, then `python3 -I cpu/judge1735.py ...` as in the hook's J().
- ROWS note for LightX2V sent 23:12 PST. Open: lx-fl twin, eros-ref, eros-fl, lx-tag, eros-tag (all wait for blx04's
  gate), sync, sheet, serving's clips. The coordinator (23:05 PST) allows ErosMax clips on yyz2-d35u02 if sooner: v1t is
  there; check first what the ErosMax reference job loads (is `models/minimax-h3/transformer_ref` read for its
  config or VAEs?) and that each file is on the box; the tree, the set and an untimed warm-up job are needed there.

## 23:40 PST 12-12 (run 6825): ErosMax moved to yyz2-d35u02
- blx04 broker gate still refuses lx-fl (try 27+ at 23:29 PST). chain1735e/t (ErosMax on blx04) stopped by `ttp detach --stop`.
- New: job1735d.sh (box side, /mnt/raid/smarton/fasth3-d35u02/bin/), send1735d.sh (host side, under `ttp lock yyz2-d35u02`, copies out/<label> back to data/t1735/out/), chain1735d.sh (detached as chain1735d2; state data/t1735/chaind.state, log chaind.log): warm (untimed wanc-s42,wvw-s42) -> ref (13 clips) -> fl (wfl + 3 clips).
- Voice set, drive1735e.py, unset.inc staged under $T/t1735/ on the box. Warm-up job warm-1 started 23:31 PST (building the ErosMax dit weight cache).
- Next: when chaind.log shows the steps done, run the measures (after1735.sh style) on c31u02 for out/eros-ref, eros-fl; judge table; eros-tag arm; lx-fl on blx04 when its gate opens.

## 23:36 PST 12-13 (run 6827): wake was spurious
- The probe matched the stale "chain done/stop" line of the first chain1735d run (tag with a dot, rc 2). chain1735d2 (pid 1246224) is running; warm-1 on yyz2-d35u02 started 23:31 PST, no rc yet. Nothing to measure yet.
- Probe now: chaind.state has `ref` (eros-ref clips done) or chaind.log has a 2nd "chain done/stop" line.

## 23:41 PST 12-12 (run 6829): warm-1 done, ref running
- warm-1 rc 0 at 23:37 PST (ErosMax dit cache built on yyz2-d35u02). chain1735d2 (pid 1246224) moved on to the ref step (13 clips).
- Probe: chaind.state holds `ref`, or a chain-done line after 23:37 PST in chaind.log. Then: measures on c31u02 for out/eros-ref, judge table, ROWS; then eros-fl; lx-fl on blx04 when its gate opens; female-scene addition (update 23:36), folders voice-ref/lightx2v and voice-ref/erosmax.

## 23:50 PST 12-12 (run 6833): eros-ref done, measures started
- eros-ref (13 clips) rc 0 on yyz2-d35u02 at 23:45 PST; seconds: new voice 14.0-14.2, repeated 13.1-13.3 (13.1 twin-like rows: anc 13.1-13.3), evictable False. results in data/t1735/out/eros-ref/.
- after1735.sh eros-ref ran 23:48 (13 tracks copied, measure started on c31u02, log work/measure-eros-ref.log). chain1735d2 now on the fl step (twin).
- Next: when c31u02 `work/measures-eros-ref.jsonl` has 13 lines: `bash data/t1735/job/after1735.sh eros-ref` again (brings measures, rewrites judge.md), ROWS ErosMax note, folders voice-ref/lightx2v + voice-ref/erosmax, female scene (update 23:36), voice-tag arms, sync, lx-fl on blx04 when gate opens, verdict by 02:30 PST.

## 12-12 23:55 PST (run 6834)
- Done: LightX2V verdict partly (5 of 6 match, voice B seed 43 does not), ErosMax verdict partly (1/2/3), ROWS notes sent. LightX2V twin lx-fl done, overheads computed.
- Folders: private/voice-ref/lightx2v/ (clips, recordings, README with the per-clip table) made; erosmax/ has recordings only, clips + README after the twin.
- drive1735e.py: new text-only arm `t2` (for the woman start picture); prompt-woman-pic.txt staged on d35u02. chain1735f.sh queued `send1735d.sh t2-N 400 eros-t2 fl t2-s42 <prompt>` behind the twin (state data/t1735/chainf.state, log chainf.log).
- ErosMax twin eros-fl: job fl-1 on d35u02 since 23:52 PST (plan wfl-s42,fl-s42,fl-s43,fl-s44); chain1735d2.
- Next: after1735.sh eros-fl; re-judge eros-ref with twin out/eros-fl and box label yyz2-d35u02; cut frames at 1.0 s and 5.5 s of the t2 clip as the woman's first/last picture (state source = our ErosMax output); RULE-voice.txt dated addendum naming the scene BEFORE opening its clips; reply to sulphur on note dffb4716b18d4bd7 with picture + prompt before rendering; LightX2V ref2v female scene on blx04 (voice B, controls no ref and voice A, seeds 42-44; TT_METAL_HOME in job env); voice-tag and longer-reference arms for seed 43; re-timed new-voice clip with encoder kept; sync check; verdict note by 02:30 PST incl. folder path; ttp obligation progress o691.

## 00:20 PST 12-13: state (run 6836)
- Fixed: env1735.yaml (TT_METAL_HOME in the broker job env), hook box label (eros-* -> yyz2-d35u02), eros-ref re-judged against twin eros-fl.
- lx-w (female scene, LightX2V ref2v, anc/vb/va x seeds 42-44) rendered: blx04 job 727, exit 0. Hook after-lx-w + sync-w running detached (state/runs/6836).
  Chain `chain-w` (chain1735w.sh) then runs lx-tag (tag prompt arms). Not yet queued: longer-reference arm, ErosMax tag arm, re-timed new-voice with encoder kept.
- Sync: grid proxy sync1735.py on the man clips is NOISE (corr <= null); woman scene uses SYNC_BOX on a still speaker; plus a look at 3 clips.
- private/voice-ref/erosmax/ built (13 clips, recordings, README). lightx2v-woman not yet.
- New observation: lx-w new-voice clip costs +0.8 s vs the same job's no-reference clip (job 727), against +2.9..3.3 s in job 712/721: host load dependent encode? read judge.md load column.
- 00:25 PST: chain-g (chain1735g.sh, detached from run 6840) queues ErosMax scene W (eros-w: warm gwarm, then gw) and the tag arm (eros-tag: gtag) on yyz2-d35u02, retry on 7/75/255 every 90 s, state data/t1735/chaing.state, log chaing.log. d35u02 held by task 1736, route flaky; d30u08 route refused. send1735d.sh stages set-woman and prompt-tag.txt under the lock hold. blx04 job 730 (lx-tag) queued. ROWS note for lx-w posted. Next: when chain-g steps finish, run after1735.sh-style measures/judge for eros-w and eros-tag on c31u02; judge lx-tag after job 730; longer-reference arm; sync; sheet; verdict note 02:30 PST.

## 00:25 PST 12-13 (run 6849)
- ssh to yyz2-d35u02 and yyz2-d30u08 answers again. chain-g (pid 1864337) holds the d35u02 lock and runs gwarm (ErosMax woman-scene warm-up) since 00:21 PST; then gw (9 clips, scene W), then gtag (10 clips, tag arm). State: data/t1735/chaing.state, log data/t1735/chaing.log.
- lx-tag = blx04 job 730 (chain-w, state data/t1735/chain-w.state). lx-w clips already measured (voice B 3/3, man voice on woman 0/3).
- Next: after1735.sh eros-w / lx-tag / eros-tag; ROWS notes; sheet folders (lightx2v-woman, erosmax-woman); verdict note by 02:30 PST with both folders; obligation receipt o691.

## 00:40 PST 12-13 (run 6858)
- gwarm rc 0 (00:24), gw rc 0 (00:31 PST): eros-w (ErosMax woman scene, 9 clips, 21 result rows) is on data/t1735/out/eros-w. chain-g now runs gtag (eros-tag, 10 clips) on yyz2-d35u02.
- lx-tag (blx04 job 730) completed; its 9 tracks measured on c31u02 (nvb-s43 sB 0.08, nvb-s44 sB 0.17: the tag does not bring voice B to matching on woman... man scene, to be judged by the rule table).
- after1735.sh now judges eros-w too. Detached after-w1 (run 6858: eros-w then lx-tag) copies tracks and starts the measures; second call of the same hook brings the measures back.
- Next: after1735.sh eros-w (again, brings measures, writes judge.md), after1735.sh lx-tag; after eros-tag ends: after1735.sh eros-tag; folders voice-ref/lightx2v-woman, erosmax-woman; ROWS notes; RULE addendum if not yet; verdict note 02:30 PST with both folder paths; ttp obligation receipt o691.

## 01:05 PST run 6864
- Sync look sheets made on c31u02 (look1735.py; data/t1735/look/*.png): lx-ref va-s42, lx-w vb-s42, eros-ref va-s42, eros-w va-s42/vb-s42. Mouths open during the line's span in all; no visible lag at 6 frames per clip. This is the proxy plus a look (not SyncNet), coarse. Note both ErosMax "w" clips show the MAN.
- BUG FOUND: eros-w (ErosMax woman scene) is invalid. The box's bin/job1735d.sh was a stale copy without T1735_PICS, so it rendered set/ (man) pictures with the woman prompt; va-s42 is byte-identical to eros-ref va-s42. Withdraw "ErosMax misses voice B even with a woman in the picture". Fixed script deployed to yyz2-d35u02 (md5 677b5078...). Rerun: chain1735h.sh (label eros-w2, state data/t1735/chainh.state, log chainh.log), detached as chain-h in run 6864. after1735.sh now judges eros-w2 too (copied to data/t1735/job/).
- lx-w used the woman pictures (frames show her): LightX2V woman-scene rows stand.
- eros-tag (gtag, man pictures, tag prompt) rc 0 08:41 UTC; after-tag detached to copy and measure.
- Next: after1735.sh eros-w2 (twice: copy, then fetch); judge; then folders/README (erosmax-woman must use eros-w2, not eros-w); verdict note by 02:30 PST.

## 01:08 PST 12-13 (run 6873): eros-w2, served f301 rows, verdict inputs
- eros-w2 (ErosMax v1t, woman scene, d35u02, hw 9 clips rc 0 08:57 UTC): picture proven per clip by picchk.py (frame 0 vs woman first.jpg 5.7-6.1, vs man 104): all 9 WOMAN. eros-w (void) replaced by eros-w2 in private/voice-ref/erosmax-woman (INVALID.txt removed, clips and README from eros-w2, clips.sha256).
- eros-w2 result: voice B (female) on the woman 3/3 matches (sB 0.45-0.52, no-ref control 0.03-0.15), voice A (male) on the woman 0/3 (sA 0.00-0.06). Same as LightX2V on the woman (B 0.69-0.71, A 0.19-0.27). So the miss of ErosMax voice B on the MAN picture was the voice not fitting the face, not our port: update 01:03 step (a)/(b) skipped; line = "the model" (face-gated), not ours. Card-file fetch on d30u08 left to finish, unused.
- Line spoken but extra words ahead of it in eros-w2 vb 3/3 (WER 0.55-0.73 over the whole text; the controls without reference do the same), lx-w vb 2/3 clean.
- Sync: SYNC_BOX proxy on eros-w2 vb: lag -458/-125/-208 ms, corr 0.22/0.46/0.27 vs null 0.27/0.25/0.28: no reading (noise); look sheet data/t1735/look/eros-w2-vb-s42.png: woman speaks, mouth moves through the line.
- Served f301 clips (sulphur run 32774, h3-10eros-max-r2v for reference clips, h3-10eros-max for plain): scored on c31u02, measures data/t1735/measures-serve-f301.jsonl, wavs + sha256 out/serve-f301. A-new/A-rep sA 0.62 (partly, bar 0.68), B-new sB 0.03 (does not), plain/ref0 ~0. Reply sent on note b48ed9950ad53bd5 (filed as 873d156cadd9668d).
- after1735.sh now also brings back eros-w2 and lx-w measures.
- Overhead (vs same fl2v job): LightX2V repeated +0.4-0.5 s, new +2.9-3.3 s as served (encoder reloaded each new voice), +0.76 s with keep_audio_encoder kept (lx-w job 727); ErosMax new +1.0-1.2 s, repeated +0.4-0.5 s.
- Next: verdict note, ROWS note, obligation progress/receipt o691, result.json with message and cells; score later served clips if paths arrive.

## 01:15 PST 12-13 (run 6881): housekeeping wake, checks of the verdict

- Wake reason: the coordinator's 01:25 PST update (after1735.sh modified in the root). It was already committed in
  f6fd4a8f75a6 at 01:06:55 PST; `git status` of tt-project/t1735 is clean. The two uncommitted t1736 files in the root
  belong to task 1736.
- No process, chain or detached job of this task runs (chain state files last written 00:57 PST; process list empty).
- Change ledger: #9868 (yyz2-d35u02: lane folder t1735, 404 MB, and bin/job1735d.sh), #9869 (yyz2-c31u02:
  /mnt/raid/smarton/fasth3-t1735, 4.2 G), #9862 (yyz2-d30u08: the card's public file, 40 GB, fetched, unused). All end
  2026-12-27; each entry has its undo command.
- Verdict numbers re-read against out/{lx-ref,eros-ref,lx-w,eros-w2}/judge.md: similarity rows and counts agree.
  Two wordings of run 6873's message made exact in run 6881's hand-off:
  1. LightX2V new voice, audio encoder reloaded (job 712): +3.28 to +3.32 s against the first+last twin, +2.89 to
     +3.15 s against the reference route without sound (6873 said "+3.0 s").
  2. ErosMax's new-voice +1.02 to +1.22 s (eros-ref) was measured with the audio encoder kept
     (`audio_encoder_evictable` False), not with the reload. No ErosMax row with the reload exists in this task; on
     LightX2V the reload is about 2.1-2.4 s (job 712 against job 727; task 1707: 2.1-2.2 s).
  3. LightX2V new voice with the encoder kept: +0.76 s is against the no-sound clip of the reference route (job 727
     has no first+last twin). That route without sound is 0.17-0.40 s slower than the first+last twin (job 712), so
     against first+last it is about +0.9 to +1.2 s (derived, not a row).
  `keep_audio_encoder` is on ltx-rt since b59f548ea540, default False: serving pays the reload unless it loads with it.
- Served f201 scores were only on yyz2-c31u02 (work/measures-serve-f201.jsonl): copied to
  data/t1735/measures-serve-f201.jsonl. A-new/A-rep sA 0.621, plain and ref0 about 0; no voice B clip from f201 (the
  0.03 is f301's B-new).
- o705: progress recorded for point 3 (woman scene for both recipes, the line for users). Points 1 and 2 are tasks
  1745 and 1736.
