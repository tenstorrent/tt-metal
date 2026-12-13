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
