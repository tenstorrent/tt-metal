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
