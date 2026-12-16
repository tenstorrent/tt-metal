# Task 1959: why seeds 43 and 46 do not take the reference voice (ErosMax fast, plain prompt)

No device job, no tree change, no push. CPU measures on yyz2-c31u02 only.

## Done
- Step 1 (note 04:43 PST 12-16): the weak clips DO speak. Every clip of seeds 43 and 46 says the full line
  from 0.0 s with 0 word errors, 5.0-9.8 s of speech; controls 5.6-9.6 s. Not a no-speech read.
  sB (to the sent voice, line 0.30): s43 4 fwd 0.174 / 0.278 (rolled) / 0.174, 8 fwd 0.164;
  s46 4 fwd 0.124 / 0.239 (rolled) / 0.118, 8 fwd 0.175. Controls 42/44/45/47: 0.35-0.54; s52 0.235 / 0.324.
- Step 2: whose1959.py (pitch by autocorrelation, ECAPA on the line alone, cosines to the no-voice twins)
  ran on 42 clips of list1959.tsv, detached job t1959-whose, rc 0, WHOSE_DONE at about 04:54 PST.
  Output on yyz2-c31u02: /mnt/raid/smarton/fasth3-t1735/t1959/out/{rows.jsonl,derived.json,refs.json,emb.npz};
  log: tt-project/state/runs/7867/t1959-whose.log (ROW, DER, PLAIN lines).
  References: voice B median pitch 167.4 Hz (its 12 utterances 146-178), voice A 97.4 Hz;
  same-speaker cosine for B min 0.47, median 0.66; A ref to B ref 0.002.
- Step 3 (records): task 1946's 1p-af and task 1949/1956's clips pad to the same rung (79872);
  packed rows 78058 (short prompt) / 78064 (vd prompt) / 78574 (long prompt, 500 words).
  Same pictures, voice file, list order, Euler one pass, MINIMAX_H3_PROMPT_KEYFRAMES=1.
  The one difference on a same-seed pair is the prompt: seed 43 at 8 forwards reads 0.505 (short, blx04) /
  0.413 (vd, yyz2-c21u08) against 0.164 (long). No seed-46 voice clip with the short prompt is on record.

- Step 2 read (rows1959.jsonl, derived1959.json, refs1959.json; the note is ROWS-note.txt, posted about 05:02 PST):
  weak clips = the model's own voice for the long prompt, moved a little towards the reference.
  On the line alone, to the sent voice: s43 0.16-0.19, s46 0.10-0.23, passing 44/45/47 0.39-0.51, s42 0.29-0.33,
  s52 0.21-0.24, no-voice clips -0.01-0.10. To the no-voice clips: weak 0.68 (0.54-0.78), passing 0.46, no-voice among
  themselves 0.80 (other seed same prompt 0.77, same seed 0.91). Pitch does not separate (all 169-204 Hz, ref 167 Hz).
  Side read, not in the note: invented speech after the line often scores nearer the reference than the line itself
  (s43 rolled 0.185 line / 0.359 after; s44 8 fwd 0.396 / 0.620; s47 the other way), which is why task 1949's rolled
  clips read about 0.10 higher on the whole span. Short segments, noisy.
- Step 3 final: the long prompt = the short prompt of 1p-af (first 364 bytes, sha 10dea3052e2cefd3) + 19 sentences
  (516 tokens), two of them on the sound. That is the one recipe difference; rung equal (79872).
  The drivers record the voice differently (1946: path; 1956: hash of the decoded wave), both read voiceB-ref.wav.
- Step 4 verdict: the prompt, with the seed deciding how far it goes; no request key; not the noise alone.
  Open: length or the two sound sentences; seed 46 on the short prompt.
  Job named for the coordinator (message id 5468), not run: ErosMax fast one pass 8 fwd, voice B unshifted + first +
  last not offset, seeds 43, 46, 44, prompts short / long / short + 2 sound sentences / long without them, 12 clips,
  about 5 min by estimate, blx04 through its broker; measure with whose1959.py on yyz2-c31u02.

- Prompts for the settling job, written here: prompt-short.txt (364 bytes, sha 10dea3052e2cefd3 = 1p-af's prompt),
  prompt-short-sound.txt (639 bytes, short + the two sound sentences), prompt-long-nosound.txt (2500 bytes, long
  without them); the long prompt is tt-project/t1956/prompt-long.txt.
- Clean-up done by 05:00 PST: /mnt/raid/smarton/fasth3-t1735/t1959 on yyz2-c31u02 removed (24 files, all mine,
  no links, not a mount point, no process on it), ledger 10990 closed. Copies stay on the project host in
  /home/smarton/fasth3/data/t1959 (ledger 10991, ends 12-23).

- Coordinator update of 05:02 PST: the device job on forwards, driver and prompt text (seeds 42-47, follow-up
  23463 of task 1952) is queued as its own task; no job is proposed from here. The difference and the prompt clips
  it could add went out as the note 'RECIPE:' (text in RECIPE-note.txt).

## Next
Nothing left in this task.
