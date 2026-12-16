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

## Next
1. rsync out/ back to /home/smarton/fasth3/data/t1959/out/, read DER / PLAIN / ROW lines, judge whose voice.
2. Copy rows.jsonl, derived.json, refs.json to tt-project/t1959/ and commit (tp-commit).
3. Note "ROWS weak seeds <HH:MM PST>", verdict, the device job named for the coordinator (message id 5468).
4. Remove /mnt/raid/smarton/fasth3-t1735/t1959 on yyz2-c31u02 (removal rule), close ledger 10990.
5. ttp obligation receipt o954, result.json in tt-project/state/runs/7867/.
