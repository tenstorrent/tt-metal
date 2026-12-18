# Task 2088: HyperFlow 8 hedgehog first + last + voice, one thing changed at a time between arm Q4 and arm Q3

Order o1133 (message id 7193). One blx04 broker job (folder `/home/smarton/fasth3/data/t2082/out/s4`, spec
`tt-project/t2088/job-s4.spec`), no code change, nothing lands. Nobody listened to any clip: every row below is a
machine read. A recognizer's text judges no word right or wrong.

## Written before the job (18:16 PST 12-17), not rewritten after

### Baseline block
- Local controls, from job 494 (task 2087, same request, same start noise of job 478, seed 42): J (job 432's own
  prompt) likeness 0.04; P (task 1785's one-speaker prompt) 0.75; Q4 (task 1785's prompt with a second speaker) 0.64.
- Ceiling: voice.wav against itself 1.0. Validated baseline: task 1785's own request on HyperFlow 8, 0.76 (job 489 arm K).
  Floor: no-voice twins -0.14 to -0.05.
- No independent baseline of voice likeness exists on this scene: the authors' CPU clip is the man scene (0.59).
- Known defects of the baseline clips, not judged here: the sign reads 'Home & Ganden' from frame 0; the 17-frame step;
  task 1785's clip says its line twice.
- Job 494's rows by seed (42/43/44): Q3 (job 432's prompt, lines said calmly) 0.06/0.04/0.13; Q4 0.64/0.36/0.64;
  Q2 0.15/0.29/-; Q5 0.03/0.10/-.

### Reading rule
An arm keeps the voice at likeness 0.60 or more, loses it at 0.20 or less, is in between otherwise (likeness of the
whole clip to voice.wav, task 2073's reader, unchanged).

### Stop check
J, P and Q4 at seed 42 must read about 0.04, 0.75 and 0.64 (each within 0.10) with frames equal to job 494's
(sha256 of the raw frames: J e2b5995f97d0, P c00e25756110, Q4 8f4af6531f5d). If not: stop, report it, read no arm.

### Arms (each is Q4's prompt with one thing moved toward Q3's; style words stay 'clearly, in a calm voice')
Files in `/home/smarton/fasth3/data/t2082/in/`, written by `scratch/mkprompts2088.py` (it asserts the word counts).
Word counts of the spoken lines: Q3 10 (hedgehog, first) + 13 (rabbit); Q4 11 (rabbit, first) + 8 (hedgehog).

**Q4 (control)** (`prompt-1785-two.txt`, 616 bytes, sha256 9d5ec47e8535):

```
A bright 3D animated garden centre on a sunny day, in a medium shot with a still camera. On a wooden counter a round, 
plump hedgehog stands on the left, a boxy green hose reel sits in the middle and a grey and white rabbit sits on the 
right. The rabbit stands up, spreads its arms and says clearly, in a calm voice: "The quick delivery arrives on 
Tuesday morning before the market opens." The hedgehog opens its eyes, turns toward the rabbit and answers clearly, 
in a calm voice: "Then we open the shop early on Tuesday." The shop sign, the flower pots and the shelves behind them 
stay still, and there is no music.

```

**Q3 (the arm that loses the voice; not rendered here)** (`prompt-432-calm.txt`, 1224 bytes, sha256 d2dde1052759):

```
A bright, high-quality 3D animated commercial shot set inside the bright, spacious retail garden center. The camera 
frames a steady, well-lit medium shot of a wooden display counter. Sitting in the center of the counter is the boxy 
green retractable wall-mounted hose reel. Standing on the counter to the left of the hose reel is the cute 3D 
animated hedgehog with a round, plump body and soft brown spiky fur. Standing on the counter to the right is the 3D 
animated grey and white rabbit with tall ears, a small pink nose, and large expressive blue eyes. The hedgehog 
gestures warmly with its small paws, looking directly at the camera with a friendly, welcoming expression, and says 
clearly, in a calm voice: "Welcome to Greenfield! We have the best new garden tools!". The rabbit then leans in 
slightly, raising a fluffy paw with an eager, wide-eyed expression, and says clearly, in a calm voice: "Hold on... 
Does this dirt make carrots grow instantly? Asking for a friend.". The scene features vibrant, cinematic Pixar-style 
lighting that highlights the lush potted green plants on the metal shelving in the softly blurred background, while 
the characters display smooth, lifelike micro-movements and natural breathing.

```

**R1** (`prompt-split-scene.txt`, 1081 bytes, sha256 8ed064efe3e6):

```
A bright, high-quality 3D animated commercial shot set inside the bright, spacious retail garden center. The camera 
frames a steady, well-lit medium shot of a wooden display counter. Sitting in the center of the counter is the boxy 
green retractable wall-mounted hose reel. Standing on the counter to the left of the hose reel is the cute 3D 
animated hedgehog with a round, plump body and soft brown spiky fur. Standing on the counter to the right is the 3D 
animated grey and white rabbit with tall ears, a small pink nose, and large expressive blue eyes. The rabbit stands 
up, spreads its arms and says clearly, in a calm voice: "The quick delivery arrives on Tuesday morning before the 
market opens." The hedgehog opens its eyes, turns toward the rabbit and answers clearly, in a calm voice: "Then we 
open the shop early on Tuesday." The scene features vibrant, cinematic Pixar-style lighting that highlights the lush 
potted green plants on the metal shelving in the softly blurred background, while the characters display smooth, 
lifelike micro-movements and natural breathing.

```

**R2** (`prompt-split-words.txt`, 636 bytes, sha256 94de10dbf2ac):

```
A bright 3D animated garden centre on a sunny day, in a medium shot with a still camera. On a wooden counter a round, 
plump hedgehog stands on the left, a boxy green hose reel sits in the middle and a grey and white rabbit sits on the 
right. The rabbit stands up, spreads its arms and says clearly, in a calm voice: "The quick delivery arrives on 
Tuesday morning before the market opens in town." The hedgehog opens its eyes, turns toward the rabbit and answers 
clearly, in a calm voice: "Then we open the shop early on Tuesday morning too." The shop sign, the flower pots and 
the shelves behind them stay still, and there is no music.

```

**R3** (`prompt-split-order.txt`, 616 bytes, sha256 5ecf7adbdd6c):

```
A bright 3D animated garden centre on a sunny day, in a medium shot with a still camera. On a wooden counter a round, 
plump hedgehog stands on the left, a boxy green hose reel sits in the middle and a grey and white rabbit sits on the 
right. The hedgehog opens its eyes, turns toward the rabbit and says clearly, in a calm voice: "The quick delivery 
arrives on Tuesday morning before the market opens." The rabbit stands up, spreads its arms and answers clearly, in a 
calm voice: "Then we open the shop early on Tuesday." The shop sign, the flower pots and the shelves behind them stay 
still, and there is no music.

```

**R1m (extra, seed 42 only, last in the job)** (`prompt-split-scene-nomusic.txt`, 1175 bytes, sha256 3acaaa1bc27f):

```
A bright, high-quality 3D animated commercial shot set inside the bright, spacious retail garden center. The camera 
frames a steady, well-lit medium shot of a wooden display counter. Sitting in the center of the counter is the boxy 
green retractable wall-mounted hose reel. Standing on the counter to the left of the hose reel is the cute 3D 
animated hedgehog with a round, plump body and soft brown spiky fur. Standing on the counter to the right is the 3D 
animated grey and white rabbit with tall ears, a small pink nose, and large expressive blue eyes. The rabbit stands 
up, spreads its arms and says clearly, in a calm voice: "The quick delivery arrives on Tuesday morning before the 
market opens." The hedgehog opens its eyes, turns toward the rabbit and answers clearly, in a calm voice: "Then we 
open the shop early on Tuesday." The shop sign, the flower pots and the shelves behind them stay still, and there is 
no music. The scene features vibrant, cinematic Pixar-style lighting that highlights the lush potted green plants on 
the metal shelving in the softly blurred background, while the characters display smooth, lifelike micro-movements 
and natural breathing.

```

What each arm changes, and the second thing it could not avoid:
- R1 = Q4 with job 432's long scene description: job 432's five opening sentences and its closing sentence take the
  place of Q4's two opening sentences and its closing sentence; the speech part is Q4's, unchanged. Second thing: Q4's
  closing sentence ('... stay still, and there is no music.') belongs to Q4's scene text and goes with it. R1m keeps
  that sentence, so R1 against R1m (one clip) says whether the 'no music' sentence matters.
- R2 = Q4 with longer spoken lines: the rabbit's line gets 'in town' (11 to 13 words), the hedgehog's 'morning too'
  (8 to 10 words); 23 words together as in job 432. Each character gets job 432's word count for that character, so the
  first line is the 13-word one (in job 432 the first line is the 10-word one). Second thing: the words themselves;
  job 432's punctuation and several short sentences per line are not copied.
- R3 = Q4 with the speakers swapped: the hedgehog says the first line, the rabbit answers; each action clause stays
  with its character, the lines and the verbs 'says' / 'answers' stay in place. Second thing: which character says
  which line (unavoidable).
- Not tested by any arm: the action clauses, the lines' content and punctuation (exclamations, questions, several
  sentences), the trailing `".`. If R1, R2 and R3 all keep the voice, the cause is one of these or a combination.

### Job plan
One model load, 8 forwards, clips in this order (a clip starts only while it fits in 570 s; job 494 fitted 15):
J:42, P:42, Q4:42, R1:42, R2:42, R3:42, R1:43, R2:43, R3:43, R1:44, R2:44, R3:44, Q2:44, Q5:44, R1m:42.
blx04 reason: the HyperFlow 8 weights, job 432's inputs, job 494's controls and task 2073's reader are on blx04 only.

### After the job
`scratch/after2088.sh` (detached): `scratch/sound2088.sh s4 hf8-swap` (reader on yyz2-c31u02, folder
`/mnt/raid/smarton/fasth3-t1735/t2088`; signal rows and 17-frame rows on blx04 through fasth3-cpu; second pass
`scratch/lines2088.py` for each line's seconds, likeness and pitch), contact sheets (frames 0, 17, 120, 242) and
`scratch/sum2088.py` (stop check and one line per clip). Output: `/home/smarton/fasth3/data/t2080/sound/t2082/s4/`
(ROWS.txt, SUM.txt, rows-s4.jsonl, rows-s4-lines.jsonl, look/). Listening copies:
`/home/smarton/fasth3/private/t2073-flash-sound/listen/hf8-split-<arm>-s<seed>-raw.wav`.

## State
- 18:17 PST: blx04 broker job 499 submitted and running (chain `chain2082.sh s4`, detached as chain2082-s4 of run 8514;
  done marker `/home/smarton/fasth3/data/t2082/kit/chain2082-s4.done`). The job's exit is 0 (all 15 clips) or 7 (time
  ran out before the last clips: fine, the extras are last). Do not resend for missing extras.
- The after-job read is detached too (after2088 of run 8514, rc file
  `tt-project/state/runs/8514/after2088.rc`): it waits for the done marker and writes
  `/home/smarton/fasth3/data/t2080/sound/t2082/s4/` (ROWS.txt, SUM.txt, rows-s4.jsonl, rows-s4-lines.jsonl, look/).
- Change ledger #11699 on yyz2-c31u02 (reader folder `/mnt/raid/smarton/fasth3-t1735/t2088`), open.

## Next steps (after after2088.rc exists)
1. `cat /home/smarton/fasth3/data/t2080/sound/t2082/s4/SUM.txt`: the stop check first. If it fails: report that, read no arm.
2. Look at the contact sheets `.../s4/look/hf8-swap-sheet-*.png` (frames 0, 17, 120, 242 of every clip) with my own eyes.
3. `ttp note "FIRST: ..."` (stop check and seed 42), `ttp note "ROWS ..."` (all rows, files, one sentence per arm against
   the reading rule). Each says: nobody listened; a recognizer's text judges no word.
4. `ttp obligation receipt o1133 "<evidence>" --milestone hf8-prompt-split-rows`.
5. Box hours: check `bin/fasth3-box-hours` has job 499 (chainlib may book it), else add it.
6. Remove the reader folder (the ledger's undo), `ttp machines change close 11699`.
7. State here, tp-commit, `tp-commit --check`, result.json: `message` (the chat answer), `cells`, `no_push`.

## Result (18:55 PST 12-17)
Job 499 done, all 15 clips. Stop check passes (J 0.04, P 0.75, Q4 0.64, frames equal to job 494's). Likeness s42/43/44:
Q4 0.64/0.36/0.64 (job 494); R1 0.60/0.46/0.18; R2 0.45/0.51/0.14; R3 0.39/0.33/0.17; R1m s42 0.63; Q2 s44 0.22; Q5 s44 0.13.
First speaker's line keeps the voice (0.69-0.77) in 8 of 10 R clips, second speaker's line is another voice (0.02-0.14) in 9 of 10.
No single change reproduces J's loss; combination not separated. Frames looked at (sheets in s4/look): fine, sign 'Home & Ganden' as baseline.
FIRST and ROWS notes sent; milestone hf8-prompt-split-rows receipted; reader folder removed, ledger #11699 closed.
Proposal only: read job 494's Q3 clips per line on CPU (no new job) to see whether Q3's first speaker also loses; then, if wanted, one job with all three changes.
