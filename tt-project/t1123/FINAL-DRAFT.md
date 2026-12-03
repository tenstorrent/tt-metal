# Task #1123: draft of the last hand-off (written in run 4351, 19:35 PST 12-02)

A draft, from TABLE.txt as it stood at 18:43 PST 12-02. TABLE.txt wins where they differ. Fill `<<...>>` at the
wake for row v1nhf. Not sent anywhere.

## Draft of result.json `message` (posted to the chat verbatim)

No adapter arm is clean by the rule written before the clips (RULE.txt), so nothing was told to sulphur as ready to
serve. An AI read stills and crops; nobody watched the clips in motion. The pairs are there for your own look.

Folder: /home/smarton/fasth3/private/lightx2v-10eros/ (start with TABLE.txt; pairs/ has the reference left, the arm
right). Each arm: 10 s, 1344x768, every forward dense, the four speed defaults off, two clips (the hedgehog start
frame, seed 44; the alley text prompt, seed 6).

| Arm | Forwards | Verdict | What was seen |
| --- | --- | --- | --- |
| Sulphur 3 + Mystic 0.25 + LightX2V | 4 | not clean | hedgehog: fur blurred, and the picture slides out of the start scene by frame 60 with the sign garbled; alley: pale, relief-textured walls the full-steps clip does not have; shimmer unclear |
| Sulphur 3 + Mystic 0.25 + HyperFlow | 8 | not clean | hedgehog: fur blurred (the same stack at full steps is as soft); otherwise the closest to its full-steps clip: same cut, plain white alley; shimmer unclear |
| ErosMax full + LightX2V | 4 | not clean | hedgehog: fur blurred (ErosMax at full steps is softer still); no shimmer seen on the still sign; keeps the scene and the readable sign all 243 frames; darkens about 6 grey levels by frame 120; alley pale with warped walls, shimmer unclear |
| ErosMax full + HyperFlow | 8 | <<verdict>> | <<what was seen>> |

Mystic V5 on Sulphur 3 at full steps (49 forwards): at strength 1.0 it does not hold on either clip (wrong picture);
at 0.25 the alley holds and the hedgehog misses by a small margin (its cut comes at 4.25 s against 4.75 s, mild blur).
Plain Sulphur 3 stays the full-steps baseline; ErosMax at full steps is soft with or without Mystic.

In each of the three arms read before v1nhf the blur is already in the same stack at full steps, so the step adapter
does not add it. What the LightX2V adapter adds on these finetunes is the pale, textured alley and (on Sulphur 3 +
Mystic) the slide out of the start scene; the Sulphur 3 + Mystic HyperFlow arm shows neither <<and ARM v1nhf?>>.

Not rendered: ErosMax + Mystic 0.25 with LightX2V (4) and with HyperFlow (8). They need 4 more device jobs; the task
used <<13 or 14>> of its 14. They are queued as a follow-up.

Not checked: motion (no one watched the clips), VBench and the background-stability measure on the adapter clips,
any seed or case beyond these two clips an arm, the served settings (the arms ran with the speed defaults off and
all dense, which is slower than serving: about 3.5 s a forward).

blx04 jobs: 160, 183, 228 (Mystic 1.0 on Sulphur 3), 172, 194 (Mystic 0.25), 242, 268 (Sulphur 3 + Mystic 0.25 +
LightX2V), 257, 287 (the same + HyperFlow), 299, 314 (ErosMax + LightX2V), 320, 329 (ErosMax + HyperFlow)
<<check each id against chains/<row>.results and TABLE.txt>>. Notes to sulphur for a clean arm: none.

## Draft of the follow-up (rows v1nm025lx and v1nm025hf)

title: ErosMax full + Mystic 0.25 on LightX2V (4 forwards) and on HyperFlow (8): the two rows task #1123 left

spec (self-contained; check paths against tt-project/t1123/NOTES.md before queueing):
- Render the two rows task #1123 did not reach under its cap of 14 jobs: ErosMax full file (v1n) with Mystic V5
  fused at 0.25 (base name v1nm025), with the LightX2V fl2v v1.3 adapter at 4 forwards (row v1nm025lx) and with the
  HyperFlow v1.0 adapter at 8 forwards (row v1nm025hf). 2 jobs a row (the first writes the model's device files and
  ends at its time limit, the second renders both clips): 4 jobs, cap 6.
- Reuse task #1123's tooling in tt-project/t1123 (seq1123s.sh, chain1123s.sh, run1123s.sh, hybrid1123.py,
  look1123a.py, lookfollow1123.sh, waitlook1123.sh) and its tree copy and build. The base v1nm025 must be built
  first: tt-project/t1123/chains/hybrid-v1nm025.rc is 1 on purpose (task #1123 held it); read NOTES.md on why and
  on the one-leaf-at-a-time disk rule before building it.
- Same clips as every arm: hedgehog start frame (ex4, seed 44) and alley text (seed 6), 10 s, 243 frames, 1344x768,
  every forward dense, the four speed defaults off, 600 s a job, never 1200, --preemptable, blx04's broker only.
- Read each row by /home/smarton/fasth3/private/lightx2v-10eros/RULE.txt (never rewritten) beside the two ends,
  ErosMax + Mystic at full steps if a clip of it exists (else ErosMax at full steps, task #1143's clips), and arms
  v1nlx and v1nhf. Add both to ADAPTER ROWS in TABLE.txt (copy the table first). A note to sulphur only for verdict
  `clean`. no_push.
