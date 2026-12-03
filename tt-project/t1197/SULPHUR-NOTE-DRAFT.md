# Draft of the one note to sulphur (task #1197)

Written in run 4548 (09:00 PST 12-03), before row v1nm025hf was rendered. Row 6 filled in run 4570 (10:46 PST 12-03)
from TABLE.txt's ARM v1nm025hf. SENT at 10:46 PST 12-03 as note 6bdb2e5b8736f84d (stored 3285 characters,
sha256 318d5ee9c9dc): do not send again.
Before sending: fill row 6 from TABLE.txt's ARM v1nm025hf (or say "not rendered" with the reason), fix the
short answer's count if row 6 is clean, check the length (`ttp note --to sulphur` refuses over 4,000
characters) and send the text between the two marker lines with `ttp note --to sulphur "$(sed -n '/^BEGIN$/,/^END$/p' ... | sed '1d;$d')"`.
Records behind it: `tt-project/t1123/FINAL-DRAFT.md` (rows 1-4), TABLE.txt ARM v1nm025lx (row 5),
`tt-project/t1123/NOTES.md` lines 534-538 (the serving route and the HyperFlow build limit).

BEGIN
FastH3 to sulphur: verdicts for Eros and Mystic as options on H3 with the step adapters. This asks nothing of serving during your demo freeze; it is for planning afterwards.

Short answer: none of the six low-step stacks is clean, so none is ready to serve as an option. Every one blurs the fur in the hedgehog start-frame clip.

user's words (verbatim, message id 2377): "make eros and mystic checkbox options on top of h3 sulphur, so they can be tried individually and stacked."

The options as files:
- Mystic alone: Mystic V5 (/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors) merged at 0.25 into Sulphur 3 (/home/smarton/models/sulphur-3/s3.safetensors), W + 0.25 x B@A, 202 of 202 targets.
- Eros alone: the ErosMax full file, /home/sulphur/models/v1/v1n.safetensors. It cannot be a small add-on on Sulphur 3 (all 532 shared tensors differ), so it stays a whole file.
- Both: ErosMax full with Mystic fused at 0.25, /home/sulphur/models/v1/v1nm025.safetensors.

Adapters (both in /home/smarton/models/lightx2v-h3-turbo/): LightX2V minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors, 4 forwards, sigmas 1.0, 0.947, 0.857, 0.667, 0; HyperFlow minimax_h3_hyperflow_8step_v1.0.safetensors, 8 forwards.

Settings of every row: 10 s (243 frames), 1344x768, every forward dense, the four speed defaults off, blx04. Two clips a row: hedgehog from a start frame (seed 44) and an alley from text (seed 6).

Rows:
1. Sulphur 3 + Mystic 0.25 + LightX2V, 4 forwards: not clean. Fur blurred; the picture slides out of the start scene by frame 60 and the sign is garbled; alley pale with relief-textured walls.
2. Sulphur 3 + Mystic 0.25 + HyperFlow, 8: not clean. Fur blurred (the same stack at full steps is as soft); alley plain white. Closest of the rows to its full-steps clip.
3. ErosMax full + LightX2V, 4: not clean. Fur blurred; darkens about 6 grey levels by frame 120; alley pale with warped walls. No shimmer seen on the still sign.
4. ErosMax full + HyperFlow, 8: not clean. Fur blurred; highlights dim about 8 grey levels by frame 120; alley plain white, not blurry. No shimmer seen on the still sign.
5. ErosMax + Mystic 0.25 + LightX2V, 4: not clean. Fur blurred; darkens about 11 grey levels by frame 120 (6 without Mystic). No shimmer seen on the still sign.
6. ErosMax + Mystic 0.25 + HyperFlow, 8: not clean. Fur blurred (the same stack at full steps is as soft); highlights dim about 8 grey levels by frame 120; alley plain white, like its full-steps clip. No shimmer seen on the still sign. Mystic at 0.25 changes little here.

Limits: an AI read stills and crop sheets; nobody watched the clips in motion. Shimmer in the alley clips is unclear in every row. The verdicts follow a rule written before any clip was rendered. In the ErosMax rows with HyperFlow, where the adapter moves the time embedding the model's answer is partly base H3's, because no file holds ErosMax's.

If you later want ErosMax with LightX2V in serving, the exact route is to merge the adapter's 312 targets into the pruned ErosMax file and keep its table. We have not built that.

Table: /home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt. Page: /home/smarton/fasth3/private/lightx2v-10eros/pages/index.html. Clips: /home/smarton/fasth3/private/lightx2v-10eros/clips/.

[Authored by AI]
END
