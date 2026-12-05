# t1340: ErosMax sign-text wobble, the pulse at latent-frame starts: latents or VAE decode

Clip: hedgehog ex4 start picture, seed 44, 10 s, 1344x768, ErosMax v1t, one pass 6 Euler (and two passes 8+3 LCM,
one pass 4 Euler for the latent read). One seed, one scene. CPU only, no device job, no tree change (no_push).

## Files

- Rule, written before any clip was opened, never rewritten:
  `/home/smarton/fasth3/private/erosmax-wobble-pulse/RULE-PULSE.txt`
  (sha256 587f2c81a61aa0dce596ac7b6ee082f4923a588c0012f998527b3facba94621d; written 06:54 PST 12-05, its header
  says 07:10 PST).
- Extra test outside the rule, its plan written before it ran: `EXTRA-ENC-STILL.txt` in the same folder
  (sha256 3320828a2aa9a211329c3ffafa36f3d0d8006db616c43ab43b02ddb7372336ac).
- `pulse1340.py latent` -> `latent-change.json` (same folder). `pulse1340.py decode STAGE` -> the test clips under
  `/home/smarton/fasth3/data/t1340/` (ledger entry 7389 on blx04, expires 2026-12-12).
- `chain1340.sh`: stages check, still, own-text, ramp-text, ramp-leaves, own-leaves, each followed by the
  wobble1320.py read into `rows-STAGE.json` in the private folder. A text-only stage has zeros on the leaves
  window and the other way round: ignore that window's row.
- `encstill1340.py` + `extra1340.sh`: the extra test (a still 256x256 crop, encode then decode).
- `devread1340.sh`: wobble read of the device's own lossless decode cut to frames 0..118 (`rows-device-own.json`).

## Step 1, latents (done 07:00 PST)

Mean |z[j] - z[j-1]| over the 24 channels at latent-frame starts (j mod 5 in 2, 3, 4), normalized units
(latent RMS on the text cells about 1.20):

| arm | text cells | other still cells | leaves | Q text/others |
| --- | --- | --- | --- | --- |
| one pass 6 Euler | 0.2357 | 0.1845 | 0.2132 | 1.28 |
| two passes 8+3 LCM | 0.2334 | 0.1886 | 0.2182 | 1.24 |
| one pass 4 Euler | 0.2324 | 0.1988 | 0.2158 | 1.17 |

Q is under the rule's 1.5 on every arm. The step depends on the place in the VAE's 5-latent chunk the same way
on every arm and on text, other still cells and leaves (one pass 6, text: into j mod 5 = 0: 0.413, 1: 0.367,
2: 0.299, 3: 0.217, 4: 0.191). A straight line from latent 6 to 36 would need 0.004 a step: 1.4% of the real step.
So the latents of still cells are far from still, and their step looks like the VAE code's own structure.

## Step 2, decodes (running)

Detached at 07:00 PST: `chain1340` (log and rc in `tt-project/state/runs/4845/`). The decode takes only the tiles
that hold the two windows (text: tile rows 1-2, cols 5-6; leaves: rows 1-2, cols 0-1); a stand-in-decoder test
showed picked tiles equal the full stitch on both windows (max diff 0). The cores 16-23 are shared with other
tasks' jobs, so a tile takes minutes.

## Next step

Read `rows-own-text.json`, `rows-still.json`, `rows-ramp-text.json` (text row: L_latent, plain), apply the rule
(P = L_latent - plain, S = P(test)/P(OWN), S_vae, Q = 1.28), write `ANSWER.txt` in the private folder, read
`enc-still-text.json` beside it, then the hand-off. The chain is resumable: relaunch
`ttp detach --step none --cores 4 --mem-gb 40 --resumable chain1340 -- bash tt-project/t1340/chain1340.sh`.

## Sulphur

Note 91b12970d2f94f6b sent 07:04 PST: the parts sum of task 1320 (x264 encode 0.120, sharpen 0.022 of the 0.329)
and the tables' folder, as data for its export work.
