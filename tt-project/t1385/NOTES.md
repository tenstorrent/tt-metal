# Task #1385 notes (final state, 02:45 PST 12-06, run 5048; earlier states are in this file's git history)

## Landed on ltx-rt: everything; the task is finished (tip 4179135b06b9cabac839b0e9d3d9e554b7ff13e2)
- Key `MINIMAX_H3_PROMPT_KEYFRAMES` (0 text alone, 1 frames in the prompt, unset = the table `PROMPT_TEXT_ONLY`):
  3170ed33b25739852fdc01e2ad2d18bf046d89a6.
- ErosMax (v1t) 8 + 3 start picture: 2e9396fa93401a5417cbdcd59b87b8f5cd665f2c, D1
  3c7abf8888f273fa3784d6d89c8d2170dc716d82, N1 ace3f96ccd6042e5bdab165965aacd243c065c8e (1344x768 only, every length).
- Mystic (v1tm025) 8 + 3 start picture at 1344x768: D2 ef206bbfd4a500b25f7a7a35c7465c88fd794a3f.
- ErosMax first+last 3 + 1 at 10 s 1344x768: D3 4357e651603ed59f4ca6ff6b0b06889b5209ca1d.
- K dc555e2584fb717698f22493a200fed5b8f1af75: each table entry carries the sampler its rows were made with (8 + 3 and
  4 + 3 cells LCM, first+last cells Euler); an unset sampler counts as Euler.
- c 0e6792c7c7087868bf5ee03573a7db1dc65f485f: ErosMax first+last one pass of 4 forwards (Euler) at 10 s 1344x768.
- e 4179135b06b9cabac839b0e9d3d9e554b7ff13e2: ErosMax start frame 4 + 3 (LCM) at 10 s 1344x768.
- K, c and e landed together at 02:25 PST 12-06 (land-c.out, evidence/landed-c.txt, push record
  evidence/push-c.marker).

## Evidence of the last landing
- Head test on the landing head: blx04 job 246 (600 s, preemptable), 9 clips, every one equal by crc32 and latent
  sha256 to its expected clip (evidence/head-c2-SPOT.txt): key unset gives the measured text-only clips for
  first+last one pass 4, first+last 3 + 1, start picture 8 + 3 at 10 s and 5 s, start picture 4 + 3; key 1 gives the
  frames-in-prompt clips; 10 s portrait 8 + 3 with the key unset keeps its picture in the prompt.
- CPU: 320 passed (both test files); fail-on-base K 4, c 2, e 1; `ttp checks --target origin/ltx-rt` rc 0; slop clean;
  71 added lines; ponytail pass (ponytail-4179135b06b9.json).
- Notes to sulphur, all read by its daemon: 3ec73887bb21cca3, 71e601b08c1469ed, 78474bc2ae21f1f6 and
  3f5582423dc326b4 (N1), 6d59e4e6a3b46772 and 274a56a379af6fd6 (D3), c30fccd92df80c20 (K), 3d100fa4368a442f (c),
  add35b4336ab4259 (e), and the list of every landed sha as a reply to its note 30225d0c51b1b8e0: 90ce11ec26e43b80
  (notes/sulphur-list.txt).

## Left for others (in the hand-off's followups)
- The table does not read `MINIMAX_H3_LOWRES_SCALE` or `MINIMAX_H3_LOWRES_UPSCALE` (rows were made at 2/3, learned):
  put both in the table's job key; add a CPU test row for a held start-picture request
  (`MINIMAX_H3_FIRST_LATENT_HOLD=1`) under the text-only default; the policy.py:240 comment nit.
- Not measured, so not listed: other lengths of the three 10 s cells; 4, 6, 8 and 15 s of the two 8 + 3 cells are
  listed but not measured (10 s on three seeds, 5 s on one). Portrait 768x1344 missed its line for both 8 + 3 models.
- Data folder /home/smarton/fasth3/data/t1385 (ledger entry 7466, ends 2026-12-12 19:29 PST; undo `rm -rf` of it).
