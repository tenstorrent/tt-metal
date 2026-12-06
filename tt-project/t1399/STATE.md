# t1399 state (Mystic full-file 1.0, as-served rows, CPU only)

- 01:07 PST 12-06: rule written before any as-served number: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/RULE-ASSERVED.txt
  sha256 f4b2ade95d58767aa50ec37eb27ec07623a2647055bf87066d097f3b4b29a93c (never rewrite).
- Serving's steps (ltx-server github/main 66e8fd30cbd0fce883762c743ebe63f7d36e3e73, ltx_server/h3.py; the local HEAD
  53b0d6c of /home/smarton/sulphur/ltx-server is stale, the deployed /home/sulphur/ltx-server is 94af33bf with the same
  export constants): ToneHold (whole clip, lift capped 12, measured over frames 0-16) -> pin frame 0 (4-frame cosine
  fade, unsharp 0.25 undone on the picture) -> ffmpeg -vf hqdn3d=0.0001:0.0001:6:4.5,unsharp=5:5:0.25:5:5:0 ->
  x264 veryfast crf 17 bframes=0 mbtree=0.
- Arms: (i) /home/smarton/fasth3/data/t1386/out/v1nm025lx/v1nm025lx-ex4s-10-f4-2p-s4{2,3,4}.yuv (full-file 1.0, job 175);
  (ii) /home/smarton/fasth3/data/t1380/out/mys/mys-ex4s-10-f8r3l-text-s4{2,3,4}.yuv (served Mystic text-only, job 156).
- Outputs: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/asserved/ (clips/, rows/, crops/, look/, TABLE.txt).
- Next: asserved.py export (6 clips) -> measures (perframe head + whole, first, bgkept) -> table -> look -> verdict -> notes.
- 01:22 PST: 6 as-served clips made (asserved.py export; serving's own code at 66e8fd30c through git show), runs-check equal,
  60 measure outputs (batch.sh measure), TABLE.txt by table.py; raw rows equal the records of tasks 1386 and 1380.
- 01:27 PST: look made (batch.sh look: crops/head-s4X.png, look/f120-s4X.png) and read; LOOK.txt appended to TABLE.txt
  (TABLE.txt = table.py's output + LOOK.txt; a rerun of table.py must append LOOK.txt again).
- VERDICT by RULE-ASSERVED: HOLDS. Caveat: seed 43 at frame 120 misses (2.9 / 3.0 levels darker than text-only as served).
- 01:28 PST: reply to sulphur's note 98c26b059f3a0765 sent as dc8d9b969541a63c (sulphur-note.txt, sulphur-note.sent);
  notes ROWS sulphur-note mystic-fullfile-asserved and ROWS mystic-fullfile-asserved posted.
- Done: nothing left but the hand-off. No device job, no render, nothing written under /home/smarton/sulphur or /home/sulphur.
- 01:34 PST: first pass added (batch.sh pairs -> asserved/pairs.jsonl, 9 rows; section FIRST PASS in LOOK.txt and TABLE.txt):
  recipe against text-only as served 15.1 / 18.3 / 15.2 dB, PCC 0.52 / 0.78 / 0.60 (a miss as a twin check, reported; the arms
  are different weights); each arm as served against its raw export 35.7-40.4 dB, PCC 0.999.
  TABLE.txt sha256 now fca186603dbc84e9900f60f5692d0033c921a94a3fed9065b0ebd21aa323366c (was 41738764bf9e before this section).
