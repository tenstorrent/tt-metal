### What D, P and S keep per block class

- D: every block call dense. P: the sparse policy as the arm really ran it (section a; Parshwa's recipe as is ran
  sparse on all forwards and all kept blocks). S: NVIDIA's reference schedule only: forwards 1-2 dense, the edge
  blocks dense, every other call sparse with the same router, sink, precision and pooling as P.
- NVIDIA's dense blocks are original ids 0, 1, 48, 49 of 50. Through Flash's kept blocks:
  `fl2va_bf16` (text, first + last; `config.json` drops 6, 21, 22; 47 kept: original 0..5 -> 0..5, 7..20 -> 6..19,
  23..49 -> 20..46) they are kept ids 0, 1, 45, 46. `ref2va_bf16` (references; `config.json` drops 9; 49 kept:
  original 0..8 -> 0..8, 10..49 -> 9..48) they are kept ids 0, 1, 47, 48.

| block class | calls, fl2va 6 forwards | calls, ref2va 6 forwards | D | P | S |
|---|---|---|---|---|---|
| forwards 1-2, edge blocks | 8 | 8 | all 512 key blocks | sparse mask | all 512 |
| forwards 1-2, interior blocks | 86 | 90 | all 512 | sparse mask | all 512 |
| forwards 3-6, edge blocks | 16 | 16 | all 512 | sparse mask | all 512 |
| forwards 3-6, interior blocks | 172 | 180 | all 512 | sparse mask | sparse mask, the same as P's |
| all | 282 | 294 | 282 / 294 dense | 282 / 294 sparse | 110 dense + 172 sparse / 114 dense + 180 sparse |

- With 4 forwards and forwards 1-2 dense (order 5809's arm B): fl2va 188 calls, classes 8 / 86 / 8 / 86, S =
  102 dense + 86 sparse; ref2va 196 calls, classes 8 / 90 / 8 / 90, S = 106 dense + 90 sparse.
- "Sparse mask" on the fixture is the row "a video query block keeps" above; a prefix query block keeps every
  key block in both routes (ours all but the short block 511).
- The fixture is forward 1, original block 0: class 1. There D and S keep all 512 key blocks and only P is
  sparse. No Q and K are saved at a forward 3-6 or at an interior block, so the sparse mask of the one class
  where S is sparse (class 4) is not measured; the device arms A / B / C of order 5809 belong to
  task 1882 and its current-tip clips are reused when they arrive.

### The combined case: first + last pictures with a voice

- Pipeline route, from code at bd5ff4ccf50e: `pipeline_minimax_h3_flash.py:76` `FLASH_SUBFOLDERS = {"t2va":
  "fl2va_bf16", "ref2va": "ref2va_bf16"}`, and `:33-34`: a reference job packs its request with a start and a last
  picture too, with a voice (78025 tokens) or a picture sheet (79700). Task 1870's packet
  (`/home/smarton/fasth3/data/flash-fl-voice-packet/README.md:20-24`) ran its voice arms as task `ref2va` on
  `ref2va_bf16` with dense attention, and its no-voice twins on `fl2va_bf16`. So endpoints + voice is the ref2va
  route with 49 kept blocks, edge blocks kept 0, 1, 47, 48, not the fl2va route.
- Sink: our tree has one sink, the prefix: every row in front of the target video (text, condition, audio;
  its length is computed at `pipeline_minimax_h3.py:5140-5146`, handed on by `_set_sol_attention` at
  `:4525-4560` and used at `sol_prepass.py:145-158`). NVIDIA's t2v / fl2va preset uses the prefix too (the
  default `sink = "prefix"` at `HF/config.py:38`; the preset at `:58` sets no other); its ref2va preset uses
  `text_audio`, the blocks that hold text or audio rows (`HF/config.py:62`, `HF/attention.py:340-348`). So on the ref2va route our sink and NVIDIA's reference sink are
  not the same set of blocks. In arm S the sink stays as P ran it, with router, precision and pooling.
- Task 1581's rows (first + last, no voice, 243 frames, 6 forwards, the edge schedule, missed on 3 of 3 seeds)
  are historical: its sparse tree (2cb1d70adf65) and its dense tree (59c3debd2a7d) differ, so they are neither a
  matched D / P / S on current source nor a statement that the route masks are equal. Not rerendered.

### What is still missing

No fixture exists for these, and this task queued none (ltx-rt-mac decides). A dump that closes them would hold:

1. For first + last + voice (task ref2va, `ref2va_bf16`, 78025 tokens): Q and K after norm and rotary, all heads
   and full rows, at one sparse forward (3 to 6 of 6), at one interior kept block and at the edge blocks (kept
   0, 1, 47, 48).
2. With it the packed layout: row counts of text, condition, audio and video, where the video starts, the sink
   length the pipeline sends to the route, the padded length, and the original-to-kept block ids.
3. The device's own mask words for the same call, so the device kernel's bits can be set beside the CPU golden.
4. The same at a sparse forward and an interior block on the text or first + last route (`fl2va_bf16`, edge
   kept 0, 1, 45, 46).
5. A mask from NVIDIA's own binary needs a CUDA GPU with Triton; none of our hosts has one.
