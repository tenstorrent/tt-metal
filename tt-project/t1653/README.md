# t1653: Flash, would a trace of the Qwen3-VL vision tower or of the text encoder pay? (stop check; nothing built)

Order o569. Two jobs on yyz2-d30u08 (4x8 Blackhole galaxy), tree ltx-rt e6b750851e27, 2026-12-09:
dev1-152911 (10:29 EST, host load 3.4-3.7) and dev1-153533 (10:36 EST, host load 5.2-10.2). No clip was rendered.
The driver (`drive1653.py`) measures each forward in place on the inputs the Flash pipeline built for the hedgehog
request: 5 runs op by op (dispatch seconds, then a device sync), then a captured trace with 5 blocking replays.
A replay's seconds are the device time (plus device-to-device copies of the inputs). Medians of 5:

| part | shape | op by op | trace replay (device time) | a trace saves | capture | output |
|---|---|---|---|---|---|---|
| vision tower | grid [[1,48,84],[1,48,84]], patches [1024, 1536] a chip | 0.0770 s (0.0767 in the first job) | 0.0352 s | 0.042 s | 0.42 s | equal, max diff 0 |
| vision tower, its 54 index uploads a call kept as 2 | same | 0.0638 s | | 0.013 s (part of the 0.042) | | equal |
| text encoder | 256 tokens, all layers | 0.1895 s and 0.1838 s | 0.1752 s both jobs | 0.014 s and 0.009 s | 2.26 s and 1.68 s | equal, max diff 0 |
| text encoder, first + last | 2304 tokens, 4 picture tensors | 0.2425 s (dispatch 0.195 + sync 0.048) | not captured | | | |

Stage `text` in the same jobs (prompt reuse off, device sync inside): text 0.192-0.195 s, first + last 0.370-0.383 s.

Stop rule of the spec: the tower would save under 0.05 s and the encoder under 0.05 s, so nothing was built.

Why a capture of the tower fails on the tree as it is: `encoders/vision.py` uploads `cu_window` (line 588) and
`q_offsets` (line 594) inside every layer's attention, and a capture refuses a write. The driver kept each after
its first upload (`_Uploads`) to capture. The encoder with pictures uploads `text_mask` in `merge_vision`
(`model_qwen3vl.py` line 434): not captured, not part of the stop check.

Beside task 1648 (job parts1-135821): its tower forward 0.081 s and encoder forward 0.189-0.197 s were the whole
op-by-op forwards. Their short sync tails (0.0003 and 0.001 s) do not mean the host is the slow side: the replays
show the device needs 0.035 s of the tower's 0.077 s and 0.175 s of the encoder's 0.184-0.189 s, so a trace
removes only 0.042 s and 0.009-0.014 s. 1648's first + last stage of 0.345 s had no sync inside; with the encoder's
0.048 s sync tail it is the 0.370-0.383 s read here (0.38 s as served).

Rows: `results-dev1-152911.jsonl`, `results-dev1-153533.jsonl` (also /home/smarton/fasth3/data/t1653/out/).
