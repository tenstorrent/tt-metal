# t1170: ErosMax low-step file, text scene, forwards 1-4: ComfyUI against ComfyUI under our RoPE frequencies

CPU only. No device job, no broker submit. Nothing is pushed (`no_push`: a CPU run and result-file notes).

## What runs

`tt-project/t1170/run1170.sh` starts `rope1170.py` through `fasth3-cpu` (4 threads, nice 19, cores 16-23), with a
bare environment, `python -I -B`, from `/home/smarton/fasth3/data/t1170/cwd`.

- Model: `/home/sulphur/models/v1/v1t.safetensors` (the low-step ErosMax file), ComfyUI at 89f6f3d5e3c6, fp32, CPU.
- Inputs: ComfyUI's own saved inputs of the text scene (case c4, seed 42, 448x256, 107 frames, LCM/simple, 8
  forwards), `/home/smarton/fasth3/data/t1125/ref/text-c4/` (task #1125's reference run). The driver checks each
  input the sampler hands over against the saved record's hash, and hands ComfyUI's saved output back to the
  sampler, so forwards 2-4 also run on ComfyUI's own inputs.
- Forward 1 runs twice: once with the file's own `rope.inv_freq` (arm `control`: times a forward and shows what the
  driver gives when nothing is changed), once with our computed frequencies (arm `ours`). Forwards 2-4 run once,
  with our frequencies. A recording hook proves which frequencies each forward read.
- The text conditioning is encoded again and checked against the reference's `cond.npy` (`cond.pt` is a pickle and
  is never read).

Stop lines in the driver: under 140 GB available at the start: exit 75, nothing loaded. Control forward x 4 over
3 h: exit 3, `out/estimate.json` has the estimate, nothing more starts. A failed check: exit 2.

## Where things are

- Job: `ttp detach t1170-rope`, started 13:34 PST 12-02 from run 4262.
  Log `tt-project/state/runs/4262/t1170-rope.log`, exit code `tt-project/state/runs/4262/t1170-rope.rc`.
  Probe: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4262/t1170-rope.rc`
- Output: `/home/smarton/fasth3/data/t1170/out/` (machine change #7008, undo `rm -rf /home/smarton/fasth3/data/t1170`):
  `run.log`, `rows.jsonl` (one row per finished forward, fsynced), `estimate.json`, `notes.txt`, `done.json`,
  `<arm>-fwd-<n>.npy` (packed clean estimate), `<arm>-raw-<n>-{video,audio}.npy` (each stream's own velocity),
  `inv-freq-{file,ours}.npy`. A restart of `run1170.sh` keeps finished rows and computes only the missing ones.
- Each finished forward's line also goes out as a `ttp note` from the job.

## A row in rows.jsonl

- `clean_video`, `clean_audio`: the clean estimate against ComfyUI's saved `x0-<n>` (PCC, relative error, scale).
  This is the measure of task #1162's per-forward compare, on the same saved arrays.
- `raw_video`, `raw_audio`: the raw model output (each stream's own velocity, recorded at the model's `_forward`)
  against the one the saved pair (`x-in-<n>`, `x0-<n>`) implies. `raw_audio_carried`: the audio output as the
  model's `forward()` returns it. `raw_*_implied`: both sides implied from their clean estimates.
- `formula_check_*`: the recorded raw output against the one this forward's own clean estimate implies (shows the
  formula that turns a saved pair into a raw output is right; relative error near 1e-7).
- `output_bit_equal_to_saved`, `inv_freq_read`, `seconds`, memory before and after.

## Numbers to set the result beside (task #1162, DIFF.txt lines 376-431)

Clean estimate PCC against ComfyUI, forwards 1-4:
- device, our frequencies (arm x): audio 0.95771 0.98249 0.99113 0.98280; video 0.99403 0.99227 0.99440 0.99285
- device, ComfyUI's frequencies (arm y): audio 0.98676 0.98707 0.98443 0.98561; video 0.99374 0.99043 0.99465 0.99399
- device x against device y: audio 0.9299 0.9865 0.9837 0.9922; video 0.9962 0.9884 0.9952 0.9946

## Result (run 4280, 15:00 PST 12-02): done, nothing left to run

The job ended 14:52 PST 12-02, exit 0, all checks passed (the control forward is bit-equal to ComfyUI's saved output).

Clean estimate PCC, ComfyUI under our RoPE frequencies against ComfyUI's saved `x0-<n>`, forwards 1-4:
- audio 0.99988 0.99990 0.99957 0.99999; video 0.99981 0.99981 0.99990 0.99985
- raw model output: audio 0.99998 0.99997 0.99983 1.00000; video 0.99989 0.99990 0.99995 0.99992
- CPU: 15 min a forward on 4 threads (843 to 954 s), 79 min for the whole job

Reading (the spec's step 2, second branch): the audio rows under 0.99 at forwards 1-4 are not the measure's spread.
ComfyUI's audio moves by 0.4% to 2.9% of its size under the change; the device arms differ by 12% to 39% from each
other and by 13% to 31% from ComfyUI. The difference is on the device side.

`err1170.py` (saved arrays only, seconds) splits the device's gap: like for like (device and ComfyUI both under our
RoPE) audio is 0.95558 0.98339 0.99025 0.98298, so our frequencies are not the cause; 68% to 88% of the gap energy is
common to both device arms at forwards 2-4, at forward 1 the two gaps point partly opposite ways (cosine -0.33); the
mean of the two arms is still under the bar at forwards 1, 2, 4; video shows the same at a lower level (arms differ
9% to 15%, ComfyUI moves 1.4% to 2.0%); the audio gap is spread over values and time, no sign of a position or mask
error. Where in the device's stack the gap arises is not shown.

Written to `/home/smarton/fasth3/private/turbo-sampler/`: `reference/cmp-comfy-our-rope-c4.txt` (the table, from
`table1170.py`), `reference/err-split-c4.txt` (from `err1170.py`), DIFF.txt (block CHECKED BY TASK #1170 at the end of
section TEXT SCENE, EVERY FORWARD ON ComfyUI'S OWN INPUT, and two older sentences marked), CELLS.txt (header, cell 4,
the NOT RUN line), TABLE.txt (last block).

Proposed, not started (a follow-up in the hand-off): block-by-block compare of forward 1, device against ComfyUI,
both streams. ComfyUI side one CPU forward that keeps the hidden rows after every block (15 min + 4 min set-up);
device side one blx04 broker job at 448x256, the four off, 600 s at most, forward 1 untraced with the hidden rows read
back after every block, the same arm twice. The block loop (`transformer_minimax_h3.py`, step 5) has no read-back
point and task #1162's job ran traced, so the driver must wrap each block.

Not checked: where the gap arises; whether two equal device runs give equal output; a second seed; the four on;
sizes above 448x256; Mystic; listening (nobody listened).

How to redo the two tables:
- `python3 -I -B tt-project/t1170/table1170.py /home/smarton/fasth3/data/t1170/out/rows.jsonl`
- from `/home/smarton/fasth3/data/t1170/cwd`: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I -B
  tt-project/t1170/err1170.py /home/smarton/fasth3/data/t1162/out/v1t.rb /home/smarton/fasth3/data/t1125/ref/text-c4
  /home/smarton/fasth3/data/t1170/out` (full paths; bare environment as in `run1170.sh`)

The data folder `/home/smarton/fasth3/data/t1170` (14 MB, machine change #7008) stays: DIFF.txt names its files.
