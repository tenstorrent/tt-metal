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

## Next step (the wake after the job ends)

1. Read `out/done.json`, `out/rows.jsonl`, the end of `out/run.log`. Exit 3: hand off with the estimate. Exit 75:
   wait on memory. Exit 2: read the STOP line.
2. Build the per-forward table: `python3 -I -B tt-project/t1170/table1170.py /home/smarton/fasth3/data/t1170/out/rows.jsonl`
   (control row; forwards 1-4 under our frequencies: clean PCC video and audio, raw PCC video and audio, seconds;
   beside the #1162 rows above; tried on made-up rows only). Save it under
   `/home/smarton/fasth3/private/turbo-sampler/reference/`.
3. Read it by the spec's step 2:
   - ComfyUI's audio moves as much as the device arms did (0.93-0.99): the audio rows under the bar are the
     measure's spread. Write that, with the numbers, in DIFF.txt (section TEXT SCENE, EVERY FORWARD ON ComfyUI'S
     OWN INPUT) and CELLS.txt cell 4. The line ends there.
   - ComfyUI's audio stays at 0.99 or more: our audio path differs. Propose (do not start) a block-by-block compare
     of the audio stream at forward 1, device against ComfyUI, with its cost.
4. result.json: `message` holds the full answer (conclusion, table, CPU minutes a forward, paths, what is not
   checked: a second seed, Mystic, listening). Cells comfy-our-rope-f1..f4. `no_push`.
