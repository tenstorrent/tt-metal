# R5 CPU rig (task 1917): forward 1 of the ErosMax small pass with the authors' code

Written 12-15, code only. Nothing was run: `py_compile` and `bash -n` pass, plus one header-only key check.

Files: `ref1917e.py` (copy of ref1917.py), `cpu1917e.sh` (copy of cpu1917.sh, `REQ=eros`),
`scratch/keycheck1917e.py` (stdlib only). ref1917.py and cpu1917.sh are untouched.

## Verified by reading

`D` = `/home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/diffusers`.

- Time path, `D/models/transformers/transformer_minimax_h3.py`:
  - `:641` `temb = self.time_proj(timestep)` (256-wide sinusoid, `:515-518`), `:642` `temb = self.time_embedder(...)`.
  - `temb` goes only to the 50 blocks' `adaln_proj` (`:355`, `:650-653`) and to `norm_out` (`:658`).
  - Both AdaLN modules call `self.linear(silu(temb).to(dtype of the linear))` (`:129`, `:152`).
  - `timestep` is the list of distinct values, unscaled, in [0, 1] (`:586-587`); `t = 1 - sigma`, 1 = clean
    (`D/schedulers/scheduling_minimax_h3.py:21-23`, `:167`). Keyframe rows are held at 0.999
    (`D/modular_pipelines/minimax_h3/before_denoise.py:1228-1243`), so forward 1 gets `[0.0, 0.999]`.
- The plan's draft (`v1t1917e.py`) is wrong here: it replaces `time_embedder` alone and expects the raw timestep,
  but `time_embedder` is fed the sinusoid. ref1917e.py replaces both: `time_proj` -> `RawTime` (passes t on),
  `time_embedder` -> `CurveTime` (the tree's `adaln_curve_embedding` on `adaln_t_table`, scale 1).
- SiLU: a pruned file wants none (converter docstring, `convert_comfy_minimax_h3.py:10-15` at c1386094baad). Each new
  AdaLN linear (`CurveLinear`) checks that its input equals `silu(curve)` of this forward, then applies itself to the
  curve. No line of the authors' forward is edited. A mismatch raises; it cannot pass silently.
- bfloat16 twin: AdaLN linears and table are float32 and computed in float32; the result is cast to bfloat16 for the
  block stack. The draft missed this cast. The tree does the same (`transformer_block_minimax_h3.py:297-308`,
  `transformer_minimax_h3.py:191-192` at c1386094baad). `get_parameter_dtype` reads a float32 buffer as float32
  (`D/models/modeling_utils.py:166-201`).
- Text-only prompt is supported, default `--prompt-pictures 0`: the authors' t2va text step
  (`D/modular_pipelines/minimax_h3/encoders.py:139-208`) replaces their fl2va one (`:211-312`); both write
  `prompt_embeds` and `text_token_tags`, and the layout takes any tags (`before_denoise.py:268-372`). The run stage
  refuses a text state whose tags do not fit the switch.
- Pictures: any size. The authors' `MiniMaxH3ResizeStep` (`before_encoder.py:138-158`) does a PIL LANCZOS resize to
  896x512 (same aspect, so no crop). The plan wanted pre-shrunk pictures; the rig takes the 1344x768 ones.
  896x512 at 243 frames passes the layout step's limits (`before_denoise.py:374-452`).
- Load: header pre-check, then one tensor at a time through `convert_comfy_state_dict` into the model's own storage;
  every model tensor must be filled. Stops unless unexpected is empty, missing is only `time_embedder.*`, shapes fit.

## Key check (header only, no tensor read)

`tt-project/harness/bin/fasth3-cpu python3 -I tt-project/t1917/scratch/keycheck1917e.py`, on
`/home/sulphur/models/v1/v1t.safetensors` against `/home/smarton/models/minimax-h3/transformer`:

- v1t: 534 tensors, 40,222,982,712 bytes by its header, all BF16 (table `[1025, 8]` and AdaLN linears too).
- After the tree's rename: 634 names. Matched 634, unexpected 0, missing 4 (`time_embedder.linear_1/2.weight/bias`).
- 51 AdaLN linears with 8 inputs against 2688. Shape mismatches other than that: 0.
- No PDD contract in the metadata. Authors' shards: 638 tensors (12 F32, 626 BF16).

## Unknown until a run

- Whether the patched forward runs: the `silu(curve)` check and the dtype flow in the bfloat16 twin. The first
  block of forward 1 tells.
- Whether the fl2va rest takes the text-only state in practice (read says yes).
- Memory and seconds. `NEED_GB` 160 / 140 are estimates: the base transformer is still loaded first (about 129 GB).
- Which dtypes the box's loader gives. The bfloat16 twin casts the whole transformer as R3/R4 did (in and out
  projections bfloat16 too); `record.json` `v1t.dtypes_by_part_without_adaln` says what was held.
- ComfyUI's own source was not read; "no SiLU, float32, linear interpolation" rests on the tree's converter.
- The authors' LANCZOS pictures against the tree's small copies: pixels may differ. Not an issue when the device is
  fed the CPU's x.
- On the box, not checked from here: v1t at `$LANE/models/v1/`, the venv's imports, the staged converter
  (sha256 `f6bb8cc2cb084f24d07a9ee7512f7b577ae55664d92ee62fa905cc3a74ebfc7a`). The launcher checks all three.

## Launch

Stage in `$T/bin`: `ref1917e.py`, `cpu1917e.sh`, `anchor1542.py`, `convert_comfy_minimax_h3.py`
(`git show c1386094baad:models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py`),
`modular_model_index.json`, `SHA256SUMS.h3`. Run detached on the box, as R3/R4 were.

float32:

```
env T=/mnt/raid/smarton/fasth3-d35u02/cpu1917 LANE=/mnt/raid/smarton/fasth3-d35u02 VENV=/mnt/raid/smarton/fasth3-t1792/venv OUT=ref-eros-fl-s42-fp32 CPUS=<cpus> THREADS=24 DTYPE=float32 REQ=eros FRAMES=243 SEED=42 PROMPT=<prompt.txt> FIRST=<first 1344x768> LAST=<last 1344x768> bash /mnt/raid/smarton/fasth3-d35u02/cpu1917/bin/cpu1917e.sh
```

bfloat16 (after the float32 run has written its text state):

```
env T=/mnt/raid/smarton/fasth3-d35u02/cpu1917 LANE=/mnt/raid/smarton/fasth3-d35u02 VENV=/mnt/raid/smarton/fasth3-t1792/venv OUT=ref-eros-fl-s42-bf16 CPUS=<cpus> THREADS=24 DTYPE=bfloat16 REQ=eros FRAMES=243 SEED=42 TEXT_STATE=/mnt/raid/smarton/fasth3-d35u02/cpu1917/ref-eros-fl-s42-fp32/text-state.pt PROMPT=<prompt.txt> FIRST=<first 1344x768> LAST=<last 1344x768> bash /mnt/raid/smarton/fasth3-d35u02/cpu1917/bin/cpu1917e.sh
```

Defaults inside: v1t at `$LANE/models/v1/v1t.safetensors` (size, then sha256 once, stamp `$T/sums/v1t.ok`), text-only
prompt (`PROMPT_PICTURES=0`), shift 12 / 3, 5 sigma points, stop after forward 1, authors' own noise.
Outputs in `$T/$OUT`: `text-state.pt`, `embeds.pt`, `forward00.pt` (x, v, xa, va, timestep), `v1t-keys.json`,
`record.json`.
