# Math arena

A web page that sends one math question to four Qwen3-1.7B variants and streams their answers side by
side. It shows what each training stage of the [GSM8K GRPO run](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300)
adds:

| Card | Model | Prompting |
|---|---|---|
| Qwen3-1.7B-Base | [`Qwen/Qwen3-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | calculator tool |
| SFT 40 | [`ichovpanTT/qwen3-1.7b-calc-gsm8k-sft40`](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-sft40) | calculator tool |
| SFT 40 + GRPO 300 | [`ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300`](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300) | calculator tool |
| Qwen3-1.7B | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) | own chat template, no tools, `\boxed{}` answer |

The calculator models get the training system prompt and run a multi-turn loop: every `<tool_call>` is
evaluated on the host and returned as a tool message, until the model writes `<answer>N</answer>`.
Every model samples with the same settings, so the cards differ only by the model. The page has a
temperature slider (0 is greedy) and top-k and top-p boxes; their defaults, in `configs/models.yaml`, are
the card's eval settings for the calculator models (temperature 1.0, top-k 32, top-p 1.0). The page can
also turn Qwen3 thinking off.

The GSM8K and gsm-hard buttons insert a random problem from the card's test sets
([`MU-NLPC/Calc-gsm8k`](https://huggingface.co/datasets/MU-NLPC/Calc-gsm8k) test and
[`reasoning-machines/gsm-hard`](https://huggingface.co/datasets/reasoning-machines/gsm-hard)) and show its
answer. Each answer badge is then green (correct) or red (wrong). For a typed or edited question the badge is grey.

## Hardware configs

Inference uses tt-transformers (`models/ttt_compat`), batch 1 per model.

| Config | Hardware | Placement |
|---|---|---|
| [`configs/p150.yaml`](configs/p150.yaml) | one Blackhole p150 | all four models on one chip; each decode step runs one token per model in turn |
| [`configs/quietbox.yaml`](configs/quietbox.yaml) | Blackhole QuietBox (4x p150) | one process per chip through `TT_VISIBLE_DEVICES`; prefill, decode and host sampling of the four models run in parallel |
| [`configs/quietbox_mesh.yaml`](configs/quietbox_mesh.yaml) | Blackhole QuietBox (4x p150) | one process opens a `[1, 4]` mesh, one model per `[1, 1]` submesh; the decodes run in parallel, the prefills take turns |
| [`configs/loudbox.yaml`](configs/loudbox.yaml) | Blackhole LoudBox (8x p150) | two copies of the four models, one process per chip: chips 0–3 and chips 4–7 each answer one question at the same time |
| [`configs/2x_p150_unconnected.yaml`](configs/2x_p150_unconnected.yaml) | two p150 cards with no ethernet link | one process per card, each seeing only its card through `TT_VISIBLE_DEVICES` (as in [`configurations/split_1_1`](../configurations/split_1_1/rank_bindings.yaml)); two models per card |

A config is a list of `engines`. Each engine is one process with its own mesh: `visible_devices`
(optional, sets `TT_VISIBLE_DEVICES`), `mesh_shape`, `trace_region_size`, and `placement`, which maps
model ids to devices of that mesh. The engines with the same `replica` (default 0) place every model
exactly once and answer one question at a time; more replicas answer more questions at the same time,
and the other questions wait in a queue. Other splits only need a new yaml.

Only `p150.yaml` was run on hardware; the QuietBox, LoudBox and two-card configs were not. `precision`
picks the tt-transformers preset: `accuracy`, `performance`, or `rollout` (the `bf16_attn_bfp8_mlp`
preset the GRPO rollouts use; needs `ttml`).

## Run

From a tt-metal build with its Python env active:

```bash
pip install fastapi uvicorn datasets
cd tt-train/sources/examples/grpo/math_arena
python server.py --config configs/p150.yaml   # or another file in configs/
```

Open `http://<host>:8000` (`ssh -L 8000:localhost:8000 <host>` from a laptop). The first start
downloads the four checkpoints and converts their weights into `~/.cache/math_arena`; later starts
load from there. The page enables the Ask button once all models are loaded and warmed up.

Options: `--port`, `--weight-cache`, `--calc-max-tokens` (default 4096, over all turns; the
card's eval used 1024), `--calc-max-turns` (16), `--chat-max-tokens` (4096). Every model gets the same token budget.

## How it works

- `server.py`: FastAPI. It sends each question to the engines of a free replica and merges their streams.
  Each replica answers one question at a time; the other questions wait, first come first served.
  Closing the page cancels its question.
- `engine.py`: each engine process owns its mesh. Each model is a single-model `Generator` on its device.
  A model's answer is a Python generator that asks for a prefill or one decode step and gets logits
  back, so the tool loop is ordinary code. Each step, the engine issues a traced decode for every active
  model, then reads all logits back and samples on the host. Tool responses are fed through decode one
  token at a time.
- `TT_CACHE_PATH` has no model name in it, so the engine gives each model its own cache directory.
  Otherwise every model loads the first model's converted weights.

## API

- `GET /api/models`: the engine state (`ready` when all models are loaded), the devices, the models, and
  the default `sampling`.
- `GET /api/problem?set=gsm8k|gsm-hard`: a random test problem, `{"set", "index", "question", "answer"}`.
- `POST /api/solve` with `{"question": str, "thinking": bool, "temperature": float, "top_k": int, "top_p": float}`
  (the sampling fields are optional and apply to every model; `"greedy": true` sets temperature 0): Server-Sent Events, one
  `{"model", "kind", "data"}` per line. `kind` is `delta` (new text), `tool` (`{"expression", "result"}`),
  `turn`, `error` or `done` (`{"tokens", "seconds", "tok_per_s", "stop"}`). While the question waits for a
  free replica, `{"kind": "queued", "data": {"position"}}` comes each time its position changes. Then
  `{"kind": "start", "data": {"devices"}}` gives the chip of each model.
