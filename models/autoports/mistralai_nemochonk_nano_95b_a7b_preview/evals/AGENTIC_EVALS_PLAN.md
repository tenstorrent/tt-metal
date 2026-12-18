# Agentic evals from the card: Terminal-Bench 4.1 and SWE-Atlas-QnA-AA (scoped, not run)

Card numbers (AA Coding Agent Index v2.1, reasoning effort max, **Mistral Vibe** harness): Terminal-Bench 4.1 **25.8**,
SWE-Atlas-QnA-AA **48.4** (Intelligence Index v5.0.2 lists Terminal-Bench 4.1 at 32.8, a different harness, harness not
named). Compare ours against 25.8 / 48.4 with Vibe. Nothing here was run against a model; Harbor 0.29.0 is installed in
`/home/ttuser/bringup-nemochonk-claude/evalenv-harbor` (separate venv; `bin/harbor`), the tasks/dataset checkout for QnA is in
`/home/ttuser/bringup-nemochonk-claude/evaldata/agentic/swe-atlas`.

## Shared setup (both evals)
- Harness: Mistral Vibe, run by Harbor's built-in `vibe` agent (`harbor/agents/installed/vibe.py`; it installs
  `uv tool install --python 3.12 mistral-vibe` inside each task container, so containers need internet to astral.sh /
  PyPI at setup). Programmatic mode (`vibe --prompt ... --auto-approve`), generic OpenAI-compatible backend
  (`api_style = "openai"`), tool calls through chat-completions `tools`, so our server needs `--enable-auto-tool-choice`
  and the Mistral tool-call parser, usage reported in streamed replies (`stream_options.include_usage`).
- Endpoint reachability from containers: bind the vLLM server (or the logproxy.py in front of it) on 0.0.0.0 and use the host's
  docker-bridge address, `http://172.17.0.1:<port>/v1` (check `ip addr show docker0`); `localhost` inside a task container is the
  container.
- Vibe flags/knobs the harness exposes: `--ak thinking=max` (= reasoning effort max, as the AA runs), `--ak temperature=1.0`
  (Harbor's default is 0.2; the card recommends 1.0), `--ak backend=generic`, `--ak max_turns=N`, `--ak max_tokens=N`,
  `--ae VIBE_API_BASE=...`, `--ae OPENAI_API_KEY=EMPTY`. **Known differences from AA/the card's sampling:** Vibe's config has
  no top_p/min_p knob that Harbor writes, so min_p 0.005 and top_p 1.0 are not applied unless the server's default
  sampling params (vLLM `--generation-config` from the model dir, or a patched default) carry them: set the server-side
  defaults temperature=1.0, top_p=1.0, min_p=0.005 so every client gets the card's sampling. Record this.
- Reply log: put `logproxy.py` between Vibe and the server (or use the server's own response log) so every reply is kept.
- Concurrency is bounded by the KV pool (batch up to 16 users on the device) and docker networks (~31 bridge networks by default:
  keep `-n` <= 16, or enlarge `default-address-pools`, which touches the shared daemon: do not).
- Scoring is pass@1 averaged over repeats (AA: 3 repeats per task for Terminal-Bench). Report the number of tasks and repeats actually run
  and a 95% interval (Wilson over task-level pass counts for a single pass).

## Terminal-Bench 4.1
- Source: Harbor registry dataset `terminal-bench/terminal-bench@4.1.0` (66 tasks, same tasks as 4.0 with fixed verifiers;
  CPU-only variant `terminal-bench/terminal-bench-cpu@4.1.0`, 63 tasks); HF mirror `harborframework/terminal-bench`
  (https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0). Verifier: the task's own tests (no LLM judge). A task
  passes only if all its tests pass.
- Disk/docker: one image per task from Docker Hub (`alexgshaw/<task>:<date>` for earlier releases, 0.1-3 GB each; this host already has ~20
  of them from another user, left alone). Estimated 40-70 GB for the 66, plus runtime containers. Use the CPU-only 63-task set if a task
  needs a GPU (3 tasks do) and say so.
- Per-task limits come from each task's `task.toml` (agent timeouts typically 15-60 min, a few up to 8 h; use `--agent-timeout-multiplier 1`).
- Estimates (assumptions, not measured; replace with the PoC's numbers): ~40-100 model calls per task, ~20-40K output tokens at effort max,
  prompt re-sent each call (about 95% prefix-cache hits), 10-25 min of tool time (builds, tests) in addition to decode.
- PoC command (3 tasks, 1 attempt, 2 concurrent; ~1-2 h at 30 tok/s):

```
cd /home/ttuser/bringup-nemochonk-claude/evaldata/agentic
/home/ttuser/bringup-nemochonk-claude/evalenv-harbor/bin/harbor run \
  -d terminal-bench/terminal-bench@4.1.0 -l 3 -n 2 -k 1 \
  -a vibe -m openai/mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --ak thinking=max --ak temperature=1.0 --ak backend=generic \
  --ae VIBE_BACKEND=generic --ae VIBE_API_BASE=http://172.17.0.1:8000/v1 --ae OPENAI_API_KEY=EMPTY \
  --job-name tb41-poc -o jobs -y
```
  (Harbor strips the leading `openai/` provider prefix and sends `mistralai/NemoChonk-Nano-95B-A7B-Preview` as the model id; the id must equal the
  served model name. Include specific tasks with `-i <name>`; list names with `harbor dataset download terminal-bench/terminal-bench@4.1.0`.)
  Full run: drop `-l 3`, use `-k 3` (AA's three repeats) or `-k 1` if budget is short, `-n 8..16`.
- Wall time at 30 tok/s per user (assumed 30 min per trial = ~20 min decode for 36K tokens + ~10 min tools/verify): 66 trials = 33 user-hours:
  N=8 -> ~4.1 h, N=16 -> ~2.1 h (needs the KV pool for 16 long contexts); with 3 repeats x3.

## SWE-Atlas-QnA-AA
- Source: Scale AI `scaleapi/swe-atlas` (cloned; `data/qa`, 124 read-only codebase Q&A tasks, 11 repos in go/python/c/ts, per-task rubrics
  of ~12 criteria) with Artificial Analysis's regrading, HF dataset `ArtificialAnalysis/SWE-Atlas-QnA-AA` (124 rows: prompt, reference_answer,
  rubric with 127 of 1,306 criteria reworded, docker_image, repository_base_commit). A task is resolved only if every rubric criterion passes.
- Task format (Harbor task dirs): `instruction.md` (question; the agent must write its answer to `/logs/agent/answer.txt` inside
  `<<FINAL_ANSWER>>` tags), `environment/Dockerfile` (`FROM ghcr.io/scaleapi/swe-atlas-v1.1:<task>-<commit>@sha256:...`, repo at `/app`),
  `tests/` (rubrics.json + `evaluate_answer.py` LLM judge), `task.toml` (agent timeout 10,800 s, verifier 3,600 s, 2-16 cpus, 4-16 GB RAM, 20 GB
  storage, network allowlist for package mirrors; agent web tools off).
- **Blocker: the judge.** Grading calls an LLM judge through an OpenAI-compatible endpoint (`JUDGE_BASE_URL`/`JUDGE_API_KEY`/`JUDGE_MODEL`,
  `JUDGE_VOTES`, `JUDGE_REASONING_EFFORT`). Scale uses gpt-6.1-sol (high, 3 votes); AA uses GPT-6 Luna xhigh with 5 votes and its reworded
  rubric. We have no external API key in this setup. Options: (a) the owner supplies a judge endpoint/key (best, comparable); (b) judge with
  our own served model (not comparable; self-judging bias; also occupies the device); (c) skip grading and keep the answers
  (`/logs/agent/answer.txt`) for later grading. Run (c) until a judge is available; record whichever is used with every score.
  Also AA's regraded rubric is in the HF dataset; Scale's repo carries Scale's original rubric (use AA's rubric.json to reproduce 48.4).
- Harness: the repo's configs run Modal and claude-code/codex; to use Vibe locally set `environment.type: docker` and `agents: - name: vibe` in a
  copy of `configs/claude-opus-5-5.yaml` (kwargs `thinking: max`, `temperature: 1.0`, `backend: generic`; `extra_allowed_hosts` is for Modal only).
  Sanity first: `./run.sh configs/oracle.yaml qa -i qa-6905333b74f22949d97ba9cc` should score 1.0 (needs the judge too) and `nop.yaml` 0.
- Disk/docker: 124 images from ghcr.io (11 repos so layers share; estimated 3-8 GB each, ~100-250 GB without dedupe): pull only the PoC tasks first.
  Image pulls need ghcr.io access (public).
- Estimates (assumptions): read-only exploration, ~30-80 calls, 15-30K output tokens, answer 1-3K tokens; ~20 min per task at 30 tok/s.
  124 tasks -> ~41 user-hours: N=8 -> ~5.2 h, N=16 -> ~2.6 h. Judge: 124 x ~12 criteria x votes calls on the judge endpoint.
- PoC command (3 tasks, 2 concurrent, answers only; add `JUDGE_*` in `.env` to grade):

```
cd /home/ttuser/bringup-nemochonk-claude/evaldata/agentic/swe-atlas
cat > configs/nemochonk-vibe-docker.yaml <<'EOF'
n_attempts: 1
n_concurrent_trials: 2
retry: {max_retries: 2, min_wait_sec: 1.0, max_wait_sec: 60.0}
environment: {type: docker}
agents:
  - name: vibe
    model_name: openai/mistralai/NemoChonk-Nano-95B-A7B-Preview
    kwargs: {thinking: max, temperature: 1.0, backend: generic}
    env: {VIBE_BACKEND: generic, VIBE_API_BASE: "http://172.17.0.1:8000/v1", OPENAI_API_KEY: EMPTY}
datasets:
  - path: data/qa
EOF
PATH=/home/ttuser/bringup-nemochonk-claude/evalenv-harbor/bin:$PATH ./run.sh configs/nemochonk-vibe-docker.yaml qa -l 3
```
  (run.sh insists on a judge in `.env`: put a dummy `JUDGE_API_KEY=x JUDGE_BASE_URL=http://127.0.0.1:1` for answers-only PoC; verifier will fail and
  score 0, answers remain in `jobs/<job>/<trial>/agent/`). The exact config keys for agent env/kwargs in Harbor 0.29 job YAML should be
  checked with `harbor run --print-config` before the first run: not verified here.

## Sequence once the model is served and speed/accuracy/GPQA/SWE are in order
1. TB 4.1 PoC (3 tasks) -> measure tokens/trial, wall, tool time, failure classes (infra vs model). 2. QnA PoC (3 tasks, answers only; grade when
a judge exists). 3. Decide full vs partial from the measured hours per trial and the remaining budget; run what fits and report the task count.
