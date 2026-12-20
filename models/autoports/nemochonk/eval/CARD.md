# Comparing the QB2 release with published scores

Use the prepared environment in [the model README](../README.md) from the tt-metal repository root. These three optional clients call the production OpenAI-compatible endpoint. Each invocation starts a separate private server and uses one committed model snapshot on all four QB2 chips. No client requires access to other model providers. Keep raw prompts, completions, judge packets, verification artifacts and downloaded datasets in the private working directory.

## Prepare inputs on CPU

Use fresh directories. Read [Atlas](ATLAS.md) and [Terminal-Bench](TERMINAL.md) before preparing the Docker assets. The two agent evaluations share one portable Vibe environment. Terminal preparation builds the images and checks each task against its reference solution and an unchanged submission.

```bash
WORK="$MODEL_DIR/.work"
OMNI="$WORK/omniscience-inputs"
VIBE="$WORK/atlas-inputs"
TERM_BUILD="$WORK/terminal-inputs"
python "$MODEL_DIR/eval/omniscience.py" --data-dir "$OMNI" --out "$WORK/omniscience-preview" --dry-run
python "$MODEL_DIR/eval/atlas.py" --assets "$VIBE" --prepare
bash "$MODEL_DIR/eval/vibe_prepare.sh" "$VIBE" --portable
python "$MODEL_DIR/eval/terminal_prepare.py" --out "$TERM_BUILD"
```

## Run each benchmark

Run sequentially on an idle QB2. These commands start the logged server, check a probe, record the accounting interval and measure the client through shutdown of its workers. For Terminal-Bench on the original host with the exact images in [the pinned inventory](terminal.json), omit the last argument pair. A new image inventory requires matching task digests and both positive and negative controls.

```bash
python "$MODEL_DIR/job.py" --timeout 19800 --stall 1200 serving.card_eval omniscience --assets "$OMNI"
python "$MODEL_DIR/job.py" --timeout 21600 --stall 1200 serving.card_eval atlas --assets "$VIBE" --attempt 1
python "$MODEL_DIR/job.py" --timeout 28800 --stall 4500 serving.card_eval terminal --assets "$VIBE" \
  --dataset "$TERM_BUILD/tasks" --rebuilt-images "$TERM_BUILD/terminal_images.json"
```

For each output directory printed by the supervisor, set JOB to the parent of output.log. Run the CPU checks from the repository root.

```bash
python -m models.autoports.nemochonk.serving.card_metrics "$JOB"
```

This checks the server log against client IDs and token counts. It reports sampling placement, mean request time to first token, mean per-request decode speed and aggregate output rate including queueing, tools, and any in-client verification. Review all flagged calls in context. Atlas grading instructions and Terminal-Bench verification details appear in their respective documents.

## AA-Omniscience v1.1

The [public release](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/tree/1f9cbcec472000b28f9782205f1ef9498b45bd21) contains 300 of the 3,000 questions. The single-message sensitivity run checks the CSV and template digests before use. It sends one request per question, with the published instruction, a blank line and the question as one user message. It uses explicit maximum reasoning, temperature 1, top-p 1 and min-p 0.005. The extended profile admits up to 245,760 tokens. We reserve 512 for the prompt, leaving a cap of 245,248 for reasoning and answer together. Compare with the [creator's output limit](https://docs.mistral.ai/models/mistral-5-nano) of 262,144. Exact private role formatting, retry and runtime options are unknown. The client does not retry or discard failed responses.

Give the grader only the prompt and key in each record of `$JOB/omniscience/judge.jsonl`. Each prompt uses the published grading template with question, target and visible response. Return one JSON line per prompt with its SHA-256 key and one grade. A, B, C and D mean correct, incorrect, partial and unattempted. Set GRADES, JUDGE and EFFORT to the path and model settings actually used.

```bash
python "$MODEL_DIR/eval/omniscience.py" score --out "$JOB/omniscience" \
  --grades "$GRADES" --judge-model "$JUDGE" --judge-effort "$EFFORT"
```

The scorer checks coverage and uniqueness against the original question and answer pairs. Accuracy is A divided by all questions. Non-hallucination is (C + D) divided by (B + C + D). The net index is 100 times (A − B) divided by all questions. The [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) reports 19.7% accuracy and 82.4% non-hallucination. Wilson intervals reflect the selected sample only. Public coverage, possible judge differences and a single trial limit the comparison.

## System role for the paper comparison

Use the instruction from the [public dataset](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) as the system message, following [Appendix A.1](https://arxiv.org/pdf/2511.13029#page=17). The user message contains only the question. The single-message run above remains a sensitivity check. The following client adapter runs in a separate process on the host. It changes the message list and manifest description in a temporary copy of the caller. It leaves the committed server, scoring scripts, validation and original single-message client intact.

```bash
cat > "$WORK/aa-system" <<'PYTHON'
#!/usr/bin/env python
"""Run the paper's answerer system prompt through the independent benchmark client."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

client = Path(sys.argv[1]).resolve()
if client.name != "omniscience.py":
    raise ValueError(client)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for name in ("common.py", "tasks.json", "gpqa.py", "omniscience.py"):
        shutil.copyfile(client.with_name(name), folder / name)
    for name, before, after in (
        ("gpqa.py", '[{"role": "user", "content": case["prompt"]}]',
         '[{"role": "system", "content": case["prompt"].removesuffix("\\n\\n" + case["question"])}, '
         '{"role": "user", "content": case["question"]}]'),
        ("omniscience.py", "Single user message: published instruction + blank line + question",
         "Paper Appendix A.1 system instruction then user question"),
    ):
        path = folder / name
        source = path.read_text()
        if source.count(before) != 1:
            raise ValueError(name)
        path.write_text(source.replace(before, after))
    sys.exit(subprocess.call([sys.executable, "-B", str(folder / client.name), *sys.argv[2:]]))
PYTHON
chmod u+x "$WORK/aa-system"
python "$MODEL_DIR/job.py" --timeout 19800 --stall 1200 serving.card_eval omniscience \
  --assets "$OMNI" --python "$WORK/aa-system"
```

Verify the saved request bodies against the template and original question for every ID. Use the same blind grader and score command as above in the new output directory. The run uses the active Python environment and requires an executable working directory.
