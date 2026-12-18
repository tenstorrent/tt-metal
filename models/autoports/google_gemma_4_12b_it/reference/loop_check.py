"""fp32 check of a served repetition loop: teacher-force the request + the generated reasoning up to just past the
loop onset through the fp32 CPU reference and report, per position around the onset, the fp32 probability of the
token the server produced and the fp32 top-1.  If fp32 gives the served tokens a high probability, the loop is the
model's own behaviour at that sampling setup; if it gives them a tiny one, the served path diverged.

  python reference/loop_check.py --replies .../replies.jsonl --task rectXfsCM1dj4Kv2c --marker "-re-re-re" --out x.pt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp32_ref  # noqa: E402

HF = "/home/ttuser/bringup-gemma4-12b-p150/hf/hub/models--google--gemma-4-12B-it/snapshots/43c9d014b231474fa7212dbb48a762566c2b255d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--marker", default="-re-re-re")
    ap.add_argument("--before", type=int, default=48, help="token positions scored before the onset")
    ap.add_argument("--after", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF)
    rec = next(json.loads(l) for l in open(a.replies) if json.loads(l).get("task_id") == a.task)
    if "messages" in rec["request"]:
        msgs = rec["request"]["messages"]
    else:  # GPQA records keep the row, not the prompt: rebuild it exactly as evals/gpqa.py does
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
        import gpqa

        rows = gpqa.load_rows(gpqa.find_csv(None))
        r = next(x for x in rows if x["id"] == a.task)
        q = gpqa.make_question(r, 20261202)
        assert q["order"] == rec["order"], (q["order"], rec["order"])
        msgs = [{"role": "user", "content": q["prompt"]}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    rs = rec["reasoning"]
    onset = rs.find(a.marker)
    assert onset > 0, "marker not found"
    prefix_txt = prompt + "<|channel>thought\n" + rs[: onset + 400]
    ids = tok(prefix_txt, add_special_tokens=False, return_tensors="pt").input_ids[0]
    n_on = len(tok(prompt + "<|channel>thought\n" + rs[:onset], add_special_tokens=False).input_ids)
    lo, hi = max(0, n_on - a.before), min(len(ids) - 2, n_on + a.after)
    print(f"[loop] {len(ids)} tokens, onset token {n_on}, scoring {lo}..{hi}", flush=True)
    model = fp32_ref.load_model(threads=a.threads)
    res = fp32_ref.score_sequence(model, ids, list(range(lo, hi + 1)), chunk=1024, out_path=a.out, log=print)
    tgt = res["target"]
    for k, p in enumerate(range(lo, hi + 1)):
        print(
            f"pos {p:6d} {'*' if p >= n_on else ' '} served {tok.decode([int(tgt[k])])!r:14s} "
            f"p_fp32 {float(res['target_lp'][k].exp()):.4f}  fp32 top1 {tok.decode([int(res['top1'][k])])!r:14s} "
            f"entropy {float(res['entropy'][k]):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
