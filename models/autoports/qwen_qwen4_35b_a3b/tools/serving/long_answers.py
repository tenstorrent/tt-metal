"""List eval replies longer than a token threshold (default 65536) with their tail text, so a looping answer shows as a
defect rather than slow progress. Reads <run>/replies.jsonl (gpqa_run / deepswe_run records: completion_tokens and
the full response). Per answer: tokens, finish reason, correct (GPQA), the share of distinct word 8-grams in the last
2000 words (a loop drives it toward 0) and the last --tail characters.
  python long_answers.py <run dir> [--min-tokens 65536] [--tail 800]"""
import argparse
import ast
import json
import re


def parse(v):
    if isinstance(v, (dict, list)) or v is None:
        return v
    try:
        return json.loads(v)
    except Exception:  # noqa: BLE001
        try:
            return ast.literal_eval(v)
        except Exception:  # noqa: BLE001
            return None


def distinct8(text):
    w = text.split()[-2000:]
    g = [tuple(w[i : i + 8]) for i in range(len(w) - 7)]
    return len(set(g)) / len(g) if g else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--min-tokens", type=int, default=65536)
    ap.add_argument("--tail", type=int, default=800)
    a = ap.parse_args()
    n, hits = 0, []
    for line in open(f"{a.run}/replies.jsonl"):
        r = json.loads(line)
        n += 1
        ct = r.get("completion_tokens")
        if ct is None:
            u = parse(r.get("usage")) or {}
            ct = u.get("completion_tokens")
        try:
            ct = int(ct)
        except (TypeError, ValueError):
            continue
        if ct < a.min_tokens:
            continue
        resp = parse(r.get("response")) or {}
        ch = (resp.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        text = (
            (m.get("reasoning") or m.get("reasoning_content") or "") + "\n--- content ---\n" + (m.get("content") or "")
        )
        hits.append((ct, r, ch.get("finish_reason") or r.get("finish_reason"), text))
    print(f"[long] {a.run}: {len(hits)} of {n} replies with >= {a.min_tokens} completion tokens")
    for ct, r, fin, text in sorted(hits, key=lambda h: -h[0]):
        tag = r.get("record_id") or r.get("task")
        d8 = distinct8(text)
        verdict = "LOOP?" if d8 < 0.5 else "varied"
        print(
            f"[long] {tag} row {r.get('row', r.get('call'))} tokens {ct} finish {fin} correct {r.get('correct')} "
            f"tail distinct8 {d8:.2f} ({verdict})"
        )
        print("[long] tail >>> " + re.sub(r"\s+", " ", text[-a.tail :]) + " <<<")


if __name__ == "__main__":
    main()
