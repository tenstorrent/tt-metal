"""Agent-like prefix reuse check (stdlib client): S concurrent sessions share a ~1.5K-token system prompt; each runs
T turns, every turn resending the whole history (previous prompt + the model's reply + a new user message), like an
agent harness. Prints per turn prompt / cached tokens and TTFT. Read the server log for the adapter's
restores / recompute / block_mismatch counters (and QWEN4_SNAP_DEBUG=1 lines).
  python prefix_reuse_check.py --url http://127.0.0.1:PORT [--sessions 2] [--turns 4]"""
import argparse
import json
import threading
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B"
SYSTEM = "You are a careful software engineering assistant working in a repository. " + " ".join(
    f"Rule {i}: keep answers short, cite file names, and never invent APIs that you have not seen in the code."
    for i in range(60)
)


def chat(url, msgs, max_tokens):
    body = dict(
        model=MODEL,
        messages=msgs,
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0, t1, text, usage = time.time(), None, [], None
    with urllib.request.urlopen(req, timeout=1200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning") or "")
                if piece and t1 is None:
                    t1 = time.time()
                text.append(d.get("content") or "")
    return "".join(text) or "(no content)", usage, (t1 or time.time()) - t0


def session(url, k, turns, out):
    msgs = [{"role": "system", "content": SYSTEM}]
    for t in range(turns):
        msgs.append(
            {
                "role": "user",
                "content": f"Session {k}, step {t}: name one more Python module from the standard "
                f"library that is useful for {['parsing', 'testing', 'networking', 'files', 'math'][t % 5]} "
                f"and say why in two sentences. " + "Context line. " * (200 * (t + 1)),
            }
        )
        reply, u, ttft = chat(url, msgs, 64)
        cached = ((u or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        print(
            f"[reuse] session {k} turn {t}: prompt {u and u['prompt_tokens']} cached {cached} TTFT {ttft:.3f} s",
            flush=True,
        )
        out.append((k, t, u and u["prompt_tokens"], cached, ttft))
        msgs.append({"role": "assistant", "content": reply})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--turns", type=int, default=4)
    a = ap.parse_args()
    out = []
    th = [threading.Thread(target=session, args=(a.url, k, a.turns, out)) for k in range(a.sessions)]
    for x in th:
        x.start()
        time.sleep(0.5)
    for x in th:
        x.join()
    print(f"[reuse] done: {len(out)} turns")


if __name__ == "__main__":
    main()
