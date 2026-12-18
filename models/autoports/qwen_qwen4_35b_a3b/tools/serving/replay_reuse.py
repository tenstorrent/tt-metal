"""Replay recorded agent trajectories (mini-swe-agent traj.json) as multi-turn prompts, concurrently, to check the
adapter's prefix reuse (read the server log's restores / restores_xblock / recompute counters), then check that a
resumed prompt equals a cold prefill of it: the last replayed prompt of each trajectory is sent greedily twice, once
normally (cached prefix + GDN snapshot restore) and once with a fresh cache_salt (no vLLM hit: cold prefill), and
the generated tokens and their logprobs are compared. stdlib only.
  python replay_reuse.py --url http://127.0.0.1:PORT --traj a/traj.json b/traj.json [--calls 12] [--gen 48]"""
import argparse
import json
import threading
import time
import urllib.request
import uuid

MODEL = "Qwen/Qwen4-35B-A3B"


def clean(m):
    out = {"role": m["role"], "content": m.get("content")}
    if m["role"] == "assistant":
        if m.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                }
                for c in m["tool_calls"]
            ]
        if m.get("reasoning"):
            out["reasoning"] = m["reasoning"]
    if m["role"] == "tool":
        out["tool_call_id"] = m["tool_call_id"]
    return out


def post(url, body):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r), time.time() - t0


def prompts(path, n):
    msgs = [clean(m) for m in json.load(open(path))["messages"]]
    idx = [j for j, m in enumerate(msgs) if m["role"] == "assistant"][:n]
    return [msgs[:j] for j in idx]


def replay(url, name, ps, res):
    for k, p in enumerate(ps):
        r, dt = post(url, dict(model=MODEL, messages=p, max_tokens=1, temperature=0))
        u = r["usage"]
        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(f"[replay] {name} call {k}: prompt {u['prompt_tokens']} cached {c} {dt:.2f} s", flush=True)
        res.append((name, k, u["prompt_tokens"], c or 0, dt))


def greedy(url, p, gen, salt=None):
    body = dict(
        model=MODEL, messages=p, max_tokens=gen, temperature=0, logprobs=True, top_logprobs=1, return_token_ids=True
    )
    if salt:
        body["cache_salt"] = salt
    r, dt = post(url, body)
    ch = r["choices"][0]
    lp = [x["logprob"] for x in (ch.get("logprobs") or {}).get("content") or []]
    c = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    return ch.get("token_ids") or [], lp, c or 0, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--calls", type=int, default=12)
    ap.add_argument("--gen", type=int, default=48)
    a = ap.parse_args()
    sets = {p.split("/")[-2][:24]: prompts(p, a.calls) for p in a.traj}
    res = []
    th = [threading.Thread(target=replay, args=(a.url, n, ps, res)) for n, ps in sets.items()]
    for x in th:
        x.start()
    for x in th:
        x.join()
    pt, ca = sum(r[2] for r in res), sum(r[3] for r in res)
    print(f"[replay] {len(res)} calls: prompt {pt} cached {ca} ({100 * ca / max(pt, 1):.1f}%)", flush=True)
    bad = 0
    for n, ps in sets.items():
        p = ps[-1]
        t_hit, lp_hit, c_hit, d_hit = greedy(a.url, p, a.gen)
        t_cold, lp_cold, c_cold, d_cold = greedy(a.url, p, a.gen, salt=uuid.uuid4().hex)
        same = next((i for i, (x, y) in enumerate(zip(t_hit, t_cold)) if x != y), None)
        k = len(t_hit) if same is None else same
        dlp = max((abs(x - y) for x, y in zip(lp_hit[:k], lp_cold[:k])), default=0.0)
        print(
            f"[replay] {n} resume vs cold: cached {c_hit} vs {c_cold}; {d_hit:.1f} s vs {d_cold:.1f} s; tokens "
            f"{'identical' if same is None and len(t_hit) == len(t_cold) else f'first differ at {same}'} "
            f"({len(t_hit)}/{len(t_cold)}); max |dlogprob| over the common prefix {dlp:.4f}",
            flush=True,
        )
        bad += c_cold != 0 or c_hit == 0
    print(f"[replay] done ({'cache setup OK' if not bad else 'cache setup WRONG: hit/cold not as intended'})")


if __name__ == "__main__":
    main()
