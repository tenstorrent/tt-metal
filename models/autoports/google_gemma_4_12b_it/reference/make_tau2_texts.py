#!/usr/bin/env python
"""Golden texts from served tau2 trajectories: the agent's system prompt (tau2 LLMAgent: policy + instruction), the
domain's tools and the recorded conversation (agent messages with their tool calls, user-simulator messages, tool
outputs), rendered with the model's chat template. Scoreable: system, user and model-written tokens (make_texts.py).

  python reference/make_tau2_texts.py --results .../retail/sim/results.json --setup .../retail_setup.json \
      --tasks 77 18 22 68 53 --max-tokens 4096

setup json: {"system": str, "tools": [openai schema]} (dumped with tau2's own registry, see REPORT.md).
Texts are cut to --max-tokens (the decode accuracy test runs at max_seq_len 4096).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_texts  # noqa: E402


def to_chat(sim, system):
    msgs = [{"role": "system", "content": system}]
    for m in sim["messages"]:
        role = m["role"]
        if role == "assistant":
            out = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                out["tool_calls"] = [
                    {"type": "function", "function": {"name": tc["name"], "arguments": tc.get("arguments") or {}}}
                    for tc in m["tool_calls"]
                ]
            msgs.append(out)
        elif role == "user":
            msgs.append({"role": "user", "content": m.get("content") or ""})
        elif role == "tool":
            msgs.append({"role": "tool", "name": m.get("name") or "tool", "content": str(m.get("content") or "")})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--prefix", default="tau2_retail")
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    setup = json.load(open(a.setup))
    sims = {s["task_id"]: s for s in json.load(open(a.results))["simulations"]}
    for t in a.tasks:
        s = sims[t]
        reward = (s.get("reward_info") or {}).get("reward")
        name = f"{a.prefix}_{t}"
        out = make_texts.build(
            name,
            to_chat(s, setup["system"]),
            tools=setup["tools"],
            source_note=f"tau2 {a.results} task {t} reward {reward}",
        )
        if out["n_tokens"] > a.max_tokens:  # cut: keep the first max_tokens tokens
            n = a.max_tokens
            out["ids"] = out["ids"][:n]
            out["token_labels"] = out["token_labels"][:n]
            out["n_tokens"] = n
            out["scoreable_positions"] = [p for p in out["scoreable_positions"] if p < n - 1]
            out["source_note"] += f"; cut to the first {n} tokens"
            make_texts.save_text(out)
        print(name, "reward", reward, "tokens", out["n_tokens"], "scoreable", len(out["scoreable_positions"]))


if __name__ == "__main__":
    main()
