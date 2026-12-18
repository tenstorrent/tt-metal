#!/usr/bin/env python
"""Build the golden texts (token ids + role/scoreable maps) in reference/texts/*.json.

Short texts: reasoning, code, agentic (chat template of google/gemma-4-12B-it).
Long text:   `python make_texts.py long` -> texts/long32k.json (a ~33.4K-token chat built from files of this checkout).

Scoring convention: position p (input index) predicts token p+1.  scoreable_positions = [p : token p+1 is
system/user/model-written].  Tool output tokens (between <|tool_response> exclusive and <tool_response|> inclusive)
are not scoreable; the <|tool_response> token itself is (the model emits it to end its tool call).
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXTS = HERE / "texts"
REPO_ROOT = HERE.parents[3]

REASONING = [
    {
        "role": "user",
        "content": "How much heat is needed to turn 250 g of ice at -10 °C into steam at 100 °C at atmospheric pressure? Use c_ice = 2.09 J/(g·K), c_water = 4.18 J/(g·K), L_fusion = 334 J/g and L_vaporization = 2260 J/g, and tell me which step dominates.",
    },
    {
        "role": "assistant",
        "content": """The heat has to be supplied in four separate stages, because each phase change happens at constant temperature and the warming stages happen within a single phase.

**Step 1: warm the ice from -10 °C to 0 °C**
Q1 = m c_ice ΔT = 250 g × 2.09 J/(g·K) × 10 K = 5,225 J

**Step 2: melt the ice at 0 °C**
Q2 = m L_fusion = 250 g × 334 J/g = 83,500 J

**Step 3: warm the water from 0 °C to 100 °C**
Q3 = m c_water ΔT = 250 g × 4.18 J/(g·K) × 100 K = 104,500 J

**Step 4: vaporize the water at 100 °C**
Q4 = m L_vaporization = 250 g × 2260 J/g = 565,000 J

**Total**
Q = Q1 + Q2 + Q3 + Q4 = 5,225 + 83,500 + 104,500 + 565,000 = 758,225 J, or about 758 kJ.

**Which step dominates?** Vaporization: 565,000 / 758,225 ≈ 74.5 % of the total. That is expected. Melting only has to loosen the bonds between molecules enough to let them slide past each other, while boiling has to separate them completely against the attractive forces, so the latent heat of vaporization is almost seven times the latent heat of fusion. Warming the ice by ten degrees is almost negligible (under 1 %), because the specific heat of ice is small and the temperature rise is small.

A quick sanity check: if you used the same 758 kJ in a 1 kW kettle element with no losses, it would take about 12.6 minutes, which matches the everyday experience that boiling a pot dry takes much longer than bringing it to the boil.""",
    },
]

CODE = [
    {
        "role": "user",
        "content": "Write a Python function that merges overlapping intervals. Input is a list of [start, end] pairs in any order; output is the minimal list of disjoint intervals sorted by start. Touching intervals like [1, 2] and [2, 3] should be merged. Then explain the complexity.",
    },
    {
        "role": "assistant",
        "content": '''```python
from typing import Iterable


def merge_intervals(intervals: Iterable[Iterable[int]]) -> list[list[int]]:
    """Merge overlapping or touching [start, end] intervals.

    >>> merge_intervals([[8, 10], [1, 3], [2, 6], [15, 18], [6, 7]])
    [[1, 7], [8, 10], [15, 18]]
    """
    ordered = sorted((list(iv) for iv in intervals), key=lambda iv: iv[0])
    merged: list[list[int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            # overlaps (or touches) the previous interval: extend it
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

**How it works.** After sorting by start, every interval either begins inside the interval we are currently building (`start <= merged[-1][1]`) or strictly after it. In the first case the two overlap, so we only need to extend the end, taking the maximum because the new interval may be fully contained in the old one, as with `[1, 10]` and `[2, 3]`. In the second case nothing later can overlap the previous interval either, since all later starts are at least as large, so the previous interval is final and we start a new one. Using `<=` rather than `<` is what makes `[1, 2]` and `[2, 3]` merge into `[1, 3]`.

**Complexity.** Sorting dominates: O(n log n) time. The scan is a single O(n) pass. The output and the copied input need O(n) extra space; the copy (`list(iv)`) is deliberate so that the caller's lists are never mutated when we extend an end.

**Edge cases.** An empty input returns `[]`. A single interval is returned unchanged. If you cannot guarantee `start <= end` for every input pair, normalize it first with `start, end = min(a, b), max(a, b)`.''',
    },
]

AGENTIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the shipping status of a customer order by its order id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order id, for example A-10492"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Cancel an order that has not shipped yet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order id"},
                    "reason": {"type": "string", "description": "Why the customer is cancelling"},
                },
                "required": ["order_id"],
            },
        },
    },
]
AGENTIC = [
    {
        "role": "system",
        "content": "You are the support assistant for Meridian Outfitters, an online camping-gear shop. Be concise and friendly. Only call a tool when you need information you do not already have. Never cancel an order unless the customer explicitly asks for it, and never reveal internal notes to the customer.",
    },
    {
        "role": "user",
        "content": "Hi, I ordered a tent last week, order A-10492. Can you tell me where it is? I'm leaving for a trip on Friday.",
    },
    {
        "role": "assistant",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_order_status", "arguments": {"order_id": "A-10492"}}}
        ],
    },
    {
        "role": "tool",
        "name": "get_order_status",
        "content": json.dumps(
            {
                "order_id": "A-10492",
                "status": "in_transit",
                "carrier": "NorthPost",
                "last_scan": "2026-12-16T21:40:00Z at Reno, NV hub",
                "estimated_delivery": "2026-12-18",
                "internal_note": "label reprinted once",
            }
        ),
    },
    {
        "role": "assistant",
        "content": "Good news: your tent (order A-10492) is in transit with NorthPost. The last scan was at the Reno, NV hub on the evening of December 16, and the estimated delivery date is tomorrow, December 18. That leaves you a comfortable margin before Friday. If it has not arrived by Thursday evening, message me again and I will help you sort out an alternative before your trip.",
    },
]


def role_spans(s):
    """Char spans [(start, end, label)] over the rendered chat string; first match wins."""
    spans = []
    turns = list(re.finditer(r"<\|turn>(system|user|model)\n", s))
    for k, m in enumerate(turns):
        end = turns[k + 1].start() if k + 1 < len(turns) else len(s)
        role, body_start = m.group(1), m.end()
        spans.append((m.start(), body_start, "header"))
        if role != "model":
            spans.append((body_start, end, role))
            continue
        cur = body_start
        for tr in re.finditer(r"<\|tool_response>(.*?)<tool_response\|>", s[body_start:end], flags=re.S):
            a = body_start + tr.start() + len("<|tool_response>")  # the opener token itself is model-written
            spans.append((cur, a, "model"))
            spans.append((a, body_start + tr.end(), "tool_output"))
            cur = body_start + tr.end()
        spans.append((cur, end, "model"))
    return spans


def save_text(out):
    from fp32_ref import compact_text

    d = compact_text(out)
    if d["n_tokens"] > 5000:
        d["rendered_text"] = None  # recoverable: tokenizer.apply_chat_template(messages, tools)
    json.dump(d, open(TEXTS / f"{d['name']}.json", "w"), separators=(",", ":"))


def build(name, messages, tools=None, source_note=""):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/gemma-4-12B-it", revision="43c9d014b231474fa7212dbb48a762566c2b255d")
    kw = {"tools": tools} if tools else {}
    s = tok.apply_chat_template(messages, tokenize=False, **kw)
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    ref_ids = tok.apply_chat_template(messages, tokenize=True, **kw)
    if hasattr(ref_ids, "input_ids") or isinstance(ref_ids, dict):
        ref_ids = ref_ids["input_ids"]
    assert list(ref_ids) == list(ids), "tokenization of rendered chat differs from apply_chat_template(tokenize=True)"
    spans = role_spans(s)
    labels = []
    for a, b in enc["offset_mapping"]:
        lab = "special"
        for x, y, l in spans:
            if x <= a < y:
                lab = l
                break
        labels.append(lab)
    # token 0 is <bos>; header tokens (<|turn>role\n) are written by the template, the model never has to
    # produce the role word of a user/system turn, but it does produce '<|turn>model\n' only as part of the prompt.
    scoreable_tok = [l in ("system", "user", "model") for l in labels]
    # a turn-closing <turn|> + "\n" belongs to the span of its turn (spans extend to the next turn start)
    scoreable_positions = [p for p in range(len(ids) - 1) if scoreable_tok[p + 1]]
    out = {
        "name": name,
        "source_note": source_note,
        "model": "google/gemma-4-12B-it",
        "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "messages": messages,
        "tools": tools,
        "rendered_text": s,
        "ids": ids,
        "token_labels": labels,
        "n_tokens": len(ids),
        "scoreable_positions": scoreable_positions,
        "convention": "position p = input index p, predicting token p+1; scoreable iff token p+1 is system/user/model-written (not tool output, not a template header or bos)",
    }
    TEXTS.mkdir(exist_ok=True)
    save_text(out)
    from collections import Counter

    print(name, len(ids), "tokens", dict(Counter(labels)), "scoreable positions", len(scoreable_positions))
    return out


def make_window(n=1536):
    """texts/window1536.json: first n tokens of long32k (> sliding window 1024) for per-layer goldens that exercise the window mask."""
    from fp32_ref import load_text

    t = load_text("long32k")
    w = {
        "name": f"window{n}",
        "source_note": f"first {n} tokens of long32k (source code paste); longer than the 1024 sliding window",
        "model": t["model"],
        "revision": t["revision"],
        "ids": t["ids"][:n],
        "token_labels": t["token_labels"][:n],
        "n_tokens": n,
        "scoreable_positions": [p for p in t["scoreable_positions"] if p < n - 1],
        "rendered_text": None,
        "messages": None,
        "tools": None,
        "convention": t["convention"],
    }
    save_text(w)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "short"
    if which == "short":
        build("reasoning", REASONING, source_note="physics worked example written for this bring-up")
        build("code", CODE, source_note="interval merge function written for this bring-up")
        build(
            "agentic",
            AGENTIC,
            tools=AGENTIC_TOOLS,
            source_note="support-agent tool-call dialogue written for this bring-up",
        )
    else:
        from make_long import build_long

        build_long(build)
        make_window()
