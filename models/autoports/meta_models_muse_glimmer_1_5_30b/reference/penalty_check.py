# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""What a presence penalty should do to a served reply, from fp32 logits (torch only).

For the API suite's test_penalties[presence_penalty-1.2-repeat_trap]: scores the logged baseline reply teacher-forced and
gives, per position, the chance that a draw at the test's temperature leaves the baseline text, with and without the
penalty. 1 - prod(1 - p) over the reply is the chance that a correct implementation changes one seed's output.
``python penalty_check.py REPLY_LOG [PENALTY] [TEMPERATURE]``
"""

import glob
import json
import sys
from pathlib import Path

import model as ref
import torch
from transformers import AutoTokenizer

log, pen, temp = (
    sys.argv[1],
    float((sys.argv + ["1.2"])[2]),
    float((sys.argv + [0, "0.1"])[-1] if len(sys.argv) < 4 else sys.argv[3]),
)
torch.set_num_threads(6)
rows = [json.loads(line) for line in open(log)]
row = [r for r in rows if "chat" in r["path"] and r["request"].get("prompt_chars") == 63 and r["request"].get("temperature") == 0.1
       and not any("penalty" in k for k in r["request"]) and r["response"]][-1]  # fmt: skip
text = row["response"]["choices"][0]["message"]["content"]
tok = AutoTokenizer.from_pretrained(
    sorted(glob.glob(f"{ref.HF_HOME}/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0]
)
template = (Path(__file__).parents[1] / "serve/chat_template.jinja").read_text()
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a very repetitive story."}], chat_template=template, tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)  # fmt: skip
p = tok(prompt, add_special_tokens=False).input_ids
o = tok(text, add_special_tokens=False).input_ids
u = row["response"]["usage"]
print(
    f"prompt {len(p)} tokens (served {u['prompt_tokens']}), reply {len(o)} (served {u['completion_tokens']})",
    flush=True,
)
W = ref.Weights()
h = ref.run_layerwise([p + o[:-1]], W)[0][len(p) - 1 :]
logits = ref.softcap(ref.raw_logits(h, W.final_norm(), W.lm_head()))
seen = torch.zeros(logits.shape[1])
out = []
for i, t in enumerate(o):
    plain, pend = logits[i], logits[i] - pen * seen
    leave = [1 - torch.softmax(x / temp, 0)[t].item() for x in (plain, pend)]
    other = pend.clone()
    other[t] = -1e9
    out.append(
        (leave[1], leave[0], i, (pend[t] - other.max()).item(), tok.decode([t]), tok.decode([other.argmax().item()]))
    )
    seen[t] = 1
for name, k in (("without", 1), ("with", 0)):
    keep = 1.0
    for r in out:
        keep *= 1 - r[k]
    print(f"chance that a draw leaves the baseline text, {name} the penalty: {1 - keep:.3f}")
print("most likely places (chance with, without, position, margin in logits after the penalty, token, runner-up):")
for r in sorted(out, reverse=True)[:8]:
    print("  ", tuple(round(x, 4) if isinstance(x, float) else x for x in r))
