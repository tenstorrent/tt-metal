# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Texts of 2K-4K tokens for score.py --texts: conversations of several turns, joined from the short generated texts
(texts_short.json), and the long golden text. Writes work/ref/texts_mid.json.
"""

import json

import goldens
import model as ref
from score import WORK
from transformers import AutoTokenizer

CHAINS = {
    "chain_a": [
        "reason_nmr",
        "reason_spin",
        "code_lru",
        "reason_genetics",
        "cal_code",
        "reason_orbit",
        "code_cpp",
        "cal_reason",
    ],
    "chain_b": [
        "cal_reason_b",
        "code_cpp_b",
        "reason_orbit_b",
        "cal_code_b",
        "reason_genetics_b",
        "code_lru_b",
        "reason_spin_b",
        "reason_nmr_b",
    ],
    "chain_agent": ["agent_jinja", "agent_requests", "cal_agent"],
}
EOT = 200008


def main():
    short = {t["name"]: t for t in json.loads((WORK / "texts_short.json").read_text())}
    out = []
    for name, parts in CHAINS.items():
        ids, kinds = [], []
        for p in parts:
            i, k = short[p]["ids"], short[p]["kinds"]
            a = 0 if not ids else k.index(1)  # the system prompt once
            end = [] if i[-1] == EOT else [EOT]
            ids += i[a:] + end
            kinds += k[a:] + [2] * len(end)
        out.append(
            dict(
                name=name, kind="agentic" if "agent" in name else "reasoning, code", split="score", ids=ids, kinds=kinds
            )
        )
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    ids = goldens.texts(tok)["long"]
    s = tok("<|start|>user", add_special_tokens=False).input_ids
    u = next(j for j in range(len(ids)) if ids[j : j + len(s)] == s)
    out.append(
        dict(
            name="golden_long",
            kind="code in the user's message",
            split="score",
            ids=ids,
            kinds=[0] * u + [1] * (len(ids) - u),
        )
    )
    (WORK / "texts_mid.json").write_text(json.dumps(out))
    print([(t["name"], len(t["ids"])) for t in out])


if __name__ == "__main__":
    main()
