# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Real-text token batches for the precision-lever gates: plain English paragraphs of this repository's docs (no code / tables / links),
tokenized with ``tokenizers`` (tokenizer.json of the snapshot, no AutoTokenizer), 65 tokens each, 32 per batch -> ``tokens_docs<b>.pt``
([32, 65]; the device runs feed the first 64, the next token of every position is the target). ``prompts_docs.json`` (committed next to this
file) holds the paragraphs of the batches 0..7 as they were drawn, so the sets do not drift with the docs.

    python make_doc_tokens.py --out <dir> --batches 8
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT  # noqa: E402

BAD = re.compile(r"[`|<>{}\[\]\\#*_=]|http|\.\./|::|\d{4,}")


def paragraphs():
    files = [
        *REPO.glob("docs/**/*.md"),
        *REPO.glob("docs/**/*.rst"),
        *REPO.glob("*.md"),
        *REPO.glob("tech_reports/**/*.md"),
    ]
    out = set()
    for f in sorted(files):
        for p in re.split(r"\n\s*\n", f.read_text(errors="ignore")):
            p = " ".join(p.split())
            if (
                300 <= len(p) <= 900
                and not BAD.search(p)
                and sum(c.isalpha() or c == " " for c in p) / len(p) > 0.93
                and p[0].isupper()
            ):
                out.add(p)
    out = sorted(out)
    random.Random(1).shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument(
        "--from-json",
        default=str(Path(__file__).with_name("prompts_docs.json")),
        help="use these paragraphs instead of drawing",
    )
    a = ap.parse_args()
    tk = Tokenizer.from_file(str(next(Path(SNAPSHOT).rglob("tokenizer.json"))))
    paras = json.loads(Path(a.from_json).read_text()) if a.from_json and Path(a.from_json).is_file() else paragraphs()
    ids = [tk.encode(p).ids for p in paras]
    ids = [i[:65] for i in ids if len(i) >= 65]
    for b in range(min(a.batches, len(ids) // 32)):
        torch.save(torch.tensor(ids[b * 32 : (b + 1) * 32]), Path(a.out) / f"tokens_docs{b}.pt")
    if not Path(a.from_json).is_file():
        Path(a.from_json).write_text(json.dumps(paras[:256], indent=1))


if __name__ == "__main__":
    main()
