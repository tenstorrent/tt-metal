# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A text of 1,048,576 tokens for tests/test_long.py: one user turn of this repository's own documents and sources (no model folder, nothing of an eval),
and for every fork a question behind it with the assistant's header.  python ref/long_text.py -> <work>/own/long1m.npz: body [1048576], forks, tails [forks, 128]
A fork at P is body[:P] and its tail: 128 tokens, the first of them still the body's."""
import subprocess

import numpy as np

import own_texts
import texts

FORKS, TAIL, TOTAL = (32768, 131072, 262144, 524288, (1 << 20) - 768), 128, 1 << 20
ASK = ("[The files end here.]\n\nTake the last file above that you can read in full. Explain in detail, in at least 1500 words, what it is for, how its parts work together, "
       "and which two mistakes a reader could make with it. Quote the lines that you mean.")  # fmt: skip


def main():
    tok = own_texts.Tok()
    names = subprocess.run(["git", "-C", texts.REPO, "ls-tree", "-r", "--name-only", texts.BASE, "tech_reports", "docs", "tt_metal", "ttnn", "tests/tt_metal"],
                           capture_output=True, text=True, check=True).stdout.splitlines()  # fmt: skip
    names = [n for n in names if n.endswith((".md", ".rst", ".hpp", ".h", ".cpp", ".py")) and "third_party" not in n]
    head, end = tok.text([{"role": "user", "content": "Read these files.\n\nBODY\n\n" + ASK}], None, True).split("BODY")
    ids, used = tok.enc(head), 0
    for f in np.random.default_rng(20261227).permutation(names):
        t = texts.repo_file(str(f))
        if t and 1500 < len(t) < 60000:
            ids += tok.enc(f"=== {f}\n{t.rstrip()}\n\n")
            used += 1
            if len(ids) >= TOTAL:
                break
    assert len(ids) >= TOTAL, f"only {len(ids)} tokens of {used} files"
    body, q = np.array(ids[:TOTAL], np.int32), tok.enc(end)
    tails = np.stack([np.concatenate([body[P : P + TAIL - len(q)], q]) for P in FORKS]).astype(np.int32)
    np.savez(f"{own_texts.OUT}/long1m.npz", body=body, forks=np.array(FORKS), tails=tails)
    print(f"{used} files of {len(names)}, question {len(q)} tokens, tail ends {tok.dec(tails[0][-12:].tolist())!r}")


if __name__ == "__main__":
    main()
