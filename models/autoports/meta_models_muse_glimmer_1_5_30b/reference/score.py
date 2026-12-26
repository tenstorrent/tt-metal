# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""fp32 reference log-probs for the short texts (gen_texts.py) in the format compare.py reads.

Scored: every position whose next token is written by the model or the user; for ``agent_jinja`` also the system prompt
(with the tool definitions). Tool output is never scored.
"""

import argparse
import json
from pathlib import Path

import model as ref
import torch
from safetensors.torch import save_file

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")


def scored_positions(t):
    ok = {1, 2} | ({0} if t["name"] == "agent_jinja" else set())
    return torch.tensor([p for p in range(len(t["ids"]) - 1) if t["kinds"][p + 1] in ok])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texts", default=str(WORK / "texts_short.json"))
    p.add_argument("--out", default=str(WORK / "short"))
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    texts = [t for t in json.loads(Path(a.texts).read_text()) if t["split"] == "score"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = ref.Weights()
    hs = ref.run_layerwise([t["ids"] for t in texts], W, verbose=True)
    nw, head = W.final_norm(), W.lm_head()
    for t, h in zip(texts, hs):
        pos = scored_positions(t)
        lps, lses = [], []
        for c in pos.split(512):
            l = ref.softcap(ref.raw_logits(h[c], nw, head))
            lse = l.logsumexp(-1)
            lps.append((l - lse[:, None]).half())
            lses.append(lse)
        lp = torch.cat(lps)
        tgt = torch.tensor(t["ids"])[pos + 1]
        nll = -lp.gather(1, tgt[:, None]).float().mean().item()
        save_file(dict(pos=pos.int(), logprobs=lp, lse=torch.cat(lses)), str(out / f"{t['name']}.safetensors"))
        print(
            f"{t['name']}: {len(pos)} scored positions, NLL {nll:.3f}, "
            f"top-1 = text {100 * (lp.argmax(-1) == tgt).float().mean():.1f}%",
            flush=True,
        )
    (out / "texts.json").write_text(json.dumps(texts))


if __name__ == "__main__":
    main()
