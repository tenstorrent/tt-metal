# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Text-level gate of a precision lever: the DEVICE final hidden of a baseline run vs a lever run on the same real-text tokens (teacher
forced), both through the device LM head (bfp8). CPU only.

Per scored position (pos >= ``--first``): paired NLL difference lever - baseline of the true next token (mean and a 95 % CI from a
bootstrap over the (batch, user) clusters), KL(lever || baseline) and the reverse, top-1 agreement, top-5 overlap, and each side's
top-1 / top-5 accuracy and NLL. ``--pairs`` is a JSON list of batches, each ``{"base": [segment files], "lever": [segment files]}``
(``run_acc_device.py`` segments of one batch; the last one holds ``hidden``).

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_levers_text.py --pairs '[{"base": [...], "lever": [...]}]' --out lever.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM_HEAD_NAME, Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import QuantSource  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT  # noqa: E402


def load(files):
    tokens, hidden = None, None
    for p in files:
        d = torch.load(p)
        tokens = d["tokens"]
        if "hidden" in d:
            hidden = d["hidden"]  # [S, 32, 2048]
    return tokens, hidden.permute(1, 0, 2).contiguous()


def compare(hb, hl, head, tokens, chunk=256, head_b=None):
    """hb / hl [32, S, H] -> per-position tensors [32, S-1]; ``head_b`` = the LM head of the baseline side (default: the same head)."""
    head_b = head if head_b is None else head_b
    users, S = hb.shape[0], hb.shape[1]
    tgt = tokens[:, 1:S].reshape(-1)
    keys = ("lp_b", "lp_l", "kl_lb", "kl_bl", "agree1", "overlap5", "top1_b", "top1_l", "top5_b", "top5_l")
    out = {k: [] for k in keys}
    fb, fl = hb[:, : S - 1].reshape(-1, hb.shape[-1]).float(), hl[:, : S - 1].reshape(-1, hl.shape[-1]).float()
    for lo in range(0, fb.shape[0], chunk):
        lb, ll = F.linear(fb[lo : lo + chunk], head_b), F.linear(fl[lo : lo + chunk], head)
        sb, sl = F.log_softmax(lb, -1), F.log_softmax(ll, -1)
        t = tgt[lo : lo + chunk, None]
        out["lp_b"].append(sb.gather(1, t).squeeze(1))
        out["lp_l"].append(sl.gather(1, t).squeeze(1))
        out["kl_lb"].append((sl.exp() * (sl - sb)).sum(-1))
        out["kl_bl"].append((sb.exp() * (sb - sl)).sum(-1))
        tb, tl = lb.topk(5, -1).indices, ll.topk(5, -1).indices
        out["agree1"].append((tb[:, 0] == tl[:, 0]).float())
        out["overlap5"].append((tb.unsqueeze(-1) == tl.unsqueeze(-2)).any(-1).float().mean(-1))
        out["top1_b"].append((tb[:, 0] == t[:, 0]).float())
        out["top1_l"].append((tl[:, 0] == t[:, 0]).float())
        out["top5_b"].append((tb == t).any(-1).float())
        out["top5_l"].append((tl == t).any(-1).float())
    return {k: torch.cat(v).reshape(users, S - 1) for k, v in out.items()}


def summarize(parts, first=8, boot=4000):
    """``compare`` outputs of several batches -> paired statistics (positions >= ``first``; bootstrap over (batch, user) clusters)."""
    m = {k: torch.cat([p[k][:, first:] for p in parts]) for k in parts[0]}  # [clusters, positions]
    users = m["lp_b"].shape[0]
    g = torch.Generator().manual_seed(0)
    d = m["lp_b"] - m["lp_l"]  # NLL(lever) - NLL(base) per token
    boots = torch.stack([d[torch.randint(0, users, (users,), generator=g)].mean() for _ in range(boot)])
    return dict(
        clusters=users,
        positions=int(m["lp_b"].numel()),
        nll_base=float(-m["lp_b"].mean()),
        nll_lever=float(-m["lp_l"].mean()),
        dnll=float(d.mean()),
        dnll_ci95=[float(boots.quantile(0.025)), float(boots.quantile(0.975))],
        dnll_se=float(boots.std()),
        kl_lever_base=float(m["kl_lb"].mean()),
        kl_base_lever=float(m["kl_bl"].mean()),
        top1_agree=float(m["agree1"].mean()),
        top5_overlap=float(m["overlap5"].mean()),
        top1_acc_base=float(m["top1_b"].mean()),
        top1_acc_lever=float(m["top1_l"].mean()),
        top5_acc_base=float(m["top5_b"].mean()),
        top5_acc_lever=float(m["top5_l"].mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=8)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    torch.set_num_threads(6)
    base = Qwen4Checkpoint(SNAPSHOT)
    head = QuantSource(base, {"lm_head": "bfp8"}).tensor(LM_HEAD_NAME).float()
    parts = []
    for pair in json.loads(a.pairs):
        tb, hb = load(pair["base"])
        tl, hl = load(pair["lever"])
        assert torch.equal(tb, tl), "baseline and lever runs used different tokens"
        parts.append(compare(hb, hl, head, tb))
    res = summarize(parts, a.first, a.boot)
    res["per_batch"] = [
        {
            k: v
            for k, v in summarize([p], a.first, 500).items()
            if k in ("dnll", "dnll_se", "kl_lever_base", "top1_agree")
        }
        for p in parts
    ]
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
