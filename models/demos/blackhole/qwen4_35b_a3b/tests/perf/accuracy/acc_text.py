# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Text-level comparison on real text (teacher forced): device final hidden vs the oracle chains (``acc_oracle.py --chain``), CPU only.

For every position t < S - 1 of the 32 real-text users the next-token distribution of
  device       the device's final mixed hidden (``run_acc_device.py`` ``hidden``) through the LM head in device format (bfp8)
  <chain>      a free-running oracle chain's final residual (``acc/chain_<name>.pt``, after the last layer) -> final mixer -> its LM head
               (``orig`` -> checkpoint head, anything else -> bfp8 head)
is compared pairwise (top-1 agreement, top-5 overlap, KL(a || b)) and against the true next token (top-1 / top-5 accuracy, NLL).

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_text.py --dev acc/dev_0_17.pt acc/dev_17_28.pt acc/dev_28_40.pt --chains orig,dev --out acc/text.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import (  # noqa: E402
    FINAL_MIXER_PREFIX,
    LM_HEAD_NAME,
    Qwen4Checkpoint,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_oracle import (  # noqa: E402,F401
    from_hidden,
    to_hidden,
    variant_dtypes,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    DEVICE_DTYPES,
    QuantSource,
)
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


def logits_chunks(hidden: torch.Tensor, head: torch.Tensor, chunk: int = 256):
    flat = hidden.reshape(-1, hidden.shape[-1])
    for lo in range(0, flat.shape[0], chunk):
        yield lo, F.linear(flat[lo : lo + chunk].float(), head.float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--chains", default="orig,dev")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--dump-top5",
        default=None,
        help="torch file with the top-5 ids [users*(S-1), 5] and the true-token log-probs (key lp:<source>) of every source",
    )
    ap.add_argument(
        "--first", type=int, default=8, help="positions < first are reported separately (almost no context)"
    )
    a = ap.parse_args()
    torch.set_num_threads(6)
    tokens, hidden_dev = None, None
    for p in a.dev:
        d = torch.load(p)
        tokens = d["tokens"]
        if "hidden" in d:
            hidden_dev = d["hidden"]  # [S,32,2048]
    S = tokens.shape[1]
    base = Qwen4Checkpoint(SNAPSHOT)
    heads = {"orig": base.tensor(LM_HEAD_NAME), "dev": QuantSource(base, {"lm_head": "bfp8"}).tensor(LM_HEAD_NAME)}
    mixer_dev = GatedResidual(
        GatedResidualWeights.load(QuantSource(base, DEVICE_DTYPES), CFG, FINAL_MIXER_PREFIX, inject=False), CFG
    )
    hid = {"device": (hidden_dev.permute(1, 0, 2).contiguous(), "dev")}  # [32,S,2048], device head
    for c in a.chains.split(","):
        h = torch.load(ACC / f"chain_{c}.pt")["h"]  # [32,S,8192] residual after the last layer
        assert torch.load(ACC / f"chain_{c}.pt")["next_layer"] == CFG.num_hidden_layers, f"chain {c} is not complete"
        mixer = GatedResidual(
            GatedResidualWeights.load(
                base if c == "orig" else QuantSource(base, DEVICE_DTYPES), CFG, FINAL_MIXER_PREFIX, inject=False
            ),
            CFG,
        )
        hid[f"{c}_chain"] = (mixer.mix(h), "orig" if c == "orig" else "dev")
    # device hidden through the original head too: separates the head quantization from the stack
    hid["device@orig_head"] = (hid["device"][0], "orig")
    names = list(hid)
    tgt = tokens[:, 1:S]  # next tokens of positions 0..S-2
    out = {"S": S, "positions": S - 1, "users": 32}
    top5, lp_t, lsm = {}, {}, {}
    # per name: top-5 ids, log-prob of the true next token; pairwise KL needs both logits at once -> compute chunkwise across all names
    gens = {n: logits_chunks(hid[n][0][:, : S - 1], heads[hid[n][1]]) for n in names}
    acc = {n: dict(top5=[], lp=[]) for n in names}
    anchors = (
        "orig_chain",
        "device",
    )  # pairwise agreement / KL only against these (all pairs of many chains are too many [256, vocab] passes)
    kl = {(x, y): [] for x in names for y in names if x != y and (x in anchors or y in anchors)}
    flat_tgt = tgt.reshape(-1)
    while True:
        try:
            parts = {n: next(g) for n, g in gens.items()}
        except StopIteration:
            break
        lo = parts[names[0]][0]
        ls = {n: parts[n][1] for n in names}
        lsm = {n: F.log_softmax(ls[n], dim=-1) for n in names}
        t = flat_tgt[lo : lo + ls[names[0]].shape[0]]
        for n in names:
            acc[n]["top5"].append(ls[n].topk(5, dim=-1).indices)
            acc[n]["lp"].append(lsm[n].gather(1, t[:, None]).squeeze(1))
        for x, y in kl:
            kl[(x, y)].append((lsm[x].exp() * (lsm[x] - lsm[y])).sum(-1))
    if a.dump_top5:
        torch.save(
            dict(
                tokens=tokens,
                **{n: torch.cat(acc[n]["top5"]) for n in names},
                **{f"lp:{n}": torch.cat(acc[n]["lp"]) for n in names},
            ),
            a.dump_top5,
        )
    posn = torch.arange(32 * (S - 1)) % (S - 1)  # flat index = user * (S - 1) + position
    sel = {"all": posn >= 0, f"pos>={a.first}": posn >= a.first}
    top5 = {n: torch.cat(acc[n]["top5"]) for n in names}
    lp = {n: torch.cat(acc[n]["lp"]) for n in names}
    klc = {k: torch.cat(v) for k, v in kl.items()}
    for sname, m in sel.items():
        res = {}
        for n in names:
            t5 = top5[n][m]
            tt = flat_tgt[m]
            res[n] = dict(
                top1_acc=float((t5[:, 0] == tt).float().mean()),
                top5_acc=float((t5 == tt[:, None]).any(-1).float().mean()),
                nll=float(-lp[n][m].mean()),
                ppl=float(torch.exp(-lp[n][m].mean())),
            )
        res["pairs"] = {}
        for x in names:
            for y in names:
                if x < y and (x in anchors or y in anchors):
                    tx, ty = top5[x][m], top5[y][m]
                    res["pairs"][f"{x} vs {y}"] = dict(
                        top1_agree=float((tx[:, 0] == ty[:, 0]).float().mean()),
                        top5_overlap=float((tx.unsqueeze(-1) == ty.unsqueeze(-2)).any(-1).float().mean()),
                        top1_in_other_top5=float((tx[:, :1] == ty).any(-1).float().mean()),
                        kl_x_y=float(klc[(x, y)][m].mean()),
                        kl_y_x=float(klc[(y, x)][m].mean()),
                    )
        out[sname] = res
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
