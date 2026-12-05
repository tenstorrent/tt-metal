# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MTP draft acceptance on real text, CPU only (b6-mtp-plan).

Teacher-forced real text (b5 accuracy harness). Inputs per batch: the DEVICE chain of the 40 backbone layers (``sw_base_<batch>_28_40.pt``:
``R`` = 4H residual after layer 39, BEFORE the terminal mixer = the MTP hidden input; ``hidden`` = device final hidden; ``tokens``).
Main model  : device ``hidden`` -> LM head in device format (bfp8) -> top-1 at every position.
MTP draft   : slot i = (R[i], embedding of the TRUE token x[i+1]) -> MTP input fusion -> MTP QSA layer (device-format weights: bfp8 dense,
              bfp4 experts, bf16 HC; its own causal KV over slots 0..i, ctx <= 64 < 2051 so the indexer keeps every token) -> MTP mixer
              -> same LM head -> top-1 = draft for x[i+2].
Verify rule : greedy; a draft is accepted iff it equals the main model's top-1 at position i+1 (the main row that follows x[i+1]).
Saves per batch/variant the top-5 ids of the draft and of the main model so every statistic is recomputed offline (mtp_acc_stats.py).

    nice -n 10 env -u TT_VISIBLE_DEVICES python mtp_acceptance.py --batches main,docs0 --variants stream,global --threads 8
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/acc")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import (  # noqa: E402
    EMBEDDING_NAME,
    FINAL_MIXER_PREFIX,
    LM_HEAD_NAME,
    Qwen4Checkpoint,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    DEVICE_DTYPES,
    QuantSource,
    _dense,
)
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.mtp import Mtp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402

MTP_FC = ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight")


class DeviceSource(QuantSource):
    """QuantSource + the converter's bfp8 for the two MTP fc projections (``mtp_fuse`` recipe, ``dense_dtype``)."""

    def tensor(self, name):
        if name in MTP_FC and self.dtypes.get("mtp_fc"):
            return _dense(self.base.tensor(name), self.dtypes["mtp_fc"])
        return super().tensor(name)


def topk_chunks(hidden, head, k=5, chunk=256, limits=()):
    """hidden [N, H] -> (top-k ids [N,k], top-k logprob [N,k], {K: top-1 id restricted to ids < K}) against head [V, H] in fp32 chunks."""
    ids, lps, lim = [], [], {K: [] for K in limits}
    head = head.float()
    for lo in range(0, hidden.shape[0], chunk):
        lg = F.linear(hidden[lo : lo + chunk].float(), head)
        lp = F.log_softmax(lg, dim=-1)
        v, i = lp.topk(k, dim=-1)
        ids.append(i)
        lps.append(v)
        for K in limits:
            lim[K].append(lg[:, :K].argmax(-1))
    return torch.cat(ids), torch.cat(lps), {K: torch.cat(v) for K, v in lim.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="main")
    ap.add_argument("--variants", default="stream,global")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--users", type=int, default=32)
    ap.add_argument("--weights", default="dev", help="dev = device number format, orig = checkpoint bf16")
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--limits",
        default="",
        help="comma list of K: also the draft top-1 restricted to token ids < K (draft-vocab lever)",
    )
    ap.add_argument(
        "--prune", default="", help="comma list of K: draft top-1 over the K most frequent tokens (held-out ranking)"
    )
    ap.add_argument("--bf4head", action="store_true", help="first draft also through a bfp4 LM head")
    ap.add_argument("--par", default="", help="one-pass placeholder drafting: comma list of rep,zero")
    ap.add_argument("--par-depth", type=int, default=4)
    ap.add_argument("--chain", type=int, default=0, help="chain depth D >= 2: also the chained drafts 2..D (k = D)")
    ap.add_argument("--acc-dir", default=str(ACC), help="directory of the device chain dumps")
    ap.add_argument(
        "--acc-pat", default="sw_base_{batch}_28_40.pt", help="dump file name pattern (GSM8K: gsm_{batch}_28_40.pt)"
    )
    a = ap.parse_args()
    torch.set_num_threads(min(a.threads, 24))
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = Qwen4Checkpoint(SNAPSHOT)
    dtypes = dict(DEVICE_DTYPES, mtp_fc="bfp8") if a.weights == "dev" else {}
    src = DeviceSource(base, dtypes)
    head = QuantSource(base, {"lm_head": "bfp8"}).tensor(
        LM_HEAD_NAME
    )  # the deployed head (main model and draft share it)
    limits = tuple(int(x) for x in a.limits.split(",") if x)
    prune = [int(x) for x in a.prune.split(",") if x]
    order = torch.load(OUT.parent / "vocab_rank_heldout.pt") if prune else None
    heads_pr = {K: (order[:K], head[order[:K]].float()) for K in prune}
    head4 = QuantSource(base, {"lm_head": "bfp4"}).tensor(LM_HEAD_NAME) if a.bf4head else None

    def pruned(mixed, p, res, var):
        for K, (ids_k, h_k) in heads_pr.items():
            lg = F.linear(mixed.reshape(-1, mixed.shape[-1]).float(), h_k)
            res[f"pr{K}_p{p}_{var}"] = ids_k[lg.argmax(-1)].view(mixed.shape[0], mixed.shape[1])

    layer = DecoderLayer.load(src, CFG, mtp=0)
    mtp = Mtp.load(src, CFG, layers=(layer,))
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    for batch in a.batches.split(","):
        d = torch.load(Path(a.acc_dir) / a.acc_pat.format(batch=batch))
        tokens = d["tokens"][: a.users]  # [U,S]
        U, S = tokens.shape
        R = d["R"].permute(2, 0, 1, 3).reshape(32, S, -1)[:U].contiguous()  # [S,4,32,H] -> [U,S,4H], stream-major
        hidden = d["hidden"].permute(1, 0, 2)[:U].contiguous()  # [U,S,H] device final hidden
        # sanity: the final mixer of R reproduces the device hidden (the layout of R is right)
        mixer = GatedResidual(
            GatedResidualWeights.load(DeviceSource(base, DEVICE_DTYPES), CFG, FINAL_MIXER_PREFIX, inject=False), CFG
        )
        mixed = mixer.mix(R[:, :8])
        pcc = torch.corrcoef(torch.stack([mixed.float().flatten(), hidden[:, :8].float().flatten()]))[0, 1].item()
        print(f"[{batch}] U={U} S={S} mixer(R) vs device hidden PCC {pcc:.5f}", flush=True)
        main_ids, main_lp, _ = topk_chunks(hidden.reshape(-1, hidden.shape[-1]), head)
        main_ids, main_lp = main_ids.view(U, S, 5), main_lp.view(U, S, 5)
        emb = base.tensor_rows(EMBEDDING_NAME, tokens[:, 1:])  # [U,S-1,H] embedding of x[i+1]
        pos = text_rope(CFG, batch=U, length=S - 1, dtype=emb.dtype)
        mask = causal_mask(U, S - 1, 0)
        res = dict(tokens=tokens, main_ids=main_ids, main_lp=main_lp, weights=a.weights, pcc_mixer=pcc)
        for var in a.variants.split(","):
            t1 = time.time()
            out1, mixed_mtp, st1 = mtp.forward(
                emb, R[:, : S - 1], hidden_norm=var, position_embeddings=pos, attention_mask=mask
            )
            if a.chain:
                # chain pass p = 2..D: query q (origin slot q) sits at position q+p-1, input = (chained 4H out of pass p-1 for origin q, emb of x[q+p]);
                # keys = main-R KV of slots <= q (pass 1) + the chained keys of the SAME origin from passes 2..p-1 + its own: exactly the decode loop.
                S1, cos, sin, st, prev = S - 1, pos[0], pos[1], st1, out1
                cps, sps, widths = [cos[:, :S1]], [sin[:, :S1]], []
                for pp in range(2, a.chain + 1):
                    n = S - pp
                    cps.append(cos[:, pp - 1 : pp - 1 + n])
                    sps.append(sin[:, pp - 1 : pp - 1 + n])
                    q = torch.arange(n).view(-1, 1)
                    cols = [torch.arange(S1).view(1, -1) <= q]
                    cols += [(torch.arange(w).view(1, -1) == q) for w in widths]
                    cols.append(torch.eye(n, dtype=torch.bool))
                    vis = torch.cat(cols, 1)
                    widths.append(n)
                    prev, mixed_p, st = mtp.forward(
                        emb[:, pp - 1 : pp - 1 + n],
                        prev[:, :n],
                        hidden_norm=var,
                        states=st,
                        position_embeddings=(torch.cat(cps, 1), torch.cat(sps, 1)),
                        attention_mask=vis.view(1, 1, n, -1).expand(U, -1, -1, -1),
                    )
                    ids_p, _, _ = topk_chunks(mixed_p.reshape(-1, mixed_p.shape[-1]), head)
                    res[f"mtp{pp}_ids_{var}"] = ids_p.view(U, n, 5)
                    pruned(mixed_p, pp, res, var)
            ids, lp, lim = topk_chunks(mixed_mtp.reshape(-1, mixed_mtp.shape[-1]), head, limits=limits)
            res[f"mtp_ids_{var}"], res[f"mtp_lp_{var}"] = ids.view(U, S - 1, 5), lp.view(U, S - 1, 5)
            for K, v in lim.items():
                res[f"mtp_top1_lim{K}_{var}"] = v.view(U, S - 1)
            pruned(mixed_mtp, 1, res, var)
            if head4 is not None:
                i4, _, _ = topk_chunks(mixed_mtp.reshape(-1, mixed_mtp.shape[-1]), head4)
                res[f"mtp_ids_bf4_{var}"] = i4.view(U, S - 1, 5)
            for pad in [
                x for x in a.par.split(",") if x
            ]:  # one pass, rows j = 2..D: (stale R_i, placeholder embedding), self + main-R KV only
                S1, cos, sin = S - 1, pos[0], pos[1]
                for jj in range(2, a.par_depth + 1):
                    n = S - jj
                    q = torch.arange(n).view(-1, 1)
                    vis = torch.cat([torch.arange(S1).view(1, -1) <= q, torch.eye(n, dtype=torch.bool)], 1)
                    e_pad = emb[:, :n] if pad == "rep" else torch.zeros_like(emb[:, :n])
                    _, mixed_q, _ = mtp.forward(
                        e_pad,
                        R[:, :n],
                        hidden_norm=var,
                        states=st1,
                        position_embeddings=(
                            torch.cat([cos[:, :S1], cos[:, jj - 1 : jj - 1 + n]], 1),
                            torch.cat([sin[:, :S1], sin[:, jj - 1 : jj - 1 + n]], 1),
                        ),
                        attention_mask=vis.view(1, 1, n, -1).expand(U, -1, -1, -1),
                    )
                    ids_q, _, _ = topk_chunks(mixed_q.reshape(-1, mixed_q.shape[-1]), head)
                    res[f"par_{pad}{jj}_ids_{var}"] = ids_q.view(U, n, 5)
            agree = (res[f"mtp_ids_{var}"][:, 8:, 0] == main_ids[:, 9:, 0]).float().mean().item()
            print(
                f"[{batch}] {var}: first-draft acceptance (pos>=8, teacher-forced) {agree:.4f}  ({time.time() - t1:.0f}s)",
                flush=True,
            )
        torch.save(res, OUT / f"acc_{a.weights}{a.tag}_{batch}.pt")
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
