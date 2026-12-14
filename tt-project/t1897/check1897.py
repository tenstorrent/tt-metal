"""t1897 rig checks of the Sol route's explicit sink block set. CPU only; a rig file, not part of the branch.

dump OUT.json    sha256 of every route constant and factor with no set given, for the served presets' rungs, the t6
                 and the v6 request. Run once with the base tree and once with the branch first on PYTHONPATH: the two
                 files must be identical.
delta OUT.json   on task 1890's saved v6 fixture (hits held fixed, fp32 means, as tt-project/t1890/iso1890.py): the
                 mask delta prefix -> S, the branch's constants for S against 1890's rig construction, and the branch's
                 factors for each policy against the constants read back from the device in arms v6 (prefix) and v6s (S).
"""
import hashlib
import json
import sys

import numpy as np
import torch

from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sp

DATA = "/home/smarton/fasth3/data/t1890"
S, H, D, B, TAU = 8, 56, 128, 64, 1.25
RULES = {
    "served": dict(band=1, force_first_block=True, dense_prefix_queries=True),
    "bare": dict(band=0, force_first_block=False, dense_prefix_queries=False),
}


def request(arm):
    reqs = {tuple(r["request"]) for r in json.load(open(f"{DATA}/{arm}/meta.json"))["requests"]}
    assert len(reqs) == 1, reqs
    return next(iter(reqs))  # rows per shard, packed length, sink tokens


def digest(v):
    if not torch.is_tensor(v):
        return repr(v)
    a = np.ascontiguousarray(v.numpy())
    return f"{a.dtype}{list(a.shape)}:{hashlib.sha256(a.tobytes()).hexdigest()}"


def dump(out_path):
    cases = {
        "10eros-max 6 s": (9600, 73419, 843),
        "10eros-max 10 s": (14400, 110219, 843),
        "hyperflow 6 s (no sinks)": (9600, 73419, 0),
        "hyperflow 10 s (no sinks)": (14400, 110219, 0),
        "flash first + last (t6)": request("t6"),
        "flash reference (v6)": request("v6"),
    }
    out = {}
    for case, (rows, logical_n, sink_tokens) in cases.items():
        geo = sp.SolGeometry(shards=S, rows=rows, logical_n=logical_n)
        for rule_name, rule in RULES.items():
            kw = dict(sink_tokens=sink_tokens, **rule)
            for fn, res in (
                ("build_constants", sp.build_constants(geo, scale=D**-0.5, **kw)),
                ("build_route_constants", sp.build_route_constants(geo, scale=D**-0.5, **kw)),
                ("route_factors", sp.route_factors(geo, **kw)),
            ):
                for k, v in res.items():
                    out[f"{case} | {rule_name} | {fn}.{k}"] = digest(v)
    json.dump(out, open(out_path, "w"), indent=1, sort_keys=True)
    print(len(out), "entries", hashlib.sha256(open(out_path, "rb").read()).hexdigest())


def n(x):
    return int(x.sum())


def delta(out_path):
    torch.set_num_threads(4)
    pre = f"{DATA}/v6/f3-k002-"
    rows, logical_n, sink_tokens = request("v6")
    qsum, ksum = (torch.from_numpy(np.load(f"{pre}{x}-sum.f32.npy")) for x in "qk")
    nb = qsum.shape[1] // S
    assert rows == nb * B and qsum.shape == (H, S * nb, D)
    geo = sp.SolGeometry(shards=S, rows=rows, logical_n=logical_n)
    nbp, nbg = geo.nb_pad, geo.n_blocks_pad
    ids = tuple(int(g) for g in np.load(f"{DATA}/in/sink-text_audio-v6.npy"))
    rule = RULES["served"]
    sets = {"prefix": None, "S": ids}
    kw = {name: dict(sink_tokens=sink_tokens, sink_blocks=blocks, **rule) for name, blocks in sets.items()}
    consts = {name: sp.build_constants(geo, scale=D**-0.5, **k) for name, k in kw.items()}
    factors = {name: sp.route_factors(geo, **k) for name, k in kw.items()}
    routed = {name: sp.build_route_constants(geo, scale=D**-0.5, **k) for name, k in kw.items()}
    out = {"request": [rows, logical_n, sink_tokens], "S": list(ids), "blocks": {"S": len(ids), "nb": nb, "nb_pad": nbp}}

    # 1890's rig construction of the text + sound sink (iso1890.capture, sink_mode text_audio)
    rig = sp.build_constants(geo, scale=D**-0.5, sink_tokens=0, **rule)
    for g in ids:
        rig["band"][g // nb, 0, g % nb] = rig["valid_row"].reshape(-1)
        rig["sink_row"][0, 0, 0, (g // nb) * nbp + g % nb] = 1.0
    out["branch_S_against_the_1890_rig_constants"] = {
        k: (n(v != consts["S"][k]) if torch.is_tensor(v) else int(v != consts["S"][k])) for k, v in rig.items()
    }

    # hits: host fp32 block means and the route rule, as iso1890.golden; they do not read the sink
    lens = geo.block_lengths()
    inv = torch.where(lens > 0, 1.0 / lens.clamp(min=1), torch.zeros(()))

    def padded(x):  # [H, S*nb, D] -> [H, S, nbp, D]
        y = torch.zeros(H, S, nbp, D)
        y[:, :, :nb] = x.view(H, S, nb, D)
        return y

    qb = (padded(qsum) * inv[None, :, :, None]).permute(1, 0, 2, 3).contiguous()  # [S,H,nbp,D]
    kc = (padded(ksum) * inv[None, :, :, None]).reshape(H, nbg, D)
    l2s = D**-0.5 * sp.LOG2E
    nv = consts["prefix"]["n_valid_blocks"]
    assert nv == consts["S"]["n_valid_blocks"]
    mean = kc.sum(dim=1, keepdim=True) / nv
    var = ((kc * kc).sum(dim=1, keepdim=True) / nv - mean * mean).clamp(min=0)
    thr = (qb * mean[None]).sum(-1, keepdim=True) * l2s + TAU * torch.sqrt(
        (qb * qb * var[None]).sum(-1, keepdim=True) * l2s * l2s + sp.VAR_EPS
    )
    hits = ((qb @ kc[None].transpose(2, 3)) * l2s > thr).float()

    def mask(c):  # [S,H,nbp,nbg]
        return (((hits + c["band"] + c["sink_row"] + c["force_row"]) > 0.5).float() * c["full_row"] * c["q_row"]) > 0.5

    diff = mask(consts["prefix"]) ^ mask(consts["S"])
    n_real = int((lens > 0).sum())
    r = torch.arange(n_real)
    s_, b_ = r // nb, r % nb
    real = diff[s_, :, b_][:, :, s_ * nbp + b_]  # [Q,H,K] over the real blocks
    out["fixed_hit_delta"] = {"padded": n(diff), "real": n(real), "padded_query_only": n(diff) - n(real), "real_blocks": n_real}
    out["fixed_hit_delta"]["expected"] = {"padded": 3303043, "real": 3257907}

    # the branch's factors and constants for each policy against the constants the device held in 1890's arms
    keys = ("base", "const_or", "q_full", "valid_blocks", "full_cols", "sink_cols", "prefix_rows")
    out["against_device_constants"] = {}
    for arm, own in (("v6", "prefix"), ("v6s", "S")):
        dev = {k: np.load(f"{DATA}/{arm}/f3-k002-const-{k}.npy") for k in keys}
        assert all(bool((v == v[:, :1]).all()) for v in dev.values()), "the 4 mesh rows differ"
        dev = {k: torch.from_numpy(v[:, 0].astype(np.float32)) for k, v in dev.items()}
        for policy in sets:
            c, rf, rc = consts[policy], factors[policy], routed[policy]
            g_or = ((c["band"] + c["sink_row"] + c["force_row"]) > 0.5).float() * c["full_row"]
            g_valid = (c["q_row"] * c["full_row"]).expand(1, 1, nbp, nbg)
            dev_mask = (dev["const_or"] > 0.5).float() * dev["valid_blocks"]
            out["against_device_constants"][f"device {arm} ({own}) against branch {policy}"] = {
                "base": n(dev["base"] != rf["base"][:, 0]),
                "q_full": n(dev["q_full"] != rf["q_full"][0, 0][None]),
                "full_cols": n(dev["full_cols"] != rf["full_cols"][0, 0][None]),
                "sink_cols": n(dev["sink_cols"] != rf["sink_cols"][0, 0][None]),
                "prefix_rows": n(dev["prefix_rows"] != rf["prefix_rows"][:, 0]),
                "valid_blocks": n(dev["valid_blocks"] != g_valid[0, 0][None]),
                "composed_against_build_constants": n(dev_mask != (g_or[:, 0] * g_valid[0])),
                "composed_against_build_route_constants": n(
                    dev_mask != ((rc["const_or"] > 0.5).float() * rc["valid_blocks"]).expand(S, 1, nbp, nbg)[:, 0]
                ),
            }
    json.dump(out, open(out_path, "w"), indent=1)
    out.pop("S")
    print(json.dumps(out))


if __name__ == "__main__":
    {"dump": dump, "delta": delta}[sys.argv[1]](sys.argv[2])
