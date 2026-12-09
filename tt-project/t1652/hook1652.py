"""Task 1652 step 1: the row-max window read of the Flash ring SDPA, on the base kernel (no kernel change).

Loaded by the lane's drive1637.py through T1637_PROF (it calls install/mark/dump/ops and ends a clip at the audio
section). install() wraps ttnn.transformer.ring_joint_scaled_dot_product_attention. On the forwards T1652_FORWARDS
of each clip, before every ring call whose local row count is in T1652_NLOCAL, it
  - samples T1652_ROWS_PER_DEV rows of the normed, rotated Q on every SP device (strided),
  - computes K_local x Qs^T on every device and the max over the K rows (all rows; the rows below the pad tail on the
    last SP device; the first N_local/4 rows, the first K chunk of candidate C),
  - reads max_j |k_j| per head (candidate B's bound is |q_i| * max_j |k_j| / sqrt(E)),
and writes one row per read to $T1205_ROOT/win.<job>.jsonl plus the raw per-row values to $T1205_ROOT/win/*.npz.
All logits are scaled by 1/sqrt(E), as the kernel sees them. The device values are bf16 (about 0.35 at 60).
"""
import json
import math
import os
import time

import numpy as np
import torch

ROOT = os.environ.get("T1205_ROOT", ".")
JOB = os.environ.get("T1205_JOB", "x")
FWDS = {int(x) for x in os.environ.get("T1652_FORWARDS", "1,3,6").split(",")}
NS = int(os.environ.get("T1652_ROWS_PER_DEV", "256"))
BLOCKS = int(os.environ.get("T1652_BLOCKS", "47"))
NLOCAL = {int(x) for x in os.environ.get("T1652_NLOCAL", "9216,9728").split(",")}
CHECK = {tuple(int(v) for v in x.split(":")) for x in os.environ.get("T1652_CHECK", "1:0,6:40").split(",") if x}
QS = (0.0001, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9999)

_st = {"clip": None, "calls": 0, "step": 0, "reads": 0, "logical": {}}
_mode = {"qs": "strided", "mm": "seg", "kn": "dev"}
_errs = []
_marks = []


class Stop(Exception):
    """Raised by the driver at the audio section: the clip ends after its last forward."""


def _say(msg):
    print(f"T1652 {msg}", flush=True)


def _err(stage, e):
    _errs.append([stage, f"{type(e).__name__}: {str(e)[:300]}"])
    if len(_errs) <= 12:
        _say(f"error {stage}: {type(e).__name__}: {str(e)[:300]}")


def local_idx(nl, mode):
    if mode == "strided":
        stride = nl // NS
        return np.arange(stride // 2, nl, stride)[:NS]
    runs = NS // 32
    starts = [(r * nl // runs + nl // (2 * runs)) // 32 * 32 for r in range(runs)]
    return np.concatenate([s + np.arange(32) for s in starts])


def segments(nl, v32, split8):
    pts = {0, nl // 4, nl}
    if 0 < v32 < nl:
        pts.add(v32)
    if split8:
        pts.update(range(0, nl, nl // 8))
    pts = sorted(pts)
    return list(zip(pts[:-1], pts[1:]))


def combine(qs, segs, segmax, tail, kn, nl, n_sp, logical, lidx):
    """qs [H, R, E]; segmax[s] [H, n_sp, R] = max over K rows a..b of device d of k.q (unscaled); tail [H, R] or None
    = the same max over the last device's valid rows past v32; kn [H] = max_j |k_j|. Returns scaled per-row arrays."""
    H, R, E = qs.shape
    scale = 1.0 / math.sqrt(E)
    v = logical - (n_sp - 1) * nl
    v32 = v // 32 * 32
    dev_of = torch.arange(R) // (R // n_sp)
    cols = torch.arange(R)
    M = torch.stack(segmax)  # [S, H, n_sp, R]
    dev = M.amax(0)
    if v < nl:
        ok = [i for i, (_, b) in enumerate(segs) if b <= v32]
        last = M[ok, :, n_sp - 1, :].amax(0) if ok else torch.full((H, R), -float("inf"))
        if tail is not None:
            last = torch.maximum(last, tail)
        dev[:, n_sp - 1, :] = last
    rowmax = dev.amax(1) * scale
    fi = [i for i, (_, b) in enumerate(segs) if b <= nl // 4]
    first = M[fi].amax(0)[:, dev_of, cols] * scale
    local = dev[:, dev_of, cols] * scale
    valid = (dev_of * nl + torch.as_tensor(np.tile(lidx, n_sp))) < logical
    qn = qs.norm(dim=-1)
    bound = qn * kn[:, None] * scale
    return {"rowmax": rowmax, "first": first, "local": local, "valid": valid, "qn": qn, "bound": bound}


def _q(x):
    x = x.flatten().double()
    if x.numel() > 4_000_000:
        x = x[:: x.numel() // 4_000_000 + 1]
    return [round(float(v), 3) for v in torch.quantile(x, torch.tensor(QS, dtype=torch.float64))]


def stats(c):
    ok = c["valid"]
    rm, first, local, bound = (c[n][:, ok] for n in ("rowmax", "first", "local", "bound"))
    loose, cx, cl = bound - rm, rm - first, rm - local
    return {
        "rows": int(ok.sum()),
        "heads": int(rm.shape[0]),
        "hi": round(float(rm.max()), 3),
        "lo": round(float(rm.min()), 3),
        "q": _q(rm),
        "hi_h": [round(float(v), 2) for v in rm.amax(1)],
        "lo_h": [round(float(v), 2) for v in rm.amin(1)],
        "qn_max": round(float(c["qn"][:, ok].max()), 3),
        "bound_hi": round(float(bound.max()), 3),
        "B": {
            "max": round(float(loose.max()), 3),
            "min": round(float(loose.min()), 3),
            "n": int(loose.numel()),
            **{f"gt{t}": int((loose > t).sum()) for t in (60, 50, 40, 30)},
            "q": _q(loose),
        },
        "C": {
            "max": round(float(cx.max()), 3),
            **{f"gt{t}": int((cx > t).sum()) for t in (30, 20, 10, 5)},
            "q": _q(cx),
        },
        "Cl": {
            "max": round(float(cl.max()), 3),
            **{f"gt{t}": int((cl > t).sum()) for t in (30, 20, 10, 5)},
            "q": _q(cl),
        },
    }


def _read(kw):
    import ttnn
    from models.tt_dit.utils import tensor as tu

    q, k = kw["input_tensor_q"], kw["input_tensor_k"]
    nl = int(q.shape[2])
    if _st["clip"] is None or nl not in NLOCAL:
        return
    i = _st["calls"]
    _st["calls"] += 1
    fwd, call = i // BLOCKS + 1, i % BLOCKS
    if fwd not in FWDS:
        return
    t0 = time.perf_counter()
    mesh = kw["mesh_device"]
    sp = int(kw["cluster_axis"])
    tp = 1 - sp
    n_sp = int(tuple(mesh.shape)[sp])
    hl, E = int(q.shape[1]), int(q.shape[3])
    axes = [None, tp, sp, None]
    if _st["clip"] not in _st["logical"]:
        logical = nl * n_sp
        try:
            ln = kw.get("logical_n")
            if ln is not None:
                logical = int(ttnn.to_torch(ttnn.get_device_tensors(ln)[0]).flatten()[0])
        except Exception as e:  # noqa: BLE001
            _err("logical_n", e)
        _st["logical"][_st["clip"]] = logical
    logical = _st["logical"][_st["clip"]]
    v = logical - (n_sp - 1) * nl
    v32 = v // 32 * 32

    def rows(t, a, b):  # rows a..b of every device, on the host: [H, n_sp, b - a, E]
        s = ttnn.slice(t, [0, 0, a, 0], [1, hl, b, E])
        h = tu.to_torch(s, mesh_axes=axes)[0].float()
        ttnn.deallocate(s)
        return h.reshape(h.shape[0], n_sp, b - a, E)

    qs = None
    if _mode["qs"] == "strided":
        try:
            lidx = local_idx(nl, "strided")
            stride = nl // NS
            s = ttnn.slice(q, [0, 0, stride // 2, 0], [1, hl, nl, E], [1, 1, stride, 1])
            qs = tu.to_torch(s, mesh_axes=axes)[0].float()
            ttnn.deallocate(s)
            assert qs.shape[1] == NS * n_sp, tuple(qs.shape)
        except Exception as e:  # noqa: BLE001
            _err("qs strided", e)
            _mode["qs"], qs = "runs", None
    if qs is None:
        lidx = local_idx(nl, "runs")
        parts = [rows(q, int(s), int(s) + 32) for s in lidx[::32]]
        qs = torch.cat(parts, dim=2).reshape(parts[0].shape[0], n_sp * NS, E)
    H, R = qs.shape[0], qs.shape[1]

    cfg = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    segs = segmax = None
    while _mode["mm"] != "host" and segmax is None:
        try:
            segs = segments(nl, v32, _mode["mm"] == "seg8")
            qsT = tu.from_torch(qs.transpose(1, 2)[None].contiguous(), device=mesh, mesh_axes=[None, tp, None, None])
            segmax = []
            for a, b in segs:
                ks = k if (a, b) == (0, nl) else ttnn.slice(k, [0, 0, a, 0], [1, hl, b, E])
                x = ttnn.matmul(ks, qsT, compute_kernel_config=cfg)
                m = ttnn.max(x, dim=2, keepdim=True)
                segmax.append(tu.to_torch(m, mesh_axes=axes)[0].float().reshape(H, n_sp, R))
                ttnn.deallocate(m)
                ttnn.deallocate(x)
                if ks is not k:
                    ttnn.deallocate(ks)
            ttnn.deallocate(qsT)
        except Exception as e:  # noqa: BLE001
            _err(f"mm {_mode['mm']}", e)
            _mode["mm"], segmax = {"seg": "seg8", "seg8": "host"}[_mode["mm"]], None
    kf = None
    if segmax is None:  # the host: the whole K, fewer rows
        kf = tu.to_torch(k, mesh_axes=axes)[0].float()  # [H, n_sp * nl, E]
        segs = segments(nl, v32, False)
        segmax = []
        for a, b in segs:
            per = [
                torch.stack([(kf[h, d * nl + a : d * nl + b] @ qs[h].T).amax(0) for d in range(n_sp)]) for h in range(H)
            ]
            segmax.append(torch.stack(per))
    tail = None
    if v32 < v < nl:
        kt = rows(k, v32, v32 + 32)[:, n_sp - 1, : v - v32]  # [H, v - v32, E]
        tail = torch.einsum("hre,hne->hrn", qs, kt).amax(-1)

    kn = None
    if _mode["kn"] == "dev":
        try:
            k2 = ttnn.multiply(k, k)
            s2 = ttnn.sum(k2, dim=3, keepdim=True)
            m2 = ttnn.max(s2, dim=2, keepdim=True)
            kn = tu.to_torch(m2, mesh_axes=axes)[0].float().reshape(H, n_sp).amax(1).sqrt()
            for t in (m2, s2, k2):
                ttnn.deallocate(t)
        except Exception as e:  # noqa: BLE001
            _err("kn dev", e)
            _mode["kn"], kn = "sample", None
    if kn is None:  # the same sample rows of K
        kparts = [rows(k, int(s), int(s) + 32) for s in local_idx(nl, "runs")[::32]]
        kn = torch.cat(kparts, dim=2).norm(dim=-1).reshape(H, -1).amax(1)

    c = combine(qs, segs, segmax, tail, kn, nl, n_sp, logical, lidx)
    row = {
        "job": JOB,
        "clip": _st["clip"],
        "i": i,
        "fwd": fwd,
        "call": call,
        "step": _st["step"],
        "nl": nl,
        "n_sp": n_sp,
        "hl": hl,
        "E": E,
        "logical": logical,
        "kn_max": round(float(kn.max()), 3),
        "kn_min": round(float(kn.min()), 3),
        **stats(c),
        "mode": dict(_mode),
    }
    if (fwd, call) in CHECK:
        try:
            if kf is None:
                kf = tu.to_torch(k, mesh_axes=axes)[0].float()
            sub = torch.arange(0, R, 16)
            sub = sub[c["valid"][sub]]
            ref = torch.stack([(qs[h, sub] @ kf[h, :logical].T).amax(1) for h in range(H)]) / math.sqrt(E)
            t32 = int(lidx[0]) // 32 * 32
            qt = rows(q, t32, t32 + 32)[:, :, int(lidx[0]) - t32, :]  # [H, n_sp, E]
            row["chk"] = {
                "rows": int(sub.numel()),
                "rowmax_maxdiff": round(float((ref - c["rowmax"][:, sub]).abs().max()), 4),
                "ref_hi": round(float(ref.max()), 3),
                "ref_lo": round(float(ref.min()), 3),
                "q_maxdiff": round(float((qt - qs[:, ::NS, :]).abs().max()), 5),
            }
        except Exception as e:  # noqa: BLE001
            _err("check", e)
    row["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    os.makedirs(os.path.join(ROOT, "win"), exist_ok=True)
    np.savez(
        os.path.join(ROOT, "win", f"{_st['clip']}.{JOB}.f{fwd}.c{call:02d}.npz"),
        rowmax=c["rowmax"].numpy().astype(np.float16),
        first=c["first"].numpy().astype(np.float16),
        local=c["local"].numpy().astype(np.float16),
        qn=c["qn"].numpy().astype(np.float16),
        kn=kn.numpy().astype(np.float32),
        valid=c["valid"].numpy(),
    )
    with open(os.path.join(ROOT, f"win.{JOB}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    _st["reads"] += 1
    if _st["reads"] <= 3 or call == 0:
        _say(
            f"read {_st['clip']} f{fwd} c{call}: hi {row['hi']} lo {row['lo']} B max {row['B']['max']} "
            f"C max {row['C']['max']} {row['ms']} ms mode {_mode} chk {row.get('chk')}"
        )


def install():
    import ttnn

    orig = ttnn.transformer.ring_joint_scaled_dot_product_attention

    def ring(*a, **kw):
        try:
            _read(kw)
        except Exception as e:  # noqa: BLE001
            _err("read", e)
        return orig(*a, **kw)

    ttnn.transformer.ring_joint_scaled_dot_product_attention = ring
    assert ttnn.transformer.ring_joint_scaled_dot_product_attention is ring
    _say(
        f"hook installed: forwards {sorted(FWDS)}, {NS} rows a device, local rows {sorted(NLOCAL)}, check {sorted(CHECK)}"
    )


def mark(clip, rec):
    if clip != _st["clip"]:
        _st.update(clip=clip, calls=0, step=0)
    if rec.get("kind") == "DenoiseStep":
        _st["step"] = int(rec.get("step", 0))
        _marks.append({"clip": clip, "step": _st["step"], "calls": _st["calls"], "t": rec.get("t")})


def ops():
    return _st["reads"]


def dump(path, **extra):
    out = {
        "reads": _st["reads"],
        "calls": _st["calls"],
        "errs": _errs,
        "marks": _marks,
        "mode": _mode,
        "logical": _st["logical"],
        **extra,
    }
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, path)
    _say(f"dump: {_st['reads']} reads, {_st['calls']} ring calls in the clip, {len(_errs)} errors, mode {_mode}")
    return _st["reads"]


def _selftest():
    torch.manual_seed(0)
    H, E, n_sp, nl, logical = 3, 16, 4, 512, 4 * 512 - 77
    global NS
    NS = 64
    for mode in ("strided", "runs"):
        lidx = local_idx(nl, mode)
        K = torch.randn(H, n_sp * nl, E) * 2
        Q = torch.randn(H, n_sp * nl, E) * 2
        gidx = np.concatenate([d * nl + lidx for d in range(n_sp)])
        qs = Q[:, gidx]
        v = logical - (n_sp - 1) * nl
        v32 = v // 32 * 32
        for split8 in (False, True):
            segs = segments(nl, v32, split8)
            segmax = [
                torch.stack(
                    [
                        torch.stack([(K[h, d * nl + a : d * nl + b] @ qs[h].T).amax(0) for d in range(n_sp)])
                        for h in range(H)
                    ]
                )
                for a, b in segs
            ]
            kt = K[:, (n_sp - 1) * nl + v32 : (n_sp - 1) * nl + v]
            tail = torch.einsum("hre,hne->hrn", qs, kt).amax(-1)
            kn = K.norm(dim=-1).amax(1)
            c = combine(qs, segs, segmax, tail, kn, nl, n_sp, logical, lidx)
            lg = torch.einsum("hre,hne->hrn", qs, K[:, :logical]) / math.sqrt(E)
            assert torch.allclose(c["rowmax"], lg.amax(-1), atol=1e-4), (mode, split8)
            dev_of = torch.as_tensor(gidx) // nl
            for r in range(0, qs.shape[1], 7):
                d = int(dev_of[r])
                f = torch.einsum("he,hne->hn", qs[:, r], K[:, d * nl : d * nl + nl // 4]).amax(-1) / math.sqrt(E)
                assert torch.allclose(c["first"][:, r], f, atol=1e-4), (mode, split8, r)
                hi = min((d + 1) * nl, logical)
                lo = torch.einsum("he,hne->hn", qs[:, r], K[:, d * nl : hi]).amax(-1) / math.sqrt(E)
                assert torch.allclose(c["local"][:, r], lo, atol=1e-4), (mode, split8, r)
            assert int(c["valid"].sum()) == int((torch.as_tensor(gidx) < logical).sum())
            s = stats(c)
            assert s["B"]["min"] > -1e-3, s["B"]
            json.dumps(s)
    print("selftest ok", s["rows"], s["hi"], s["lo"])


if __name__ == "__main__":
    _selftest()
