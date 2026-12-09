"""Task 1663: where our device run of arm lxr-fl leaves the CPU reference of the authors' code (task 1542).

  cmp1663.py <our dump dir> <reference dir>

Ours: arm.json, rows.pt, text-state.pt, x00..x03.pt (the state before each forward), v00..v03.pt (the velocity out of
each forward; may be absent: then the velocity derived from the states is used). Reference: forward00..03.pt (x, xa,
timestep, v, va), text-state.pt, final-latent-video.pt, record.json.
Order: noise gate (exit 3 on a mismatch, before any tensor is read), x00 by tensor, encoder output, each forward per
latent frame, the loss per forward, one line `FIRST: `. All numbers also go to <our dump dir>/../cmp1663.json.
The reference's convention: clean = x + sigma v, x_next = x + (sigma - sigma_next) v. Our dumped v is brought to it by
the sign the alignment finds. A missing file prints `MISSING: <file>` and the rest still runs.
"""

import json
import math
import os
import pickle
import sys
import types

import torch

torch.set_num_threads(4)

TGT, PIC, PER, NF, W = 72576, 2016, 1008, 72, 96  # target rows, picture rows, rows a latent frame, frames, row width
SPANS = ((0, 4), (12, 43), (68, 72))
MID = SPANS[1]
SHOW = (0, 4, 8, 12, 24, 36, 42, 54, 71)
TWIN = {"video_sha": "756ec1996d7212f7", "audio_sha": "f5a87675ae07fbcc", "condition_sha": "87c0e8f4c39335bb"}
NAN = float("nan")
OUT = {"flags": []}


class _Stub:  # stands in for a pickled class this python lacks (the reference's text-state.pt holds picture objects)
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["state"] = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except (ImportError, AttributeError):
            return type(name, (_Stub,), {"__module__": mod})


_PM = types.ModuleType("pickle1663")
_PM.__dict__.update({k: getattr(pickle, k) for k in dir(pickle) if not k.startswith("__")})
_PM.Unpickler = _Unpickler


def say(s=""):
    print(s, flush=True)


def flag(s):
    if s not in OUT["flags"]:
        OUT["flags"].append(s)


def load(d, name, as_json=False):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        say("MISSING: %s" % p)
        flag("missing " + name)
        return None
    try:
        if as_json:
            with open(p) as f:
                return json.load(f)
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except (ImportError, AttributeError):
            return torch.load(p, map_location="cpu", weights_only=False, pickle_module=_PM)
    except Exception as e:  # a cut or foreign file must not stop the other checks
        say("UNREADABLE: %s (%s: %s)" % (p, type(e).__name__, str(e)[:120]))
        flag("unreadable " + name)
        return None


def tensor(t):
    """Anything tensor-like as a float32 tensor, or None."""
    while isinstance(t, (list, tuple)) and len(t) == 1:
        t = t[0]
    if t is None:
        return None
    try:
        return torch.as_tensor(t).detach().to(torch.float32)
    except Exception:
        return None


def pick(obj, key):
    return tensor(obj.get(key)) if isinstance(obj, dict) else None


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() < 2 or a.numel() != b.numel():
        return NAN
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a * b).sum() / d) if d > 0 else NAN


def rowpcc(a, b):
    """PCC of each row of two [n, m] tensors."""
    a, b = a.double(), b.double()
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def rms(a):
    return float(a.double().pow(2).mean().sqrt()) if a.numel() else NAN


def relrms(o, r):
    d = rms(r)
    return rms(o - r) / d if d > 0 else NAN


def span(t, s):
    return t[s[0] * PER : s[1] * PER]


def fmt(v, n=4):
    return "n/a" if v is None or v != v else "%.*f" % (n, v)


def three(vals, n=4):
    return " / ".join(fmt(v, n) for v in vals)


def brief(o):
    if torch.is_tensor(o):
        return str(o.flatten().tolist()) if o.numel() <= 4 else "%s %s" % (tuple(o.shape), str(o.dtype)[6:])
    if isinstance(o, dict):
        return "{" + ", ".join("%s: %s" % (k, brief(v)) for k, v in list(o.items())[:10]) + "}"
    if isinstance(o, (list, tuple)):
        return "[" + ", ".join(brief(v) for v in o[:6]) + (", ..." if len(o) > 6 else "") + "]"
    return repr(o)[:60]


def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o.tolist() if torch.is_tensor(o) else o


def write(path):
    with open(path + ".tmp", "w") as f:
        json.dump(clean(OUT), f, indent=1)
    os.replace(path + ".tmp", path)
    say("numbers written to %s" % path)


def noise_gate(arm, rec):
    """The three noise shas of arm.json against the twin of task 1524 and the reference's record.json."""
    if arm is None:
        say("NOISE: UNKNOWN (no arm.json to read the shas from: only the x00 tensor check below guards the noise)")
        flag("noise gate not run")
        return {"status": "unknown"}
    n = arm.get("noise")
    n = n[0] if isinstance(n, list) and n else n
    n = n if isinstance(n, dict) else {}
    ok, bad = [], []
    for key, want in TWIN.items():
        (ok if n.get(key) == want else bad).append(
            "%s %s" % (key, n.get(key)) + ("" if n.get(key) == want else " (twin of task 1524: %s)" % want)
        )
    ours = (rec or {}).get("our_noise")
    if isinstance(ours, dict):
        same = [k for k in TWIN if k in ours]
        bad += ["%s %s (reference record our_noise: %s)" % (k, n.get(k), ours[k]) for k in same if ours[k] != n.get(k)]
        ok.append(
            "reference record our_noise carries %s (on %s, equals_device_arm %s)"
            % (", ".join(same) or "none of the three", ours.get("on"), ours.get("equals_device_arm"))
        )
    hashes = (rec or {}).get("noise_sha256")
    if isinstance(hashes, list) and hashes:
        a = n.get("audio_sha")
        hit = [i for i, h in enumerate(hashes) if isinstance(a, str) and a and str(h).startswith(a)]
        if hit:
            ok.append("audio_sha starts the reference's noise_sha256[%d]" % hit[0])
        else:
            bad.append("audio_sha %s starts none of the reference's noise_sha256" % a)
    if rec is None:
        ok.append("no reference record.json to check against")
    shapes = "video_rows %s, condition_rows %s" % (n.get("video_rows"), n.get("condition_rows"))
    if bad:
        say("NOISE: MISMATCH " + "; ".join(bad) + (" | equal: " + "; ".join(ok) if ok else ""))
    else:
        say("NOISE: OK " + "; ".join(ok) + "; " + shapes)
    return {"status": "mismatch" if bad else "ok", "ok": ok, "bad": bad, "ours": n}


def align(name, t, ref, signed):
    """Our video tensor -> (its 72576 target rows, in the reference's sign when `signed`; its picture rows; record)."""
    if t is None or ref is None:
        say("  %s: %s" % (name, "no tensor of ours" if t is None else "no reference tensor to align against"))
        return None, None, None
    if t.dim() < 1 or t.shape[-1] != W or t.numel() < TGT * W:
        say("  %s: shape %s does not hold %d rows of %d values: skipped" % (name, tuple(t.shape), TGT, W))
        flag(name + " shape")
        return None, None, None
    a = t.reshape(-1, W)
    n = a.shape[0]
    offs = [o for o in (0, PIC) if n >= o + TGT]
    by = {o: pcc(a[o : o + TGT], ref) for o in offs}
    off = max(offs, key=lambda o: abs(by[o]) if by[o] == by[o] else -1.0)
    sign = -1 if by[off] < 0 else 1
    extra = n - off - TGT
    notfinite = int((~torch.isfinite(a)).sum())
    say(
        "  align %s: shape %s, N %d rows, offset %d (PCC by offset %s), sign %+d%s%s%s"
        % (
            name,
            tuple(t.shape),
            n,
            off,
            ", ".join("%d: %+.4f" % (o, by[o]) for o in offs),
            sign,
            " (applied)" if signed else "",
            "; %d extra rows at the end (rms %.4f)" % (extra, rms(a[off + TGT :])) if extra else "",
            "; %d values not finite" % notfinite if notfinite else "",
        )
    )
    if notfinite:
        flag(name + " has values that are not finite")
    if sign < 0 and not signed:
        flag(name + " has sign -1")
    rec = {"shape": list(t.shape), "rows": n, "offset": off, "sign": sign, "pcc_by_offset": by, "extra_rows": extra}
    return a[off : off + TGT] * (sign if signed else 1), (a[:PIC] if off == PIC else None), rec


def text_parts(o):
    """(prompt_embeds [L, D] float32, tags [L] or None) of a text-state.pt, ours (flat) or the reference's (values)."""
    if isinstance(o, dict) and "prompt_embeds" not in o and isinstance(o.get("values"), dict):
        o = o["values"]
    e = pick(o, "prompt_embeds")
    if e is None or e.dim() < 2:
        return None, None
    t = o.get("text_token_tags")
    try:
        t = None if t is None else torch.as_tensor(t).flatten().long()
    except Exception:
        t = None
    return e.reshape(-1, e.shape[-1]), t


def group(label, a, b):
    """Our rows against the reference's rows of one group: [n, D] each."""
    n = a.shape[0]
    if n == 0:
        say("    %-24s no rows" % label)
        return {"rows": 0, "pcc": NAN}
    rp = rowpcc(a, b)
    rp = rp[torch.isfinite(rp)]
    r = {
        "rows": n,
        "pcc": pcc(a, b),
        "rms_diff": rms(a - b),
        "rms_ref": rms(b),
        "rel": relrms(a, b),
        "row_min": float(rp.min()) if rp.numel() else NAN,
        "row_median": float(rp.median()) if rp.numel() else NAN,
    }
    say(
        "    %-24s rows %5d: PCC %.5f, rms difference %.4f, rms reference %.4f, relative %.4f, per-row PCC min %.4f "
        "median %.4f" % (label, n, r["pcc"], r["rms_diff"], r["rms_ref"], r["rel"], r["row_min"], r["row_median"])
    )
    return r


def encoder(O, R):
    """Our encoder output against the reference's; the two PCCs the FIRST line reads are `tag1` and `other`."""
    eo, to = text_parts(load(O, "text-state.pt"))
    er, tr = text_parts(load(R, "text-state.pt"))
    if eo is None or er is None:
        say("  encoder output not compared (%s has no prompt_embeds)" % ("ours" if eo is None else "the reference"))
        flag("encoder not compared")
        return {}
    count = lambda t: "none" if t is None else {int(v): int(c) for v, c in zip(*torch.unique(t, return_counts=True))}
    say(
        "  ours: prompt_embeds %s, tags by value %s; reference: prompt_embeds %s, tags by value %s"
        % (tuple(eo.shape), count(to), tuple(er.shape), count(tr))
    )
    res = {"shape_ours": list(eo.shape), "shape_ref": list(er.shape), "tags_ours": count(to), "tags_ref": count(tr)}
    if eo.shape[1] != er.shape[1]:
        say("  row widths differ: not compared")
        flag("encoder width differs")
        return res
    if to is not None and to.numel() != eo.shape[0]:
        say("  our tags (%d) do not match our rows (%d): ignored" % (to.numel(), eo.shape[0]))
        to = None
    if tr is None or tr.numel() != er.shape[0]:
        say("  the reference has no usable tags: all rows are one group")
        tr = torch.ones(er.shape[0], dtype=torch.long)
    equal = to is not None and to.numel() == tr.numel() and bool(torch.equal(to, tr))
    res["tags_equal"] = equal
    n = min(eo.shape[0], er.shape[0])
    if eo.shape[0] != er.shape[0]:
        say(
            "  LENGTHS DIFFER: ours %d rows, reference %d: by position only the first %d rows are compared"
            % (eo.shape[0], er.shape[0], n)
        )
        flag("encoder lengths differ")
    say("  tags equal: %s" % ("yes" if equal else "NO" if to is not None else "ours has no tags"))
    others = [int(v) for v in torch.unique(tr) if int(v) != 1]
    say("  by position (groups by the reference's tags):")
    pos = {
        "tag1": group("rows tagged 1", eo[:n][tr[:n] == 1], er[:n][tr[:n] == 1]),
        "other": group("all other rows", eo[:n][tr[:n] != 1], er[:n][tr[:n] != 1]),
    }
    if len(others) > 1:
        for v in others:
            pos["tag%d" % v] = group("rows tagged %d" % v, eo[:n][tr[:n] == v], er[:n][tr[:n] == v])
    res["by_position"] = pos
    use, how = pos, "by position"
    if not equal and to is not None:
        say("  by tag order (our k-th row of a tag against the reference's k-th row of that tag):")
        tag = {}
        for key, label, mo, mr in [
            ("tag1", "rows tagged 1", to == 1, tr == 1),
            ("other", "all other rows", to != 1, tr != 1),
        ] + ([("tag%d" % v, "rows tagged %d" % v, to == v, tr == v) for v in others] if len(others) > 1 else []):
            a, b = eo[mo], er[mr]
            m = min(a.shape[0], b.shape[0])
            if a.shape[0] != b.shape[0]:
                say("    %s: ours %d rows, reference %d: the first %d of each" % (label, a.shape[0], b.shape[0], m))
            tag[key] = group(label, a[:m], b[:m])
        res["by_tag_order"] = tag
        use, how = tag, "by tag order"
    res.update(how=how, tag1=use["tag1"]["pcc"], other=use["other"]["pcc"])
    return res


def quantity(name, o, r):
    """One quantity of one forward against the reference's: per latent frame, the three spans, relative rms."""
    if o is None or r is None:
        say("  %-10s n/a" % name)
        return None
    f = rowpcc(o.reshape(NF, -1), r.reshape(NF, -1)).tolist()
    q = {
        "frames": f,
        "mean": [sum(f[a:b]) / (b - a) for a, b in SPANS],
        "all": pcc(o, r),
        "pooled": [pcc(span(o, s), span(r, s)) for s in SPANS],
        "relrms_mid": relrms(span(o, MID), span(r, MID)),
    }
    say(
        "  %-10s mean of frames %s; pooled %s; all rows %s; relative rms 12-42 %s"
        % (name, three(q["mean"]), three(q["pooled"]), fmt(q["all"]), fmt(q["relrms_mid"]))
    )
    say("  %-10s frames %s" % ("", "  ".join("%d: %s" % (i, fmt(f[i])) for i in SHOW)))
    return q


def audio(name, t, r, signed):
    """Whole-tensor PCC of an audio tensor, matched to the reference's shape."""
    if t is None or r is None:
        say("  audio %s: n/a (%s)" % (name, "not in our dump" if t is None else "not in the reference"))
        return None
    r = r.reshape(-1, r.shape[-1])
    n, w = r.shape
    if t.numel() == r.numel():
        a, how = t.reshape(n, w), "same size"
    elif t.dim() and t.shape[-1] == w and t.numel() > r.numel():
        a2 = t.reshape(-1, w)
        c = {"first": a2[:n], "last": a2[-n:]}
        k = max(c, key=lambda q: abs(pcc(c[q], r)) if pcc(c[q], r) == pcc(c[q], r) else -1.0)
        a, how = c[k], "the %s %d of our %d rows" % (k, n, a2.shape[0])
    else:
        say(
            "  audio %s: our shape %s cannot be matched to the reference's %s: skipped" % (name, tuple(t.shape), (n, w))
        )
        return None
    c = pcc(a, r)
    sign = -1 if signed and c < 0 else 1
    q = {"pcc": c * sign, "sign": sign, "relrms": relrms(a * sign, r), "how": how}
    say(
        "  audio %s: PCC %s, relative rms %s (%s%s)"
        % (name, fmt(q["pcc"]), fmt(q["relrms"]), how, ", sign %+d applied" % sign if signed else "")
    )
    return q


def off_project_host():
    """Coordinator update of 13:20 EST 12-09: no CPU step of this task on the project host; chain1663c.sh runs the
    compare on the lane host under its lock."""
    import socket

    if socket.gethostname().split(".")[0] == "g15blx04" and os.environ.get("T1663_CMP_ON_PROJECT_HOST") != "1":
        sys.exit("cmp1663: not on the project host (update of 13:20 EST 12-09): chain1663c.sh runs it on the lane host")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    off_project_host()
    O, R = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
    out_json = os.path.join(os.path.dirname(os.path.abspath(O)), "cmp1663.json")
    say("ours: %s\nreference: %s" % (O, R))

    say("\n== 1. noise gate (arm.json against the twin of task 1524 and the reference's record.json)")
    arm, rec = load(O, "arm.json", True), load(R, "record.json", True)
    arm, rec = (arm if isinstance(arm, dict) else None), (rec if isinstance(rec, dict) else None)
    OUT["noise"] = noise_gate(arm, rec)
    if OUT["noise"]["status"] == "mismatch":
        OUT["first"] = "NOISE: MISMATCH"
        write(out_json)
        sys.exit(3)

    ref = []
    for k in range(4):
        f = load(R, "forward%02d.pt" % k)
        e = {q: pick(f, q) for q in ("xa", "va", "timestep")}
        for q in ("x", "v"):
            t = pick(f, q)
            t = t.reshape(-1, W) if t is not None and t.shape[-1] == W and t.numel() >= TGT * W else None
            e[q] = None if t is None else t[-TGT:]
            if q == "x":
                e["pic"] = t[:PIC] if t is not None and t.shape[0] == PIC + TGT else None
        ref.append(e)
    rfin = tensor(load(R, "final-latent-video.pt"))
    rfin = (
        rfin.reshape(-1, W)[-TGT:] if rfin is not None and rfin.numel() >= TGT * W and rfin.numel() % W == 0 else None
    )

    lists = [
        s
        for s in ((rec or {}).get("video_sigmas"), (arm or {}).get("video_sigmas"))
        if isinstance(s, list) and len(s) == 5
    ]
    if lists:
        sig = [float(v) for v in lists[0]]
        if len(lists) == 2 and max(abs(float(a) - float(b)) for a, b in zip(*lists)) > 1e-4:
            say("VIDEO SIGMAS DIFFER: reference %s, ours %s (the reference's are used)" % (lists[0], lists[1]))
            flag("video sigmas differ")
    else:
        sig = [1.0 - float(e["timestep"].flatten()[0]) if e["timestep"] is not None else NAN for e in ref] + [0.0]
    for name in ("audio_sigmas",):
        a, b = (rec or {}).get(name), (arm or {}).get(name)
        if (
            isinstance(a, list)
            and isinstance(b, list)
            and (len(a) != len(b) or max(abs(float(p) - float(q)) for p, q in zip(a, b)) > 1e-4)
        ):
            say("AUDIO SIGMAS DIFFER: reference %s, ours %s" % (a, b))
            flag("audio sigmas differ")
    saved = [1.0 - float(e["timestep"].flatten()[0]) if e["timestep"] is not None else None for e in ref]
    say(
        "video sigmas used: %s; 1 - the reference's saved time per forward: %s"
        % (" ".join("%.6f" % s for s in sig), " ".join(fmt(s, 6) for s in saved))
    )
    OUT["sigmas"] = sig

    say("\n== 2. our x00 against the reference's forward00 x (target rows): the noise by tensor")
    xs, pics, dumps, al = [None] * 5, [None] * 4, [None] * 4, {}
    OUT["align"] = al

    def state(k):
        dumps[k] = load(O, "x%02d.pt" % k)
        t = pick(dumps[k], "x") if isinstance(dumps[k], dict) else tensor(dumps[k])
        xs[k], pics[k], al["x%02d" % k] = align("x%02d" % k, t, ref[k]["x"], False)

    state(0)
    c00 = NAN
    if xs[0] is not None:
        c00 = pcc(xs[0], ref[0]["x"])
        say(
            "NOISE: x00 tensor PCC %.6f, rms difference %.5f (reference rms %.4f)"
            % (c00, rms(xs[0] - ref[0]["x"]), rms(ref[0]["x"]))
        )
        if not c00 >= 0.999:
            say("NOISE: x00 differs (PCC under 0.999): everything below is flagged")
            flag("x00 differs")
    else:
        say("NOISE: x00 not compared by tensor")
        flag("x00 not compared")
    OUT["x00"] = {"pcc": c00}

    say("\n== 3. encoder output (text-state.pt)")
    OUT["encoder"] = enc = encoder(O, R)

    say("\n== 4. per forward, ours against the reference, per latent frame (72 x 1008 rows)")
    say(
        "   per quantity: the mean of the per-frame PCCs over latent frames 0-3 / 12-42 / 68-71; the PCC of the pooled rows\n"
        "   of the same spans; the PCC of all target rows; rms(ours - reference) / rms(reference) over frames 12-42"
    )
    for k in range(1, 4):
        state(k)
    rows = load(O, "rows.pt")
    t = pick(rows, "rows") if isinstance(rows, dict) else tensor(rows)
    nc = rows.get("num_condition_video_rows") if isinstance(rows, dict) else None
    if t is not None and t.shape[-1] == W and isinstance(nc, int) and t.reshape(-1, W).shape[0] - nc == TGT:
        xs[4] = t.reshape(-1, W)[nc:]
        say("  rows.pt: shape %s, %d condition rows first, %d target rows" % (tuple(t.shape), nc, TGT))
    else:
        xs[4], _, al["rows"] = align("rows.pt", t, rfin if rfin is not None else ref[3]["x"], False)

    OUT["forwards"], table = [], []
    for k in range(4):
        r, ds = ref[k], sig[k] - sig[k + 1]
        say(
            "\nforward %d (files %02d; sigma %.6f, next %.6f, difference %.6f)%s"
            % (
                k + 1,
                k,
                sig[k],
                sig[k + 1],
                ds,
                (
                    "; our step %s" % brief(dumps[k].get("step"))
                    if isinstance(dumps[k], dict) and "step" in dumps[k]
                    else ""
                ),
            )
        )
        vf = load(O, "v%02d.pt" % k)
        vt = pick(vf, "v") if isinstance(vf, dict) else tensor(vf)
        vd, _, al["v%02d" % k] = align("v%02d" % k, vt, r["v"], True) if vf is not None else (None, None, None)
        if isinstance(vf, dict) and ("traced" in vf or "inputs" in vf):
            say(("  v%02d: traced %s; inputs %s" % (k, brief(vf.get("traced")), brief(vf.get("inputs"))))[:300])
        dv = (xs[k + 1] - xs[k]) / ds if xs[k] is not None and xs[k + 1] is not None and ds == ds and ds != 0 else None
        rnext = ref[k + 1]["x"] if k < 3 else rfin
        if r["x"] is not None and r["v"] is not None and rnext is not None and ds == ds and ds != 0:
            rdv = (rnext - r["x"]) / ds
            say(
                "  the reference's own derived v against its v: PCC %.6f, relative rms %.6f (the formula's check)"
                % (pcc(rdv, r["v"]), relrms(rdv, r["v"]))
            )
        vuse, src = (vd, "dumped") if vd is not None else (dv, "derived")
        po = xs[k] + sig[k] * vuse if xs[k] is not None and vuse is not None else None
        pr = r["x"] + sig[k] * r["v"] if r["x"] is not None and r["v"] is not None else None
        fw = {
            "k": k,
            "sigma": sig[k],
            "v_used": src if vuse is not None else None,
            "x": quantity("x", xs[k], r["x"]),
            "v": quantity("v dumped", vd, r["v"]),
            "dv": quantity("v derived", dv, r["v"]),
        }
        if vd is not None and dv is not None:
            fw["v_vs_dv"] = c = {
                "pcc": pcc(vd, dv),
                "relrms": relrms(vd, dv),
                "pcc_mid": pcc(span(vd, MID), span(dv, MID)),
                "relrms_mid": relrms(span(vd, MID), span(dv, MID)),
            }
            say(
                "  our dumped v against our derived v (the dump and the bf16 state update; the states' rounding is divided "
                "by %.3f): PCC %s, relative rms %s; frames 12-42: PCC %s, relative rms %s"
                % (ds, fmt(c["pcc"]), fmt(c["relrms"]), fmt(c["pcc_mid"]), fmt(c["relrms_mid"]))
            )
        fw["p"] = quantity("p=x+s*v", po, pr)
        if po is not None:
            say("  %-10s uses our %s v" % ("", src))
        if pics[k] is not None and r["pic"] is not None:
            fw["pictures"] = c = {
                "pcc": [pcc(pics[k][i * PER : (i + 1) * PER], r["pic"][i * PER : (i + 1) * PER]) for i in (0, 1)],
                "relrms": relrms(pics[k], r["pic"]),
            }
            say(
                "  x picture rows (first %d): PCC first %s, last %s; relative rms %s"
                % (PIC, fmt(c["pcc"][0]), fmt(c["pcc"][1]), fmt(c["relrms"]))
            )
        else:
            say("  x picture rows: %s" % ("our dump does not hold them" if xs[k] is not None else "n/a"))
        fw["xa"] = audio("xa", pick(dumps[k], "xa"), r["xa"], False)
        fw["va"] = audio("va", pick(vf, "va"), r["va"], True)
        mid = lambda a, b: pcc(span(a, MID), span(b, MID)) if a is not None and b is not None else NAN
        table.append(
            {
                "k": k,
                "x": mid(xs[k], r["x"]),
                "v": mid(vd, r["v"]),
                "dv": mid(dv, r["v"]),
                "p": mid(po, pr),
                "v_used": mid(vuse, r["v"]),
                "v_source": src if vuse is not None else None,
                "ref_p_ref_final": mid(pr, rfin),
                "our_p_our_final": mid(po, xs[4]),
            }
        )
        OUT["forwards"].append(fw)

    say("\nfinal latent (rows.pt target rows against the reference's final-latent-video.pt):")
    OUT["final"] = fin = quantity("final", xs[4], rfin)

    say("\n== 5. loss per forward: PCC of the pooled rows of latent frames 12-42")
    say("   forward   x ours/ref   v dumped   v derived   p ours/ref | ref p / ref final   our p / our final")
    for t in table:
        say(
            "   %d (%02d)    %-10s   %-8s   %-9s   %-10s | %-17s   %s"
            % (
                t["k"] + 1,
                t["k"],
                fmt(t["x"]),
                fmt(t["v"]),
                fmt(t["dv"]),
                fmt(t["p"]),
                fmt(t["ref_p_ref_final"]),
                fmt(t["our_p_our_final"]),
            )
        )
    if fin:
        say("   final     %s   (0-3 / 12-42 / 68-71: %s)" % (fmt(fin["pooled"][1]), three(fin["pooled"])))
    OUT["table"] = table

    low = lambda v, lim: v is not None and v == v and v < lim
    high = lambda v, lim: v is not None and v == v and v >= lim
    e1, e0 = enc.get("tag1"), enc.get("other")
    if low(e1, 0.98) or low(e0, 0.98):
        where = "encoder output"
    elif high(c00, 0.999) and low(table[0]["v_used"], 0.95):
        where = "forward 1 output (v00)"
    else:
        k = next((t["k"] for t in table if low(t["v_used"], 0.95) and high(t["x"], 0.98)), None)
        where = "forward %d output (v%02d)" % (k + 1, k) if k is not None else "not found by these thresholds"
    src = sorted({t["v_source"] for t in table if t["v_source"]})
    gone = [f[8:] for f in OUT["flags"] if f.startswith("missing ")]
    flags = [f for f in OUT["flags"] if not f.startswith("missing ")] + (["missing " + ", ".join(gone)] if gone else [])
    signs = sorted({"%+d" % al[q]["sign"] for q in al if q.startswith("v") and al[q]})
    line = (
        "FIRST: %s | encoder PCC (%s) tag-1 %s, other %s | x00 PCC %s | PCC(12-42) x / v %s/ v derived: %s | final %s%s"
        % (
            where,
            enc.get("how", "not compared"),
            fmt(e1),
            fmt(e0),
            fmt(c00, 5),
            "(%s, sign %s) " % ("+".join(src) or "none", ",".join(signs) or "n/a"),
            ", ".join(
                "f%d %s/%s/%s" % (t["k"] + 1, fmt(t["x"], 3), fmt(t["v_used"], 3), fmt(t["dv"], 3)) for t in table
            ),
            fmt(fin["pooled"][1], 3) if fin else "n/a",
            " | flags: " + "; ".join(flags) if flags else "",
        )
    )
    OUT["where"], OUT["first"] = where, line[:600]
    say()
    write(out_json)
    say(line[:600])
    sys.exit(0)


if __name__ == "__main__":
    main()
