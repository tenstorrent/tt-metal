# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Paper audit (no device) for the matvec owner-state hazard (doc/MK_DESIGN.md, rpb 4): per reader of each layer /
head program, an owner add followed by >= 1 complete-only matvec and then a matvec of another weight / output
format. Mirrors Matvec._split (nc from 4/2/1 dividing nt, first without split) and the owner rule; models the
replicated GR (x_local at B >= 8), in_proj / qkv_proj / out_proj / router, mix GR + lm_head. The PLE program and the
branch-sharded GR (GrStream(sharded=True), not the stack default) are modelled too. Usage: python tools/mv_owner_audit.py"""


def geometry(K, N, R, xg_nt=None):
    """(nc, kt, per-reader unit ranges) as Matvec._split"""
    kt, nt = K // 32, -(-N // 32)
    cands = [c for c in (4, 2, 1) if nt % c == 0 and (xg_nt is None or xg_nt % c == 0)]
    for nc in cands:
        G = nt // nc
        U = G * kt
        rng = [(r * U // R, (r + 1) * U // R) for r in range(R)]
        if not any(a % kt or b % kt for a, b in rng) or nc == 1:
            break
    return nc, kt, rng


def out_align_audit(prog, R, cap=8):
    """CB_OUT offsets (the rpb 4 cause, MK_DESIGN): one CB_OUT of `cap` pages per output dtype, shared by every matvec
    of the program; a reader pushes NC pages per segment that starts a group (complete or owner: ceil(u1 / kt) -
    ceil(u0 / kt)); an NC-page block never wraps, so a block that starts at page p with p + NC > cap is packed past
    the CB's end (an NC > 1 matvec entered at an offset not a multiple of NC). Returns [(reader, matvec, entry offset,
    nc)] for the first straddling block per reader and matvec (old code, QMK_MV_OUT_ALIGN=0)."""
    off = [dict() for _ in range(R)]
    hits = []
    for name, K, N, x, _wd, od in prog:
        nc, kt, rng = geometry(K, N, R, x)
        for r, (a, b) in enumerate(rng):
            o = off[r].get(od, 0)
            blocks = -(-b // kt) - -(-a // kt)
            for k in range(blocks):  # NC-page blocks: a block from pos p straddles the end when p + nc > cap
                p = (o + k * nc) % cap
                if p + nc > cap:
                    hits.append((r, name, o, nc))
                    break
            off[r][od] = (o + nc * blocks) % cap
    return hits


def split(K, N, R, xg_nt=None):
    kt, nt = K // 32, -(-N // 32)
    cands = [c for c in (4, 2, 1) if nt % c == 0 and (xg_nt is None or xg_nt % c == 0)]
    for nc in cands:
        G = nt // nc
        U = G * kt
        rng = [(r * U // R, (r + 1) * U // R) for r in range(R)]
        sp = any(a % kt or b % kt for a, b in rng)
        if not sp or nc == 1:
            break
    cls = []
    for a, b in rng:
        kinds, u = set(), a
        while u < b:
            g, k0 = u // kt, u % kt
            e = min(b, (g + 1) * kt)
            kinds.add("complete" if k0 == 0 and e == (g + 1) * kt else ("owner" if k0 == 0 else "contrib"))
            u = e
        cls.append(kinds)
    return cls


def gr(xl, inject=True, sh=False):
    if sh:  # branch-sharded GR (GrStream(sharded=True)): chip c W_down rows of branch c [2048, 260], W_up its 2048 cols
        return [("down", 2048, 260 if inject else 256, None, "bf16", "fp32"), ("up", 256, 2048, None, "bf16", "fp32")]
    nd = 9 if inject else 8
    down = (2048, 4 * nd * 32, nd) if xl else (8192, nd * 32 - (0 if inject else 0), None)
    if not xl and inject:
        down = (8192, 260, None)
    if not xl and not inject:
        down = (8192, 256, None)
    return [("down", *down, "bf16", "fp32"), ("up", 256, 8192, None, "bf16", "fp32")]


def layer(kind, xl, sh=False):
    p = [("attn_" + n, *a) for n, *a in gr(xl, sh=sh)]
    p.append(
        ("in_proj", 2048, 3088, None, "bf8", "fp32") if kind == "gdn" else ("qkv_proj", 2048, 3200, None, "bf8", "fp32")
    )
    p.append(("out_proj", 1024, 2048, None, "bf8", "bf16"))
    p += [("mlp_" + n, *a) for n, *a in gr(xl, sh=sh)]
    p.append(("router", 2048, 257, None, "bf16", "fp32"))
    return p


def head(xl, sh=False):
    return [("mix_" + n, *a) for n, *a in gr(xl, inject=False, sh=sh)] + [
        ("lm_head", 2048, 62080, None, "bf8", "fp32"),
        ("hd_xchg", 512, 2048, None, "bf8", "bf16"),
    ]


def ple():  # the PLE program (add_ple, glue "sfpu" default): gather (FarMatvec [512, 2048]), key [2048, 8192], value
    return [
        ("pl_gather", 512, 2048, None, "bf8", "bf16"),
        ("pl_key", 2048, 8192, None, "bf8", "fp32"),
        ("pl_val", 2048, 2048, None, "bf8", "fp32"),
    ]


def audit(prog, R):
    cls = [split(K, N, R, x) for _, K, N, x, _, _ in prog]
    hits = []
    for r in range(R):
        i = 0
        while i < len(prog):
            if "owner" in cls[i][r]:
                j = i + 1
                while j < len(prog) and cls[j][r] == {"complete"}:
                    j += 1
                if j > i + 1:  # >= 1 complete-only matvec after the owner add
                    fmt = (prog[i + 1][4], prog[i + 1][5])
                    for m in range(i + 2, len(prog)):
                        if (prog[m][4], prog[m][5]) != fmt:
                            hits.append(
                                (
                                    r,
                                    prog[i][0],
                                    [p[0] for p in prog[i + 1 : j]],
                                    prog[m][0],
                                    m < j or "owner" in cls[m][r] or "contrib" in cls[m][r],
                                )
                            )
                            break
                        if cls[m][r] != {"complete"}:
                            break
            i += 1
    return hits


for R, tag in ((24, "rpb3"), (32, "rpb4")):
    for B, xl in ((1, False), (8, True), (16, True), (32, True)):
        progs = [
            ("gdn", layer("gdn", xl)),
            ("qsa", layer("qsa", xl)),
            ("head", head(xl)),
            ("ple", ple()),
            ("gdn sh", layer("gdn", False, True)),
            ("qsa sh", layer("qsa", False, True)),
            ("head sh", head(False, True)),
        ]
        for name, prog in progs:
            h = audit(prog, R)
            print(
                f"{tag} B={B} {name:7s} x_local={int(xl)}: {len(h)} readers at risk"
                + (f": {sorted({x[0] for x in h})} e.g. {h[0][1]} -> {h[0][2]} -> {h[0][3]}" if h else "")
            )
            a_ = out_align_audit(prog, R)
            print(
                f"{tag} B={B} {name:7s} x_local={int(xl)}: CB_OUT overruns {len(a_)}"
                + (
                    f": readers {sorted({x[0] for x in a_})}, matvecs {sorted({(x[1], x[3]) for x in a_})}, "
                    f"offsets {sorted({x[2] for x in a_})}"
                    if a_
                    else ""
                )
            )
