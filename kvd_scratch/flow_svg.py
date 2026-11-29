"""Static SVG op-flow graphs (before vs now per op) from build_artifact's DATA['og']."""
import html as H

STAGE_LABEL = {
    "q_a": "q_a + norm",
    "indexer": "indexer",
    "q stem": "q stem",
    "kv stem": "kv stem + cache write",
    "topk||gather": "top-k ∥ KV gather",
    "plan": "plan",
    "KV rows": "KV rows (rest, before SDPA)",
    "attention||presend": "SDPA ∥ pre-send",
    "attention": "SDPA epilogue",
    "o_proj": "o_proj",
    "other": "other",
}
SIDE = {
    "topk": ("top-k", "topk_large_indices"),
    "gather": ("KV gather", "high_bw_all_gather (whole prefix)"),
    "attention": ("sparse SDPA", "sparse_sdpa"),
    "presend": ("pre-send, next layer's prefix rows", None),
}


def key(o):
    return "R:" + o["region"] if o.get("region") else o["op"] + "@" + o["fn"]


def align(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if key(a[i]) == key(b[j]) else max(dp[i + 1][j], dp[i][j + 1])
    rows, i, j = [], 0, 0
    while i < n or j < m:
        if i < n and j < m and key(a[i]) == key(b[j]):
            rows.append((a[i], b[j]))
            i += 1
            j += 1
        elif j >= m or (i < n and dp[i + 1][j] >= dp[i][j + 1]):
            rows.append((a[i], None))
            i += 1
        else:
            rows.append((None, b[j]))
            j += 1
    return rows


def f(us):
    return "–" if us is None else (f"{us:.1f}" if us < 10 else f"{us:.0f}")


def cls(b, n):
    if b is None or n is None:
        return "fl-only"
    if n - b > max(5, 0.1 * b):
        return "fl-slow"
    if b - n > max(5, 0.1 * b):
        return "fl-fast"
    return ""


def delta(b, n):
    if b is None or n is None:
        return ""
    d = n - b
    c = "t-hot" if d > max(5, 0.1 * b) else "t-now" if -d > max(5, 0.1 * b) else "t-m"
    return f'<tspan class="{c}"> ({"+" if d >= 0 else "−"}{f(abs(d))})</tspan>'


def flow(layer):
    B, N = (layer.get("before") or {}).get("ops", []), (layer.get("now") or {}).get("ops", [])
    innerB = (layer.get("before") or {}).get("inner", {})
    innerN = (layer.get("now") or {}).get("inner", {})
    rows = align(B, N)
    W, cx, nw, nh, gap, LX = 820, 470, 330, 46, 22, 0
    out, y, prev_stage, sb, sn = [], 10, None, 0.0, 0.0
    out.append('<text x="%d" y="%d" class="t-m" font-size="11">input (hidden states)</text>' % (cx - 50, y + 10))
    y += 18
    last_bottom = y

    def edge(y1, y2, x1=cx, x2=cx):
        out.append(
            f'<path d="M{x1},{y1} C{x1},{(y1 + y2) / 2} {x2},{(y1 + y2) / 2} {x2},{y2 - 3}" class="fl-edge" marker-end="url(#fl-ah)"/>'
        )

    for b, n in rows:
        o = b or n
        st = o.get("region") or o["stage"]
        if st != prev_stage:
            out.append(
                f'<text x="{LX}" y="{y + 16}" font-size="10.5" class="t-m" font-weight="600" letter-spacing="0.05em">{H.escape(STAGE_LABEL.get(st, st).upper())}</text>'
            )
            prev_stage = st
        if o.get("region"):
            g = o["region"]
            sides = [s for s, _ in o["sides"]]
            sw, sx = 300, [cx - 160, cx + 160]
            # fork
            for k, s in enumerate(sides):
                edge(last_bottom, y + 4, cx, sx[k])
            ytop = y + 4
            for k, s in enumerate(sides):
                bs = next((u for nm, u in (b or {}).get("sides", []) if nm == s), None) if b else None
                ns = next((u for nm, u in (n or {}).get("sides", []) if nm == s), None) if n else None
                label, opn = SIDE.get(s, (s, s))
                if s == "presend":
                    pb = [x for x in innerB.get(g, []) if x != "sparse_sdpa"]
                    pn = [x for x in innerN.get(g, []) if x != "sparse_sdpa"]
                    opn = f"{pb[0] if pb else '?'} → {pn[0] if pn else '?'}"
                x0 = sx[k] - sw / 2
                out.append(
                    f'<rect x="{x0}" y="{ytop}" width="{sw}" height="{nh + 14}" rx="6" class="fl-node {cls(bs, ns)}"/>'
                )
                out.append(
                    f'<text x="{x0 + 10}" y="{ytop + 16}" font-size="12" font-weight="600">{H.escape(label)}</text>'
                )
                out.append(
                    f'<text x="{x0 + 10}" y="{ytop + 30}" font-size="10" class="t-m">{H.escape(opn)} · alone</text>'
                )
                out.append(
                    f'<text x="{x0 + 10}" y="{ytop + 48}" font-size="11.5"><tspan class="t-b">{f(bs)}</tspan> → <tspan class="t-n">{f(ns)}</tspan> µs{delta(bs, ns)}</text>'
                )
            ybot = ytop + nh + 14
            # join
            jy = ybot + 22
            for k in range(len(sides)):
                edge(ybot, jy, sx[k], cx)
            bu, nu = (b or {}).get("us"), (n or {}).get("us")
            out.append(f'<rect x="{cx - 150}" y="{jy}" width="300" height="34" rx="17" class="fl-join {cls(bu, nu)}"/>')
            out.append(
                f'<text x="{cx}" y="{jy + 21}" font-size="11.5" text-anchor="middle">together <tspan class="t-b">{f(bu)}</tspan> → <tspan class="t-n">{f(nu)}</tspan> µs{delta(bu, nu)}</text>'
            )
            sb += bu or 0
            sn += nu or 0
            last_bottom = jy + 34
            y = last_bottom + gap
            continue
        bu, nu = (b or {}).get("us"), (n or {}).get("us")
        edge(last_bottom, y)
        x0 = cx - nw / 2
        tag = "" if b and n else (" · before only" if b else " · now only")
        out.append(f'<rect x="{x0}" y="{y}" width="{nw}" height="{nh}" rx="6" class="fl-node {cls(bu, nu)}"/>')
        out.append(f'<text x="{x0 + 10}" y="{y + 18}" font-size="12" font-weight="600">{H.escape(o["op"])}</text>')
        out.append(f'<text x="{x0 + 10}" y="{y + 36}" font-size="10" class="t-m">{H.escape(o["fn"] + tag)}</text>')
        out.append(
            f'<text x="{x0 + nw - 10}" y="{y + 18}" font-size="11.5" text-anchor="end"><tspan class="t-b">{f(bu)}</tspan> → <tspan class="t-n">{f(nu)}</tspan></text>'
        )
        if b and n:
            out.append(
                f'<text x="{x0 + nw - 10}" y="{y + 36}" font-size="10.5" text-anchor="end">{delta(bu, nu).replace(" (", "(")}</text>'
            )
        sb += bu or 0
        sn += nu or 0
        last_bottom = y + nh
        y = last_bottom + gap
    edge(last_bottom, y + 6)
    fb, fn_ = (layer.get("before") or {}).get("fwd"), (layer.get("now") or {}).get("fwd")
    out.append(
        f'<text x="{cx}" y="{y + 22}" font-size="12.5" font-weight="600" text-anchor="middle">output · sum of ops <tspan class="t-b">{f(sb)}</tspan> → <tspan class="t-n">{f(sn)}</tspan> µs{delta(sb, sn)}</text>'
    )
    out.append(
        f'<text x="{cx}" y="{y + 40}" font-size="12.5" font-weight="600" text-anchor="middle">traced forward <tspan class="t-b">{f(fb)}</tspan> → <tspan class="t-n">{f(fn_)}</tspan> µs{delta(fb, fn_)}</text>'
    )
    h = y + 52
    defs = '<defs><marker id="fl-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="fl-arrow"/></marker></defs>'
    return f'<svg viewBox="0 0 {W} {h}" width="{W}" style="max-width:100%;min-width:640px;height:auto" role="img" aria-label="Op flow graph">{defs}{"".join(out)}</svg>'


def section(og):
    if not og:
        return '<p class="note">Op-graph runs in progress.</p>'
    items, first = [], True
    tabs = []
    for mesh, cases in og.items():
        for case, layers in cases.items():
            for lname in ("shared", "full"):
                if lname not in layers:
                    continue
                k = f"{mesh} · {case} · {lname} layer"
                tabs.append(k)
                items.append(
                    f'<div class="fl-item" data-k="{H.escape(k)}"{"" if first else " hidden"}>{flow(layers[lname])}</div>'
                )
                first = False
    btns = "".join(
        f'<button type="button" aria-pressed="{"true" if i == 0 else "false"}" data-k="{H.escape(k)}">{H.escape(k.replace("Galaxy ", ""))}</button>'
        for i, k in enumerate(tabs)
    )
    return f'<div class="tabs" id="fl-tabs">{btns}</div><div class="panel scroll" id="fl-graphs">{"".join(items)}</div>'
