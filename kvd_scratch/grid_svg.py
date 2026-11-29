"""Core-role grid figures from KVDMAP lines (sparse_kv_dispatch placement, chip (0,0))."""
import re, html as H

DIRS = {0: "+X", 1: "−X", 2: "+Y", 3: "−Y"}
ROLE_CLS = {"T": "g-tx", "H": "g-hlp", "W": "g-wk", "P": "g-pl", "U": "g-idle", "S": "g-sdpa", "": "g-free"}


def parse(line):
    m = re.search(
        r"KVDMAP grid \{\[(\d+)-(\d+) - (\d+)-(\d+)\]\} chip MeshCoordinate\(\[(\d+), (\d+)\]\) K (\d+) lanes (\d+) roles(.*?) \(sparse",
        line,
    )
    if not m:
        return None
    x0, y0, x1, y1, cr, cc, K, lanes = map(int, m.groups()[:8])
    roles, eth = {}, {}
    for tok in m.group(9).split():
        tag, xy = tok.split(":")
        x, y = map(int, xy.split(","))
        if tag[0] == "E":
            eth[(int(tag[1]), int(tag[2]))] = (x, y)
        elif tag[0] == "U":
            roles.setdefault((x, y), ("U", "other chips' port core"))
        elif tag[0] == "T":
            roles[(x, y)] = ("T", f"TX {DIRS[int(tag[1])]} link {tag[2]}")
        elif tag[0] == "H":
            roles[(x, y)] = ("H", f"helper {DIRS[int(tag[1])]} link {tag[2]}")
        elif tag[0] == "W":
            roles[(x, y)] = ("W", f"worker from {DIRS[int(tag[1])]} link {tag[2]} #{tag[3]}")
        elif tag[0] == "P":
            prev = roles.get((x, y))
            if prev and prev[0] == "W":
                roles[(x, y)] = (
                    "W",
                    "unified core: " + prev[1].replace("worker ", "lands ") + " · forwards · own rows",
                )
            else:
                roles[(x, y)] = ("P", "2 planners (BRISC + NCRISC)") if prev and prev[0] == "P" else ("P", "planner")
    return dict(grid=(x0, y0, x1, y1), chip=(cr, cc), K=K, lanes=lanes, roles=roles, eth=eth)


def label(role, desc):
    if role == "T":
        d = desc.split()[1]
        l = desc.split()[-1]
        return ("TX", f"{d}·{l}")
    if role == "W":
        parts = desc.split()
        return ("W", f"{parts[2]}·{parts[4]}")
    if role == "H":
        d = desc.split()[1]
        l = desc.split()[-1]
        return ("H", f"{d}·{l}")
    if role == "P":
        return ("P×2", "") if desc.startswith("2 planners") else ("P", "")
    if role == "U":
        return ("·", "")
    return ("", "")


def parse_pl(lines, grid):
    """KVDPL lines of chip (0,0) on this grid: port -> (closest worker, tx, tx hops, worker hops)."""
    out = {}
    g = "{[%d-%d - %d-%d]}" % grid
    for l in lines:
        if "KVDPL" not in l or g not in l or "[0, 0]" not in l:
            continue
        m = re.search(
            r"d(\d) l(\d): eth \S+ closest worker (\d+)-(\d+) \((\d+) hops\) \| tx (\d+)-(\d+) \((\d+) hops\)(.*?) \(sparse",
            l,
        )
        if m:
            d, li, cx, cy, ch, tx, ty, th = map(int, m.groups()[:8])
            wh = [int(x) for x in re.findall(r"\((\d+)\)", m.group(9))]
            out[(d, li)] = ((cx, cy), (tx, ty), th, wh)
    return out


def svg(mp, sdpa_cols=None, gx=12, gy=10, title="", pl=None, sdpa=None):
    c, g, ox, oy = 56, 4, 34, 26
    W, Hh = ox + gx * (c + g) + 10, oy + gy * (c + g) + 46
    out = [f'<text x="{ox}" y="16" font-size="12" font-weight="600">{H.escape(title)}</text>']
    for x in range(gx):
        out.append(
            f'<text x="{ox + x * (c + g) + c / 2}" y="{oy - 4}" font-size="9.5" text-anchor="middle" class="t-m">{x}</text>'
        )
    for y in range(gy):
        out.append(
            f'<text x="{ox - 6}" y="{oy + y * (c + g) + c / 2 + 3}" font-size="9.5" text-anchor="end" class="t-m">{y}</text>'
        )
    x0, y0, x1, y1 = mp["grid"]
    counts = {}
    for y in range(gy):
        for x in range(gx):
            in_grid = x0 <= x <= x1 and y0 <= y <= y1
            role, desc = mp["roles"].get((x, y), ("", "free core of the op's grid" if in_grid else ""))
            if not role and not in_grid:
                in_sdpa = sdpa(x, y) if sdpa else (sdpa_cols and x < sdpa_cols)
                role, desc = ("S", "sparse SDPA") if in_sdpa else ("", "not used")
            counts[role] = counts.get(role, 0) + 1
            px, py = ox + x * (c + g), oy + y * (c + g)
            cls = ROLE_CLS.get(role, "g-free") + ("" if in_grid or role == "S" else " g-out")
            out.append(
                f'<rect x="{px}" y="{py}" width="{c}" height="{c}" rx="4" class="{cls}"><title>({x},{y}) {H.escape(desc)}</title></rect>'
            )
            a, b = label(role, desc)
            if role == "S":
                a = "SDPA"
            if a:
                out.append(
                    f'<text x="{px + c / 2}" y="{py + (24 if b else 33)}" font-size="{12 if not b else 11}" font-weight="600" text-anchor="middle" class="g-lbl">{H.escape(a)}</text>'
                )
            if b:
                out.append(
                    f'<text x="{px + c / 2}" y="{py + 41}" font-size="9.5" text-anchor="middle" class="g-lbl">{H.escape(b)}</text>'
                )
    # each port: its Ethernet core's nearest worker (ring) and a line to the TX serving it, with the hops
    for (d, li), (cl, tx, th, wh) in sorted((pl or {}).items()):
        cxp, cyp = ox + cl[0] * (c + g) + c / 2, oy + cl[1] * (c + g) + c / 2
        txp, typ = ox + tx[0] * (c + g) + c / 2, oy + tx[1] * (c + g) + c / 2
        bad = th > 4
        lc, tc = ("g-link-bad", "t-hot") if bad else ("g-link", "t-now")
        out.append(f'<circle cx="{cxp}" cy="{cyp}" r="{c / 2 - 3}" class="g-eth"/>')
        if cl != tx:
            out.append(f'<line x1="{cxp}" y1="{cyp}" x2="{txp}" y2="{typ}" class="{lc}"/>')
        out.append(
            f'<text x="{txp + c / 2 - 3}" y="{typ - c / 2 + 11}" font-size="9.5" font-weight="600" text-anchor="end" class="{tc}">{th}h</text>'
        )
    # grid outline
    out.append(
        f'<rect x="{ox + x0 * (c + g) - 3}" y="{oy + y0 * (c + g) - 3}" width="{(x1 - x0 + 1) * (c + g) + 2}" height="{(y1 - y0 + 1) * (c + g) + 2}" rx="6" class="g-box"/>'
    )
    if pl:
        ths = [v[2] for v in pl.values()]
        whs = [h for v in pl.values() for h in v[3]]
        out.append(
            f'<text x="{ox}" y="{Hh - 22}" font-size="11" class="t-m">Ethernet → TX hops: {", ".join(str(t) for t in ths)} (max {max(ths)}) · workers max {max(whs) if whs else "–"} hops</text>'
        )
    npl = sum(2 if d.startswith("2 planners") else 1 for r, d in mp["roles"].values() if r == "P")
    summ = f"op grid {(x1 - x0 + 1) * (y1 - y0 + 1)} cores · TX {counts.get('T', 0)} · helpers {counts.get('H', 0)} · workers {counts.get('W', 0)} (K {mp['K']}) · planners {npl} on {counts.get('P', 0)} cores · other chips' ports {counts.get('U', 0)}"
    if not counts.get("P", 0):
        summ = f"op grid {(x1 - x0 + 1) * (y1 - y0 + 1)} cores · port cores {counts.get('T', 0)} · unified cores {counts.get('W', 0)} ({mp['K']} per port) · unused {(x1 - x0 + 1) * (y1 - y0 + 1) - counts.get('T', 0) - counts.get('W', 0)}"
    out.append(f'<text x="{ox}" y="{Hh - 8}" font-size="11" class="t-m">{H.escape(summ)}</text>')
    return f'<svg viewBox="0 0 {W} {Hh}" width="{W}" style="max-width:100%;height:auto" role="img" aria-label="{H.escape(title)}">{"".join(out)}</svg>'
