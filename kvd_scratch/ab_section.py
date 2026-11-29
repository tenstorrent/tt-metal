import csv, re

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
import sys

rows = list(csv.DictReader(open(f"{S}/" + (sys.argv[1] if len(sys.argv) > 1 else "ab.csv"))))
meshes = ["8x4", "carve", "stage"]
mname = {"8x4": "8x4", "carve": "4x4 carve", "stage": "4x4 stage"}


def key(r):
    kind = "shared" if "no_indexer" in r["case"] else "full"
    if r["test"].startswith("gate"):
        return ("gate", kind, r["length"])
    return ("real", kind, r["layer"], r["length"])


for mode in ("traced", "untraced"):
    pass


def table(mode):
    d = {}
    for r in rows:
        if not r["test"].endswith(mode):
            continue
        d.setdefault(key(r), {})[r["mesh"]] = r
    order = []
    for kind in ("shared", "full"):
        for sc in ("warm", "long"):
            order.append(("gate", kind, sc))
        for layer in ("L42-max", "L58-median"):
            for ln in ("64k", "128k", "256k", "512k"):
                order.append(("real", kind, layer, ln))
    out = [
        '<table><tr><th class="l">layer</th><th class="l">case</th>'
        + "".join(f"<th>{mname[m]} main</th><th>new</th><th>ratio</th>" for m in meshes)
        + "</tr>"
    ]
    for k in order:
        if k not in d:
            continue
        case = f"gate {k[2]}" if k[0] == "gate" else f"{k[2]} {k[3].upper()}"
        cells = ""
        for m in meshes:
            r = d[k].get(m)
            if not r:
                cells += "<td></td><td></td><td></td>"
                continue
            q = float(r["ratio"])
            cls = "win" if q < 0.99 else ("even" if q <= 1.005 else "loss")
            cells += f'<td>{float(r["main_ms"]):.3f}</td><td><b>{float(r["new_ms"]):.3f}</b></td><td><span class="pill {cls}">{q:.3f}</span></td>'
        out.append(f'<tr><td class="l">{k[1]}</td><td class="l">{case}</td>{cells}</tr>')
    out.append("</table>")
    return "".join(out)


sec = f"""<section id="state">
    <div class="eyebrow">State now</div>
    <h2>Every sparse-MLA perf case, new vs clean main</h2>
    <p>Commit 2b1e39f73d6 (top2_c10 split + plan op on 5 RISCs) (dispatch: rows 0-1 + columns 10-11, 8 port + 24 unified cores; SDPA: columns 0-9 of rows 2-9, 80 cores) against clean main (push / gather), ms per layer.
      Gate cases: test_sparse_mla_perf (warm 51K, long 512K cache). Real data: the 517K-token prompt, L42 (most distinct
      rows) and L58 (median), 64K-512K. One run per case per arm.</p>
    <div class="panel scroll"><h3 style="margin-bottom:8px">Traced</h3>{table("traced")}</div>
    <details class="panel scroll"><summary>Untraced (fastest of 10)</summary>{table("untraced")}</details>
    <dl class="kv">
      <dt>result</dt><dd>Traced, new ≤ main on every case on all three meshes: full layer 0.84-0.993, shared layer 0.67-0.997, gates 0.94-0.99.</dd>
      <dt>untraced</dt><dd>A few shared-layer cases 1.00-1.01, and stage L58 256K at 1.086 (being checked: host enqueue). Gates and the model run traced.</dd>
      <dt>checks</dt><dd>Op exactness green on 8x4 (all fabrics), the 4x4 carve and the 4x4 stage. Layer outputs bit-exact vs main's push on all 32 chips (SDPA now splits 160 query rows over 80 cores like the push's grid). Dispatch bit-exact run to run.</dd>
    </dl>
  </section>"""
h = open(f"{S}/glm_kv_dispatch.html").read()
h, n = re.subn(r'<section id="state">.*?</section>', lambda _: sec, h, count=1, flags=re.S)
assert n == 1
open(f"{S}/glm_kv_dispatch.html", "w").write(h)
print("ok")
