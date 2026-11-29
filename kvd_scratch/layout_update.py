import re, sys

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
sys.path.insert(0, S)
import grid_svg

FIGS = [
    (
        "oc2.log",
        "Beside SDPA: top 3 rows, 8 port + 24 unified cores, per-chip placement",
        (0, 0, 11, 2),
        3,
        lambda x, y: y >= 3,
    ),
    ("oc2.log", "Top 4 rows (fastest alone), 8 port + 24 unified cores", (0, 0, 11, 3), 3, lambda x, y: y >= 4),
]
out = []
for log, title, grid, K, sdpa in FIGS:
    alll = open(f"{S}/{log}", errors="replace").read().splitlines()
    for l in alll:
        if "KVDMAP" in l and "[0, 0]" in l:
            mp = grid_svg.parse(l)
            if mp and mp["grid"] == grid and mp["K"] == K:
                out.append(
                    f'<div class="panel scroll">{grid_svg.svg(mp, title=title, pl=grid_svg.parse_pl(alll, grid), sdpa=sdpa)}</div>'
                )
                break
html = open(f"{S}/glm_kv_dispatch.html").read()
html = re.sub(
    r"<!--LAYOUT-->.*?<!--/LAYOUT-->",
    lambda _: '<!--LAYOUT--><div class="grid3">' + "".join(out) + "</div><!--/LAYOUT-->",
    html,
    flags=re.S,
)
html = re.sub(r"<!--OLDLAYOUT-->.*?<!--/OLDLAYOUT-->", "", html, flags=re.S)
open(f"{S}/glm_kv_dispatch.html", "w").write(html)
print("figs", len(out))
