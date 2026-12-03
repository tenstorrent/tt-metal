"""table.py: per shape group, median over ids of each sweep in results/ (ns), and vs stock."""
import json, statistics, sys, os

R = os.path.join(os.path.dirname(__file__), "..", "results")
names = sys.argv[1:] or ["stock_stock", "base_new", "ctrec_new", "rtrec_new", "ctmw_new"]
S = {n: json.load(open(f"{R}/sweep_{n}.json")) for n in names}
groups = {
    "(1,1,{2,8,16},62080)->1 row, 1940 pg": "1390 1738 1739 1740 1741 1742 1743 1744 1175 1176 1177 1178 1179 1180 1181 1182 1183 1184 1185 1186 1187 1188 1189",
    "(1,1,256,256)->1 row, 8 pg": "191 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 225 226 227 228 229 230 231 233 234 235",
    "(1,H,5120)->1 row, 160 pg": "1459 1439 1540 1879 1946 1512 1568 1897 815 1855",
}
single = "1392 1746 1618 735 1191 966 587".split()
print("group".ljust(40), *[n.ljust(12) for n in names])
for g, ids in groups.items():
    ids = ["p" + i for i in ids.split()]
    print(g.ljust(40), *[f"{statistics.median(S[n][i]['median'] for i in ids):<12.0f}" for n in names])
for i in single:
    print(("p" + i).ljust(40), *[f"{S[n]['p'+i]['median']:<12.0f}" for n in names])
allids = list(S[names[0]])
for n in names:
    ok = all(S[n][i]["ok"] for i in allids)
    wins = sum(S[n][i]["median"] < S["stock_stock"][i]["median"] for i in allids) if "stock_stock" in S else None
    vb = [S[n][i]["median"] / S["base_new"][i]["median"] for i in allids] if "base_new" in S else []
    print(
        n,
        "all ok" if ok else "NOT OK",
        "wins_vs_stock",
        wins,
        "/",
        len(allids),
        "geo ratio vs base",
        round(statistics.geometric_mean(vb), 3) if vb else None,
        "max ratio vs base",
        round(max(vb), 3) if vb else None,
    )
