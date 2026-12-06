import os, sys

p = "measure1388.py"
s = open(p).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:60], s.count(a))
    s = s.replace(a, b)


rep(
    """         "f24t": "3 small + 1 full from node 24, text-only"}
""",
    """         "f24t": "3 small + 1 full from node 24, text-only", "h3t": "one pass, 3 forwards on nodes 0 10 21 32",
         "h3a": "one pass, 3 forwards on nodes 0 12 24 32", "h3b": "one pass, 3 forwards on nodes 0 14 28 32"}
""",
)
rep(
    """SPEED = TWO + LOW  # the arms that are read against 8.0 s and the blur line
""",
    """ONE3 = ("h3t", "h3a", "h3b")  # the cut arm of 12-05 23:00 PST: one pass at full size, 3 forwards (job 227, with svr)
SPEED = TWO + LOW + ONE3  # the arms that are read against 8.0 s and the blur line
""",
)
rep(
    """        h = record("sv", s, here=True)
        if h and r["sv"]:
""",
    """        h = record("sv", s, here=True)
        if ARM in ONE3:
            # one draw at full size, served's of the seed; svr is served rendered again in the cut's own job: its latent
            # and frames must equal job 179's served clip of the seed for the quality rows to stand against that clip
            v = record("svr", s)
            row["draws"] = len((r[ARM] or {}).get("noise_sha256") or [])
            row["same"] = row["same"] and row["draws"] == 1
            row["sigmas"] = (r[ARM] or {}).get("video_sigmas")
            row["svr"] = None if not (v and h) else {
                **{k: v.get(k) == h.get(k) for k in ("latent_sha256", "crc32", "weights")}, "noise": draw(v) == draw(h),
                "latents": [v.get("latent_sha256"), h.get("latent_sha256")]}
        if h and r["sv"]:
""",
)
rep(
    """            "f24t": "arm G: arm F with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)"}[ARM]
""",
    """            "f24t": "arm G: arm F with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)",
            "h3t": "cut arm: one pass at full size, 3 Euler forwards, the tree's own plan for 3 forwards (nodes 0 10 21 32)",
            "h3a": "cut arm: one pass at full size, 3 Euler forwards on nodes 0 12 24 32 (set by the driver in the request)",
            "h3b": "cut arm: one pass at full size, 3 Euler forwards on nodes 0 14 28 32 (set by the driver in the request)"}[ARM]
""",
)
rep(
    """    wn = {s: (record(ARM, s) or {}).get("warnings") for s in SEEDS}
""",
    """    if ARM in ONE3:
        w("Served's quality side for this arm is job 179's own served clips (same tree commit 8f7435b42188, same weights")
        w("file). svr = served rendered again in the cut's own job (blx04 job 227, one load with the three cut arms): the")
        w("arm's seconds are read against svr; svr's latents and frames against job 179's served clip:")
        for s in SEEDS:
            v = (noise.get(str(s)) or {}).get("svr")
            w(f"  seed {s}: " + ("no svr clip" if not v else "latent %s / %s %s, frames (crc32) %s, start noise %s, weights digest %s" % (
                v["latents"][0], v["latents"][1], "EQUAL" if v["latent_sha256"] else "DIFFER", "equal" if v["crc32"] else "differ",
                "equal" if v["noise"] else "differs", "equal" if v["weights"] else "differs")))
        verdict["svr_equal"] = [s for s in SEEDS if all(((noise.get(str(s)) or {}).get("svr") or {"x": False}).get(k) for k in ("latent_sha256", "crc32", "noise"))]
    wn = {s: (record(ARM, s) or {}).get("warnings") for s in SEEDS}
""",
)
rep(
    """    if ARM in SPEED:
        w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the two-pass request does not (64 px),")
""",
    """    if ARM in ONE3:
        w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the 3-forward request is not on that")
        w("list (64 px), so the arm's decode is longer and differs from served's by that too (seconds table below).")
        w(f"  its record of seed {SEEDS[0]}: nodes {r0.get('main_pdd_nodes') or r0.get('pdd_main_nodes')}, video sigma "
          f"{' '.join('%.3f' % x for x in (r0.get('video_sigmas') or []))}, {len(r0.get('step_s') or [])} forwards, "
          f"{len(r0.get('noise_sha256') or [])} noise draw(s), small forwards {r0.get('lowres_forwards')}")
        w("  request: served's with num_inference_steps 4 (3 forwards) and no other key" + (
            "." if ARM == "h3t" else "; the nodes are set by the driver in the request (main_pdd_nodes): serving has no key for"))
        if ARM != "h3t":
            w("  them, so this arm on serving would need a tree change (a plan for 3 forwards on these nodes).")
    elif ARM in SPEED:
        w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the two-pass request does not (64 px),")
""",
)
rep(
    """    elif ARM in LOW:
        w("Start noise (records' noise_sha256, video/audio; one draw, at full size), served against g31:")
""",
    """    elif ARM in LOW or ARM in ONE3:
        w("Start noise (records' noise_sha256, video/audio; one draw, at full size), served against g31:")
""",
)
rep(
    """        elif ARM in LOW:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n['sv'] == n[ARM] else 'DIFFERS from served: not judged'}; "
""",
    """        elif ARM in ONE3:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n['sv'] == n[ARM] else 'DIFFERS from served: not judged'}; "
              f"{n.get('draws')} draw(s){'' if n.get('draws') == 1 else ': not judged'}; video sigma {' '.join('%.3f' % x for x in (n.get('sigmas') or []))}")
        elif ARM in LOW:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n['sv'] == n[ARM] else 'DIFFERS from served: not judged'}; "
""",
)
rep(
    """                 "f24t": "another size for 3 forwards and another prompt"}.get(ARM, "another step grid")) +
""",
    """                 "f24t": "another size for 3 forwards and another prompt", "h3t": "3 forwards instead of 4",
                 "h3a": "3 forwards instead of 4", "h3b": "3 forwards instead of 4"}.get(ARM, "another step grid")) +
""",
)
rep(
    """    sec = {a: seconds(a) for a in ARMS}
    sec["sv57"] = seconds("sv", here=False)
    for a in (*ARMS, "sv57"):
""",
    """    sec = {a: seconds(a) for a in ARMS}
    sec["sv57"] = seconds("sv", here=False)
    if ARM in ONE3:
        sec["svr"] = seconds("svr")
        w("svr = served rendered again in the arm's own job (blx04 job 227): the arm's seconds are read against it; sv = job")
        w("179's served clips (another process and host load).")
    for a in (*(("svr",) if ARM in ONE3 else ()), *ARMS, "sv57"):
""",
)
rep(
    """    served = sec["sv"] or sec["sv57"]
""",
    """    served = sec.get("svr") or sec["sv"] or sec["sv57"]
""",
)
open(p + ".tmp", "w").write(s)
os.chmod(p + ".tmp", os.stat(p).st_mode)
os.rename(p + ".tmp", p)
print("ok")
