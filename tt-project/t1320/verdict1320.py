#!/usr/bin/env python3
"""verdict1320.py: task #1320. Reads rows-sp.json (first.py scale) and rows-sp-y.json (stored Y) written by
after1320.sh and prints, per arm and export, the rows RULE-WOBBLE.txt addition 10 judges:
  dF   = (F(e<k>) - F(n<k>)) / F(e<k>)      device pair, old join against new join (decides)
  dF2  = (F(ho<k>) - F(hn<k>)) / F(ho<k>)   host pair from the same float chunk decodes
  floor= (F(hn<k>) - F(hf<k>)) / F(hn<k>)   what a float join would still gain
and the one-line reconciliation of the excess over LightX2V (exact identity, residue = rounding):
  E(export) = [Rest - Rest_lx] + [Astep - Astep_lx] + [Afade - Afade_lx]          (lossless frames)
            + [(F(raw) - F) - (F_lx(raw) - F_lx)] + [(F(sharp) - F(raw)) - (same for lx)]
Run: python -I -B verdict1320.py [folder]   (CPU only, reads two JSON files)
"""
import json
import sys
from pathlib import Path

T = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ARMS = (("6", "one pass 6 Euler (the cell of the 0.46)"), ("2p", "two passes 8+3 LCM"), ("4", "one pass 4 Euler"))
EXP = (("", "lossless"), (".raw", "x264 raw"), (".sharp", "x264 sharp"))


def word(d):
    if d != d:
        return "no row"
    if d >= 0.10:
        return "changes it"
    if d >= 0.03:
        return "changes it a little"
    if d > -0.03:
        return "does not change it"
    return "worse"


def rel(a, b):
    return (a - b) / a if a == a and b == b and a else float("nan")


def get(rows, name, win, key="F"):
    r = rows.get(name)
    return r[win][key] if r and win in r else float("nan")


def main():
    out = {}
    for suf, label in (("", "first.py grey scale"), ("-y", "stored Y")):
        p = T / f"rows-sp{suf}.json"
        if not p.exists():
            print(f"VERDICT: {p.name} missing")
            continue
        rows = json.loads(p.read_text())
        for win in ("text", "leaves"):
            print(f"== {label}, {win} window: F old join / new join (device clips), host old / new / float / float no cast")
            print(f"{'arm':4s} {'export':10s} {'e':>6s} {'n':>6s} {'dF':>7s} {'ho':>6s} {'hn':>6s} {'dF2':>7s} {'hf':>6s} {'floor':>7s} {'hc':>6s} "
                  f"{'fade e':>6s} {'fade n':>6s} {'A/E e':>5s} {'A/E n':>5s}  rule line (device pair); floor")
            for k, _ in ARMS:
                for x, xl in EXP:
                    f = {c: get(rows, f"{c}{k}{x}", win) for c in ("e", "n", "ho", "hn", "hf", "hc")}
                    d, d2, fl = rel(f["e"], f["n"]), rel(f["ho"], f["hn"]), rel(f["hn"], f["hf"])
                    lx = get(rows, f"lx{x}", win)
                    ae = {c: (get(rows, f"{c}{k}{x}", win, "A") / (f[c] - lx)) if f[c] == f[c] and abs(f[c] - lx) >= 0.03 else float("nan")
                          for c in ("e", "n")}
                    flw = "no float row" if fl != fl else ("nothing left to gain in the join" if fl < 0.03 else "a float join would gain")
                    print(f"{k:4s} {xl:10s} {f['e']:6.3f} {f['n']:6.3f} {d * 100:6.1f}% {f['ho']:6.3f} {f['hn']:6.3f} {d2 * 100:6.1f}% "
                          f"{f['hf']:6.3f} {fl * 100:6.1f}% {f['hc']:6.3f} {get(rows, f'e{k}{x}', win, 'L_fade'):6.3f} "
                          f"{get(rows, f'n{k}{x}', win, 'L_fade'):6.3f} {ae['e']:5.2f} {ae['n']:5.2f}  {word(d)}; {flw}")
                    out[f"{label}|{win}|{k}|{xl}"] = {**f, "dF": d, "dF2": d2, "floor": fl, "word": word(d), "floor_word": flw,
                                                     "AE_e": ae["e"], "AE_n": ae["n"]}
        if suf == "-y":
            print("== stored Y, sign text: the excess over LightX2V in parts (new join; each part is ErosMax minus LightX2V)")
            for k, kl in ARMS:
                for c in ("n", "e"):
                    g = lambda name, key="F": get(rows, name, "text", key)
                    if g(f"{c}{k}") != g(f"{c}{k}"):
                        continue
                    rest = g(f"{c}{k}", "rest") - g("lx", "rest")
                    step = g(f"{c}{k}", "A_step") - g("lx", "A_step")
                    fade = g(f"{c}{k}", "A_fade") - g("lx", "A_fade")
                    enc_c, enc_l = g(f"{c}{k}.raw") - g(f"{c}{k}"), g("lx.raw") - g("lx")
                    sh_c, sh_l = g(f"{c}{k}.sharp") - g(f"{c}{k}.raw"), g("lx.sharp") - g("lx.raw")
                    e0, e1, e2 = g(f"{c}{k}") - g("lx"), g(f"{c}{k}.raw") - g("lx.raw"), g(f"{c}{k}.sharp") - g("lx.sharp")
                    res0 = e0 - (rest + step + fade)
                    print(f"{c}{k:3s} {kl}: lossless excess {e0:.3f} = between the steps {rest:.3f} + chunk-start jump {step:.3f} "
                          f"({g(f'{c}{k}', 'A_step'):.3f} against LightX2V's {g('lx', 'A_step'):.3f}) + join fade {fade:+.3f}, residue {res0:+.4f}")
                    print(f"     raw export excess {e1:.3f} = lossless {e0:.3f} + encoder {enc_c - enc_l:+.3f} (it takes {-enc_c:.3f} off ErosMax, "
                          f"{-enc_l:.3f} off LightX2V), residue {e1 - e0 - (enc_c - enc_l):+.4f}")
                    print(f"     sharp export excess {e2:.3f} = raw {e1:.3f} + sharpen {sh_c - sh_l:+.3f} (it adds {sh_c:.3f} to ErosMax, "
                          f"{sh_l:.3f} to LightX2V), residue {e2 - e1 - (sh_c - sh_l):+.4f}")
                    for x, xl in EXP[1:]:
                        rr = g(f"{c}{k}{x}", "rest") - g(f"lx{x}", "rest")
                        aa = g(f"{c}{k}{x}", "A") - g(f"lx{x}", "A")
                        print(f"     on the {xl} itself: {rr:.3f} between the join frames + {aa:.3f} at them "
                              f"(step {g(f'{c}{k}{x}', 'A_step') - g(f'lx{x}', 'A_step'):+.3f}, fade {g(f'{c}{k}{x}', 'A_fade') - g(f'lx{x}', 'A_fade'):+.3f})")
                    out[f"parts|{c}{k}"] = {"rest": rest, "step": step, "fade": fade, "enc": enc_c - enc_l, "sharpen": sh_c - sh_l,
                                           "E_lossless": e0, "E_raw": e1, "E_sharp": e2, "enc_c": enc_c, "enc_lx": enc_l,
                                           "sharp_c": sh_c, "sharp_lx": sh_l}
            print("== stored Y, sign text: the rule's CAUSE terms (new join), shares of the excess on the export as served")
            for k, kl in ARMS:
                g = lambda name, key="F": get(rows, name, "text", key)
                served = ".raw" if k == "2p" else ".sharp"
                es = g(f"n{k}{served}") - g(f"lx{served}")
                terms = [("model and VAE between the joins", g(f"n{k}", "rest") - g("lx", "rest")),
                         ("join frames: VAE's chunk-start jump", g(f"n{k}", "A_step")),
                         ("join frames: the join code's fade", g(f"n{k}", "A_fade")),
                         ("encoder", g(f"n{k}.raw") - g(f"n{k}"))]
                if k != "2p":
                    terms.append(("sharpen", g(f"n{k}.sharp") - g(f"n{k}.raw")))
                print(f"n{k} {kl}, served export {served[1:]}, excess {es:.3f}:")
                for nm, v in terms:
                    print(f"     {nm:38s} {v:+.3f}  {v / es * 100:5.0f}%")
            print("== stored Y, sign text: 'between the steps' split, beside and not judged (new join): the plain frames, and the")
            print("   frames where a latent frame starts inside a chunk (17k+5, +9, +13); each part is ErosMax minus LightX2V")
            for k, kl in ARMS:
                for x, xl in EXP:
                    a, b = rows.get(f"n{k}{x}", {}).get("text"), rows.get(f"lx{x}", {}).get("text")
                    if not a or not b:
                        continue
                    t = range(25, a["frames"])
                    w = sum(1 for i in t if i % 17 in (5, 9, 13)) / sum(1 for i in t if i % 17 not in (0, 1, 3))
                    lat = lambda r: w * (r["L_latent"] - r["plain"])
                    d_rest, d_plain, d_lat = a["rest"] - b["rest"], a["plain"] - b["plain"], lat(a) - lat(b)
                    print(f"n{k:3s} {xl:10s} between the steps {d_rest:.3f} = plain frames {d_plain:.3f} + latent-frame starts {d_lat:.3f} "
                          f"(level there {a['L_latent']:.3f} against {a['plain']:.3f} on plain frames; LightX2V {b['L_latent']:.3f} against "
                          f"{b['plain']:.3f}), residue {d_rest - d_plain - d_lat:+.4f}")
                    out[f"between|n{k}|{xl}"] = {"rest": d_rest, "plain": d_plain, "latent_starts": d_lat, "L_latent": a["L_latent"],
                                                "L_plain": a["plain"], "L_latent_lx": b["L_latent"], "L_plain_lx": b["plain"]}
    (T / "verdict-sp.json").write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
