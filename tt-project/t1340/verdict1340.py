#!/usr/bin/env python3
"""FastH3 task #1340: apply RULE-PULSE.txt to the rows the chain wrote, and set the extra test beside it.

  verdict1340.py            prints the figures and writes verdict.json in the private folder (python3 -I)

Reads only json files in the private folder; a missing file is named and the verdict is then "not complete".
"""
import json
import os

PRIV = "/home/smarton/fasth3/private/erosmax-wobble-pulse"
P_1320 = 0.537            # task 1320's row on the device's lossless decode: latent starts 1.202, plain 0.665
C_TEXT_1320 = 0.2357      # the clip's latent step at latent-frame starts on the text cells (latent-change.json)
BANDS = (0.33, 0.67)


def load(name):
    path = os.path.join(PRIV, name)
    return json.load(open(path)) if os.path.exists(path) else None


def fig(row):
    """The rule's figures of one window row of wobble1320.py."""
    if row is None or not row.get("plain"):
        return None
    p = row["L_latent"] - row["plain"]
    return {"L_latent": row["L_latent"], "plain": row["plain"], "L_step": row["L_step"], "P": p,
            "R": row["L_latent"] / max(row["plain"], 0.02), "frames": row.get("frames")}


def row_of(file, name, window):
    d = load(file)
    return fig(d[name][window]) if d and name in d and window in d[name] else None


def band(s):
    return "at or under 0.33" if s <= BANDS[0] else "at or over 0.67" if s >= BANDS[1] else "between 0.33 and 0.67"


def line(tag, f, own=None):
    if f is None:
        return f"{tag:34s} not there"
    s = f"  S {f['P'] / own['P']:.2f}" if own else ""
    return (f"{tag:34s} latent starts {f['L_latent']:.3f}  plain {f['plain']:.3f}  P {f['P']:+.3f}  R {f['R']:.2f}"
            f"  chunk starts {f['L_step']:.3f}{s}")


def main():
    out = {"rule": "RULE-PULSE.txt", "missing": []}
    lat = load("latent-change.json")
    q = {arm: r["Q"] for arm, r in lat["arms"].items()}
    q6 = q["one pass 6 Euler"]
    out["Q"] = q

    for window in ("text", "leaves"):
        own = row_of(f"rows-own-{window}.json", f"own-{window}", window)
        still = row_of("rows-still.json", "still", window)
        ramp = row_of(f"rows-ramp-{window}.json", f"ramp-{window}", window)
        dev = row_of("rows-device-own.json", "device-own", window)
        full = row_of("rows-device-own.json", "device-full", window)
        out[window] = {"own": own, "still": still, "ramp": ramp, "device_own_119": dev, "device_full_243": full}
        print(f"-- {window} window, stored Y, frames after 24")
        print(line("device decode, frames 0..118", dev))
        print(line("device decode, all 243 frames", full))
        print(line("OWN (CPU decode of own latents)", own))
        base = own or (dev if window == "leaves" else None)
        print(line("STILL (latent 21 repeated)", still, base))
        print(line("RAMP (straight line 6..36)", ramp, base))
        if window == "leaves" and own is None and dev is not None:
            print("   (leaves shares are against the device decode's frames 0..118:"
                  " the CPU OWN leaves clip is not there)")

    t = out["text"]
    missing = [k for k in ("own", "still", "ramp") if t[k] is None]
    out["missing"] = missing
    if missing:
        out["verdict"] = "not complete"
        print("VERDICT not complete: no text row for", ", ".join(missing))
        if t["still"] and t["device_own_119"]:
            s = t["still"]["P"] / t["device_own_119"]["P"]
            print(f"   provisional, against the device decode's P: S(STILL) {s:.2f} with R {t['still']['R']:.2f}")
    else:
        own = t["own"]
        if own["R"] < 1.3 or own["P"] <= 0:
            out["verdict"] = "no pulse to split, no verdict"
        else:
            shares = {k: t[k]["P"] / own["P"] for k in ("still", "ramp")}
            ok = [shares[k] for k in shares if t[k]["R"] >= 1.3]
            s_vae = max(ok) if ok else 0.0
            out.update(shares=shares, S_vae=s_vae, P_own=own["P"])
            off = abs(own["P"] - P_1320) / P_1320
            out["P_own_against_1320"] = off
            if off > 0.30:
                out["shares_against_1320"] = {k: t[k]["P"] / P_1320 for k in ("still", "ramp")}
            if s_vae >= BANDS[1]:
                v = "the VAE's"
            elif s_vae <= BANDS[0] and q6 >= 1.5:
                v = "the model's"
            else:
                c = min(max(s_vae, 0.0), 1.0)
                v = f"both: VAE's decode {c:.2f}, latents {1 - c:.2f}, Q {q6:.2f}"
                if s_vae <= BANDS[0] and q6 < 1.5:
                    v += "; in the latents, but not special to the sign text"
            out["verdict"] = v
            print(f"shares: STILL {shares['still']:.2f} (R {t['still']['R']:.2f})  RAMP {shares['ramp']:.2f} "
                  f"(R {t['ramp']['R']:.2f})  S_vae {s_vae:.2f}  P(OWN) {own['P']:.3f}, {100 * off:.0f}% from 0.537")
            if "shares_against_1320" in out:
                print("   against 0.537:", {k: round(x, 2) for k, x in out["shares_against_1320"].items()})
        print("VERDICT", out["verdict"])
    print("Q (text cells / other still cells):", {k: round(x, 2) for k, x in q.items()}, "; the rule's line is 1.5")

    # the extra test, outside the rule (EXTRA-ENC-STILL.txt)
    p_own = (t["own"] or t["device_own_119"] or {}).get("P")
    out["enc_still"] = {}
    for name in ("text", "leaves"):
        e = load(f"enc-still-{name}.json")
        rows = row_of(f"rows-enc-still-{name}.json", f"enc-still-{name}", name)
        if e is None or rows is None:
            print(f"enc-still {name}: not there")
            continue
        base = p_own if name == "text" else (out["leaves"]["own"] or out["leaves"]["device_own_119"] or {}).get("P")
        rec = {"P_enc": rows["P"], "R_enc": rows["R"], "L_latent": rows["L_latent"], "plain": rows["plain"],
               "L_step": rows["L_step"], "S_enc": rows["P"] / base if base else None,
               "S_enc_against_1320": rows["P"] / P_1320 if name == "text" else None,
               "float_y": {k: e["float_y"][k] for k in ("L_latent", "plain", "L_step", "P", "R")},
               "e_cells_by_j_mod_5": e["latent"]["e_cells_by_j_mod_5"],
               "E": e["latent"]["e_cells_latent_starts"] / C_TEXT_1320 if name == "text" else None,
               "e_cells_latent_starts": e["latent"]["e_cells_latent_starts"],
               "e_cells_chunk_starts": e["latent"]["e_cells_chunk_starts"], "rms_cells": e["latent"]["rms_cells"],
               "round_trip_mean_abs_error_y": e["round_trip_mean_abs_error_y"]}
        out["enc_still"][name] = rec
        print(line(f"enc-still {name} (outside the rule)", rows) + (f"  S_enc {rec['S_enc']:.2f}" if base else ""))
        print(f"   its latents' step by j mod 5 on the cells: "
              + " ".join(f"{k}: {v:.3f}" for k, v in rec["e_cells_by_j_mod_5"].items())
              + (f"  E {rec['E']:.2f}" if rec["E"] is not None else ""))
    et = out["enc_still"].get("text")
    if et and et["S_enc"] is not None and "S_vae" in out:
        same = band(et["S_enc"]) == band(out["S_vae"])
        out["bands_agree"] = same
        print(f"bands: S_vae {band(out['S_vae'])}, S_enc {band(et['S_enc'])}:",
              "they agree" if same else "they differ: the size of the VAE's share is not settled by this task")

    # the second extra test, outside the rule (EXTRA-2-LX-STILL.txt)
    names = {"still_lx": "enc-still-lx-text", "clip_lx": "clip-lx", "clip_eros": "clip-eros"}
    x = {k: row_of("rows-enc-still-lx-text.json", n, "text") for k, n in names.items()}
    x["still_eros"] = row_of("rows-enc-still-text.json", "enc-still-text", "text")
    if all(x.values()):
        for k in ("still_eros", "still_lx", "clip_eros", "clip_lx"):
            print(line(k.replace("_", " ") + " (text)", x[k]))
        rec = {"rows": x, "sharpness": sharpness()}
        for tag, key in (("X_plain", "plain"), ("X_latent", "L_latent")):
            den = x["clip_eros"][key] - x["clip_lx"][key]
            rec[tag] = (x["still_eros"][key] - x["still_lx"][key]) / den if den >= 0.05 else None
            print(f"{tag}: still {x['still_eros'][key]:.3f} - {x['still_lx'][key]:.3f} over clip "
                  f"{x['clip_eros'][key]:.3f} - {x['clip_lx'][key]:.3f} =",
                  "not given (clip difference under 0.05)" if rec[tag] is None else f"{rec[tag]:.2f}, {band(rec[tag])}")
        print("mean |Laplacian| of Y on the window of each source frame:",
              {k: round(v, 2) for k, v in rec["sharpness"].items()})
        out["enc_still_lx"] = rec
    else:
        print("enc-still-lx: not there:", ", ".join(k for k, v in x.items() if not v))
    json.dump(out, open(os.path.join(PRIV, "verdict.json"), "w"), indent=1)


def sharpness():
    """Mean absolute Laplacian of stored Y on the sign-text window of frame 70 of the two lossless clips."""
    import numpy as np
    w, h, frame, (x0, y0, size) = 1344, 768, 70, (1150, 300, 192)
    res = {}
    for k, path in (("eros", "/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.yuv"),
                    ("lx", "/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv")):
        with open(path, "rb") as f:
            f.seek(frame * w * h * 3 // 2)
            y = np.frombuffer(f.read(w * h), np.uint8).reshape(h, w)[y0:y0 + size, x0:x0 + size].astype(np.float32)
        res[k] = float(np.abs(4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]).mean())
    return res


if __name__ == "__main__":
    main()
