#!/usr/bin/env python3
"""FastH3 task #1340: the wait's last step (on_pass_cmd), model-free.

  finalize1340.py              runs verdict1340.py, writes ANSWER.txt in the private folder, files the receipt for
                               order o497 and writes the done hand-off to $TTP_RESULT
  finalize1340.py --test DIR   the same from DIR/verdict.json into DIR (no verdict run, no receipt)

Exit 1 with a line saying why when there is no verdict to hand off (a missing row, no pulse on the own clip):
the daemon then wakes a model run.  Safe to run twice.
"""
import json
import os
import subprocess
import sys
import time

R = "/home/smarton/fasth3/tt-metal"
PRIV = "/home/smarton/fasth3/private/erosmax-wobble-pulse"
PY = "/home/smarton/fasth3/data/t1124/venv-ref/bin/python"
EXTRAS_RC = R + "/tt-project/state/runs/4874/extras1340c.rc"
NOTE = "note 91b12970d2f94f6b to sulphur, 07:04 PST"


def band(x):
    return "0.33 or less" if x <= 0.33 else "0.67 or more" if x >= 0.67 else "between 0.33 and 0.67"


def counts(r):
    return "counts" if r >= 1.3 else "under 1.3, does not count"


def build(v, priv):
    t = v["text"]
    own, still, ramp, sh, s, q = t["own"], t["still"], t["ramp"], v["shares"], v["S_vae"], v["Q"]
    c = min(max(s, 0.0), 1.0)
    q6, q2, q4 = q["one pass 6 Euler"], q["two passes 8+3 LCM"], q["one pass 4 Euler"]
    word = v["verdict"]
    m = ["Task #1340, ErosMax sign-text wobble: is the pulse at latent-frame starts (video frames 17k+5, +9, +13) in "
         "the model's latents, or made by the VAE's decode?",
         f"Verdict by the rule (written 06:54 PST 12-05, before any read; never rewritten): {word}.",
         "One seed, one scene (hedgehog ex4 start picture, seed 44, 10 s, 1344x768, one pass 6 forwards). "
         "No person has watched any clip.",
         "",
         "Figures (sign-text window, change per frame on stored Y, authors' VAE on the CPU, video frames 0..118):"]
    line = (f"- The clip's own latents: latent-frame starts {own['L_latent']:.3f}, plain frames {own['plain']:.3f}, "
            f"pulse {own['P']:.3f}, ratio {own['R']:.2f} (the device's decode of the same frames: 1.199 / 0.650 / 0.549).")
    if "shares_against_1320" in v:
        a = v["shares_against_1320"]
        line += (f" This pulse is {100 * v['P_own_against_1320']:.0f}% from task #1320's 0.537; against 0.537 the "
                 f"shares are {a['ramp']:.2f} (straight line) and {a['still']:.2f} (repeated frame).")
    m.append(line)
    m.append(f"- A straight line between latent frames 6 and 36 (no frame-to-frame deviation): {ramp['L_latent']:.3f} / "
             f"{ramp['plain']:.3f}, pulse {ramp['P']:+.3f} = {sh['ramp']:.2f} of the clip's, ratio {ramp['R']:.2f} "
             f"({counts(ramp['R'])}).")
    m.append(f"- One latent frame repeated 72 times: {still['L_latent']:.3f} / {still['plain']:.3f}, pulse "
             f"{still['P']:+.3f} = {sh['still']:.2f} of the clip's, ratio {still['R']:.2f} ({counts(still['R'])}). A "
             f"repeated latent is not a still picture to this VAE: its plain frames change {still['plain']:.1f} a "
             f"frame against the clip's {own['plain']:.2f}.")
    m.append(f"- The VAE's share by the rule: {s:.2f} (0.67 or more is 'the VAE's'; 0.33 or less with Q 1.5 or more "
             "is 'the model's'; anything else is 'both').")
    under = max(q6, q2, q4) < 1.5
    m.append(f"- Latents: step from frame to frame on the sign-text cells against the other still cells, Q {q6:.2f} "
             f"(6 forwards), {q2:.2f} (two passes 8+3), {q4:.2f} (4 forwards)"
             + (": all under 1.5, the latents do not step more on the sign text than on other still cells."
                if under else "; the rule's line is 1.5."))

    m.append("Outside the rule (each plan written before its test ran; the VAE's encoder is in the loop):")
    e = v.get("enc_still", {}).get("text")
    if e:
        line = (f"- A perfectly still crop of the clip's frame 70, encoded and decoded by the VAE alone: "
                f"{e['L_latent']:.3f} / {e['plain']:.3f}, pulse {e['P_enc']:+.3f} = {e['S_enc']:.2f} of the clip's, "
                f"ratio {e['R_enc']:.2f}")
        line += (": the VAE's code and decode together make a pulse at latent-frame starts on a still picture of this "
                 "sign text." if e["R_enc"] >= 1.3 else " (under 1.3).")
        line += (" Same band as the rule's share." if v.get("bands_agree") else
                 f" The rule's share is {band(s)} and this one {band(e['S_enc'])}: the size of the VAE's share is not "
                 "settled by this task.")
    else:
        f = json.load(open(os.path.join(priv, "enc-still-text.json")))["float_y"]
        line = ("- A perfectly still crop of the clip's frame 70, encoded and decoded by the VAE alone: its stored-Y "
                f"read did not finish; on float Y {f['L_latent']:.3f} / {f['plain']:.3f}, pulse {f['P']:+.3f}, ratio "
                f"{f['R']:.2f}.")
    m.append(line)
    x = v.get("enc_still_lx")
    if x:
        def say(k):
            return "not given (clip difference under 0.05)" if x[k] is None else f"{x[k]:.2f} ({band(x[k])})"
        lx = x["rows"]["still_lx"]
        m.append(f"- The same round trip on LightX2V's frame of the sign text: {lx['L_latent']:.3f} / "
                 f"{lx['plain']:.3f}. Share of ErosMax's excess over LightX2V that the VAE makes from the still "
                 f"picture alone: plain frames {say('X_plain')}, latent-frame starts {say('X_latent')}.")
    else:
        m.append("- The same round trip on LightX2V's frame of the sign text: its stored-Y read did not finish; on "
                 "float Y 0.721 / 0.540 against ErosMax's 0.652 / 0.485.")

    vae = "a temporal filter at latent-frame starts or a change in the VAE's temporal upsample"
    two = "more forwards or two passes (two passes measured on serving's export: 0.575 to 0.380)"
    if s >= 0.67:
        side = "vae"
        fix = (f"Fix candidate (nothing built): on the VAE side, {vae}. Bound in the served clip's 0.329 excess over "
               "LightX2V: the latent-start part 0.072, plus what the plain frames share with it (their part is "
               f"0.209). {two[0].upper() + two[1:]} act on the latents, not on this pulse.")
    elif s > 0.33:
        side = "both"
        fix = (f"Fix candidates (nothing built): VAE side, {vae}, bound {c:.2f} x 0.072 = {c * 0.072:.3f} of the "
               f"served clip's 0.329 excess over LightX2V plus what the plain frames share (their part is 0.209); "
               f"latents side, {two}, for the other {1 - c:.2f}.")
    else:
        side = "latents"
        fix = (f"Fix candidate (nothing built): on the latents side, {two}"
               + ("; the pulse is in the latents on every still cell, not special to the sign text" if q6 < 1.5 else "")
               + f". A VAE-side filter at latent-frame starts is bounded by {c:.2f} x 0.072 = {c * 0.072:.3f} of the "
               "served clip's 0.329 excess over LightX2V.")
    m.append(fix)
    left = [n for n, k in (("the straight line", "ramp"), ("the own latents", "own")) if v["leaves"].get(k) is None]
    m.append("Not run: " + ("the leaves-window decodes of " + " and of ".join(left) + " (stopped with this hand-off; "
                            "the device decode gives the leaves' base: 1.048 / 0.459, ratio 2.28), " if left else "")
             + "the leaves part of the first extra test, the decode side of the other two arms, other seeds and "
             "scenes. No device job, no change in the tree or on a serving box.")
    m.append("Sulphur has the export rows (x264 encode 0.120 and sharpen 0.022 of the 0.329) since 07:04 PST. Files: "
             f"{PRIV}/ (RULE-PULSE.txt, ANSWER.txt, verdict.json); notes tt-project/t1340/NOTES.md.")

    base = ("Context: task #1340 (FastH3; answer /home/smarton/fasth3/private/erosmax-wobble-pulse/ANSWER.txt, tools "
            "tt-project/t1340/pulse1340.py and tt-project/t1320/wobble1320.py, notes tt-project/t1340/NOTES.md) split "
            "the pulse at latent-frame starts (video frames 17k+5, +9, +13) of the ErosMax sign-text wobble on the "
            f"hedgehog ex4 seed-44 10 s 1344x768 clip, one pass 6 forwards. Rule's verdict: {word}; VAE's share "
            f"{s:.2f}, Q {q6:.2f}. Kept latents: /home/smarton/fasth3/data/t1320/out/v1t/ until 2026-12-12. "
            "rule-first: the pass/miss rule is in a rule file before any clip is opened and is never rewritten; a "
            "miss is a proposal with playable pairs, never a pass. background: the arm against dense "
            "full-resolution steps on the same seeds on the background-stability measure, beside the speed; a cell "
            "that swims does not land. One seed and one scene so far: add seeds 42 and 43 and one more scene. ")
    f_vae = {"title": "ErosMax sign-text wobble: CPU test of a temporal filter at latent-frame starts (VAE side)",
             "spec": base + "Steps, CPU only through fasth3-cpu, no tree change: decode the kept one-pass-6 latents "
             "with the authors' VAE (the text-window tiles, as pulse1340.py does), apply a filter to the video "
             "frames at phases 17k+5, +9, +13 only (start with a 1-2-1 blend with the two neighbour frames), read "
             "the sign-text and leaves windows with wobble1320.py (pulse, plain frames) and the window's mean "
             "absolute Laplacian against the unfiltered decode; bound of the gain in the 0.329 excess: 0.072 plus "
             "what the plain frames share. Report the rows and whether a change in the tree's decode is worth a "
             "device job."}
    f_lat = {"title": "ErosMax sign-text wobble: more forwards against two passes on the pulse (latents side)",
             "spec": base + "Steps: on blx04 through its broker (device-lint first, never on a box serving users), "
             "render the clip from the same noise as one pass 8 forwards, beside the existing one pass 6 and two "
             "passes 8+3; read the sign-text and leaves windows with wobble1320.py on the lossless clip and on "
             "serving's export (pulse at latent starts, plain frames), with seconds per clip. Two passes are "
             "measured: 0.575 to 0.380. Say which arm serving should send for start-picture clips."}
    follow = {"vae": [f_vae], "both": [f_vae, f_lat], "latents": [f_lat]}[side]
    cells = {"rule": "RULE-PULSE.txt, sha256 587f2c81a61a..., written 06:54 PST before any read",
             "latent-change": f"Q {q6:.2f} / {q2:.2f} / {q4:.2f} (6 forwards, two passes, 4 forwards), latent-change.json",
             "still-latent-decode": f"pulse {still['P']:+.3f}, ratio {still['R']:.2f}, share {sh['still']:.2f}",
             "ramp-decode": f"pulse {ramp['P']:+.3f}, ratio {ramp['R']:.2f}, share {sh['ramp']:.2f}",
             "verdict": word, "fix-candidate": fix, "sulphur-note": NOTE}
    res = {"status": "done",
           "summary": f"The rule's verdict on the pulse at latent-frame starts of the ErosMax sign-text wobble: {word}. "
           f"The clip's own latents through the authors' VAE give pulse {own['P']:.3f} (ratio {own['R']:.2f}); a "
           f"straight-line latent gives {sh['ramp']:.2f} of it (ratio {ramp['R']:.2f}) and a repeated latent frame "
           f"{sh['still']:.2f} (ratio {still['R']:.2f}); the VAE's share by the rule is {s:.2f} and Q is {q6:.2f}. "
           "One seed, one scene, CPU decodes only; no person has watched any clip; nothing was built. The leaves "
           "decodes were not finished. This hand-off was written model-free by tt-project/t1340/finalize1340.py "
           "from verdict.json.",
           "message": "\n".join(m),
           "no_push": "reads, CPU decodes and notes only; no device job; no tree change",
           "cells": cells,
           "artifacts": [PRIV + "/ANSWER.txt", PRIV + "/verdict.json", PRIV + "/RULE-PULSE.txt",
                         "tt-project/t1340/NOTES.md"],
           "metrics": {"S_vae": round(s, 3), "S_ramp": round(sh["ramp"], 3), "S_still": round(sh["still"], 3),
                       "P_own": round(own["P"], 3), "R_own": round(own["R"], 3), "Q_6": round(q6, 3)},
           "followups": follow, "context_gaps": []}
    return res


def main():
    test = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--test" else None
    priv = test or PRIV
    printed = ""
    if not test:
        for _ in range(12):                      # the extras' two reads take the CPU place for about 20 s
            if os.path.exists(EXTRAS_RC):
                break
            time.sleep(10)
        for _ in range(3):                       # a row file may still be being written
            p = subprocess.run([PY, "-I", "-B", R + "/tt-project/t1340/verdict1340.py"], capture_output=True, text=True)
            printed = p.stdout
            if p.returncode == 0:
                break
            time.sleep(20)
        else:
            print("finalize1340: verdict1340.py failed:", p.stderr[-600:])
            return 1
    v = json.load(open(os.path.join(priv, "verdict.json")))
    if v.get("missing") or "S_vae" not in v:
        print("finalize1340: no verdict to hand off:", v.get("verdict"), "| missing:", v.get("missing"))
        print(printed[-1500:])
        return 1
    res = build(v, priv)
    with open(os.path.join(priv, "ANSWER.txt.tmp"), "w") as f:
        f.write(res["message"] + "\n\n--- verdict1340.py, as printed ---\n" + printed)
    os.replace(os.path.join(priv, "ANSWER.txt.tmp"), os.path.join(priv, "ANSWER.txt"))
    out = os.path.join(test, "result.json") if test else os.environ.get("TTP_RESULT")
    if not out:
        print("finalize1340: TTP_RESULT is not set; ANSWER.txt is written")
        return 1
    if not test:
        rc = None
        for proj in (os.environ.get("TTP_PROJECT") or R + "/tt-project", "FastH3"):
            try:
                p = subprocess.run([R + "/tt-project/harness/bin/ttp", "obligation", "--project", proj, "--task", "1340", "receipt", "o497",
                                    f"task #1340 answer: {PRIV}/ANSWER.txt (verdict: {v['verdict']})"],
                                   capture_output=True, text=True, timeout=120)
                rc = p.returncode
                print("receipt o497 rc", rc, (p.stdout + p.stderr)[-300:])
            except (OSError, subprocess.SubprocessError) as err:
                print("receipt o497 not filed:", err)
            if rc == 0:
                break
        if rc != 0:
            res["summary"] += " The receipt for order o497 could not be filed by the script: it is still to file."
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    print("finalize1340: done hand-off written,", len(res["message"].splitlines()), "lines; verdict:", v["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
