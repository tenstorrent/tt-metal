#!/usr/bin/env python3
"""Task #1150: writes pairs1150.json, the list of clips and pairs post1150.py works from (and the page's text sections,
read from sections1150.json when it exists)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = "/home/smarton/fasth3/private/four-defaults"
HF = "/home/smarton/chat-run/hf"
TC = "/home/smarton/fasth3/private/turbo-sampler/clips"
S3 = "/home/smarton/fasth3/private/sulphur3/clips"
R25, R40, R50 = "/home/smarton/fasth3/data/t1125/out", "/home/smarton/fasth3/data/t1140/out", "/home/smarton/fasth3/data/t1150/out"
FILT = f"{OUT}/pairs/reconcile/filtered"
clips, pairs = {}, []


def clip(key, path, label, scene, model, forwards, four, source, **more):
    clips[key] = {"path": path, "label": label, "scene": scene, "model": model, "forwards": forwards, "four": four, "source": source, **more}


def pair(name, a, b, scene, title, counts, **more):
    pairs.append({"name": name, "a": a, "b": b, "scene": scene, "title": title, "counts": counts, **more})


EM, MY, SU = "ErosMax low-step file (v1t)", "ErosMax + Mystic 0.25 (v1tm025)", "Sulphur 3 (s3.safetensors)"
# front-door clips of the chat agent (read only): f301 serves the four on, f302 the four off (release c75421de8)
for mode, short, model, fw in (("erosmax8", "v1t8", EM, 8), ("erosmax4", "v1t4", EM, 4), ("mystic8", "m8", MY, 8)):
    what = {"erosmax8": "ErosMax 8 steps", "erosmax4": "ErosMax 4 steps", "mystic8": "ErosMax + Mystic 8 steps"}[mode]
    for scene, sub, tail in (("ex4", "row44", "ex4-i2v-s44"), ("alley", "alley", "alley-s6")):
        clip(f"fd301-{short}-{scene}", f"{HF}/{sub}/{mode}-{tail}.mp4", f"f301 front door: {what}, the four on (as served; f301 filters its encode)", scene, model, fw, "on",
             "front door f301 (the chat agent's clip)")
        clip(f"fd302-{short}-{scene}", f"{HF}/canary/{mode}-{tail}.mp4", f"f302 front door: {what}, the four off", scene, model, fw, "off", "front door f302 (the chat agent's clip)")
    clip(f"fd302-{short}-ex4-f", f"{FILT}/f302-{mode}-ex4-i2v-s44-filter.mp4", f"f302 front door: {what}, the four off, f301's filter applied afterwards", "ex4", model, fw, "off",
         "made here from the f302 clip (decode, f301's filter, crf 17)", filter_of=f"fd302-{short}-ex4")
# task #1125's blx04 clips (tree 3159993419c8, its driver)
clip("j155", f"{TC}/v1t-ex4i-10-f8-e-s44.mp4", "blx04 job 155 (task 1125): ErosMax 8 forwards, the four on", "ex4", EM, 8, "on", "task #1125, blx04 job 155",
     record=f"{R25}/v1t/v1t-ex4i-10-f8-e-s44.json")
clip("j165", f"{TC}/v1t.b-ex4i-10-f8-e-s44.mp4", "blx04 job 165 (task 1125): ErosMax 8 forwards, the four off", "ex4", EM, 8, "off", "task #1125, blx04 job 165",
     record=f"{R25}/v1t.b/v1t.b-ex4i-10-f8-e-s44.json")
clip("j171", f"{TC}/m025-ex4i-10-f8-e-s44.mp4", "blx04 job 171 (task 1125): ErosMax + Mystic 8 forwards, the four on", "ex4", MY, 8, "on", "task #1125, blx04 job 171",
     record=f"{R25}/m025/m025-ex4i-10-f8-e-s44.json")
for key, src, what, four in (("j155f", "job155-filter", "job 155 (four on) with f301's filter applied afterwards", "on"), ("j165f", "job165-filter", "job 165 (four off) with f301's filter", "off"),
                             ("j155r", "job155-again", "job 155 (four on) encoded once more without a filter (control)", "on")):
    clip(key, f"{FILT}/{src}.mp4", f"blx04 {what}", "ex4", EM, 8, four, "made here from task #1125's clip (reconcile1150.sh)")
clip("j171f", f"{FILT}/job171-filter.mp4", "blx04 job 171 (Mystic, four on) with f301's filter applied afterwards", "ex4", MY, 8, "on", "made here from task #1125's clip (reconcile1150.sh)")
# task #1140's Sulphur 3 clips at 49 forwards (tree b6a097564b9a, its driver)
for scene, tok, ja, jb in (("ex4", "ex4s-10-f49-{}-s44", "156", "142"), ("alley", "alley-10-f49-{}-s6", "154", "140")):
    clip(f"s3a-{scene}", f"{S3}/s3-{tok.format('a')}.mp4", f"blx04 job {ja} (task 1140): Sulphur 3, 49 forwards, tree defaults (the four on)", scene, SU, 49, "on", f"task #1140, blx04 job {ja}",
         record=f"{R40}/s3/s3-{tok.format('a')}.json")
    clip(f"s3d-{scene}", f"{S3}/s3-{tok.format('d')}.mp4", f"blx04 job {jb} (task 1140): Sulphur 3, 49 forwards, the four off at hifi4, step cache off", scene, SU, 49,
         "off (hifi4, with the step cache off and the VAE decoder at HiFi4)", f"task #1140, blx04 job {jb}", record=f"{R40}/s3.d/s3-{tok.format('d')}.json")
# this task's split arms on the served tree 9cf21b09f31b (hedgehog start frame seed 44, 8 forwards)
ARMS = (("e0", "v1t", "the four on", "on"), ("e1", "v1t.b", "the four off", "off"), ("ox", "v1t.ox", "only ring SDPA off (hifi2), the other three on", "SDPA off only"),
        ("og", "v1t.og", "only the matmul mode off (accurate), the other three on", "matmul mode off only"), ("of", "v1t.of", "only FF-up off (hifi2), the other three on", "FF-up off only"),
        ("oq", "v1t.oq", "only to_qkv off (hifi2), the other three on", "to_qkv off only"))
for key, label, what, four in ARMS:
    clip(key, f"{OUT}/clips/{label}-ex4s-10-f8-a-s44.mp4", f"blx04 (task 1150, served tree): ErosMax 8 forwards, {what}", "ex4", EM, 8, four, f"this task, chain {key}",
         record=f"{R50}/{label}/v1t-ex4s-10-f8-a-s44.json")

# this task's own pairs on the served tree (the 09:15 PST 12-02 update): ErosMax + Mystic at 8 forwards, the low-step ErosMax
# file at 4 forwards and its alley clip at 8, the four on (A) against the four off (B); full attention, no low-res stage
NEW = (("m8", "v1tm025", MY, 8, "ErosMax + Mystic 8 forwards", "chain ma", "chain mb"), ("t4", "v1t", EM, 4, "ErosMax 4 forwards", "chain e0", "chain e1"),
       ("t8", "v1t", EM, 8, "ErosMax 8 forwards", "chain e0", "chain e1"))
for short, stem, model, fw, what, ca, cb in NEW:
    for scene, tok in (("ex4", f"ex4s-10-f{fw}-a-s44"), ("alley", f"alley-10-f{fw}-a-s6")):
        if (short, scene) == ("t8", "ex4"):
            continue  # that pair is the split's ends (e0, e1)
        for arm, label, text, four, chain in (("a", stem, "the four on", "on", ca), ("b", stem + ".b", "the four off", "off", cb)):
            clip(f"{short}{arm}-{scene}", f"{OUT}/clips/{label}-{tok}.mp4", f"blx04 (task 1150, served tree): {what}, {text}", scene, model, fw, four, f"this task, {chain}",
                 record=f"{R50}/{label}/{stem}-{tok}.json")

OURS = "counts: both clips ours on blx04, one encode, the same start noise"
FD = "front door: f301 against f302, same request; static regions get no verdict (only f301 filters its encode)"
HEDGE, ALLEY = "hedgehog start frame, seed 44", "alley, seed 6"
OWN = OURS + "; served tree 9cf21b09f31b, this task's driver, full attention, no low-res stage"
pair("own-m8-ex4", "m8a-ex4", "m8b-ex4", "ex4", f"ErosMax + Mystic, 8 forwards, {HEDGE}: ours on blx04 (cell mystic8-ex4)", OWN)
pair("own-m8-alley", "m8a-alley", "m8b-alley", "alley", f"ErosMax + Mystic, 8 forwards, {ALLEY}: ours on blx04 (cell mystic8-alley)", OWN)
pair("own-v1t4-ex4", "t4a-ex4", "t4b-ex4", "ex4", f"ErosMax low-step file, 4 forwards, {HEDGE}: ours on blx04", OWN)
pair("own-v1t4-alley", "t4a-alley", "t4b-alley", "alley", f"ErosMax low-step file, 4 forwards, {ALLEY}: ours on blx04", OWN)
pair("own-v1t8-alley", "t8a-alley", "t8b-alley", "alley", f"ErosMax low-step file, 8 forwards, {ALLEY}: ours on blx04", OWN)
pair("own-v1t8-ex4", "j155", "j165", "ex4", f"ErosMax low-step file, 8 forwards, {HEDGE}: blx04 jobs 155 and 165 of task 1125", OURS + " (tree 3159993419c8, task 1125's driver)")
pair("fd-v1t8-ex4", "fd301-v1t8-ex4", "fd302-v1t8-ex4", "ex4", f"ErosMax low-step file, 8 steps, {HEDGE}: front door", FD, static_verdict=False, b_filtered="fd302-v1t8-ex4-f")
pair("fd-v1t8-alley", "fd301-v1t8-alley", "fd302-v1t8-alley", "alley", f"ErosMax low-step file, 8 steps, {ALLEY}: front door", FD)
pair("fd-v1t4-ex4", "fd301-v1t4-ex4", "fd302-v1t4-ex4", "ex4", f"ErosMax low-step file, 4 steps, {HEDGE}: front door", FD, static_verdict=False, b_filtered="fd302-v1t4-ex4-f")
pair("fd-v1t4-alley", "fd301-v1t4-alley", "fd302-v1t4-alley", "alley", f"ErosMax low-step file, 4 steps, {ALLEY}: front door", FD)
pair("fd-m8-ex4", "fd301-m8-ex4", "fd302-m8-ex4", "ex4", f"ErosMax + Mystic, 8 steps, {HEDGE}: front door (cell mystic8-ex4)", FD, static_verdict=False, b_filtered="fd302-m8-ex4-f")
pair("fd-m8-alley", "fd301-m8-alley", "fd302-m8-alley", "alley", f"ErosMax + Mystic, 8 steps, {ALLEY}: front door (cell mystic8-alley)", FD)
S3C = "task 1140's clips, both ours on blx04; B is stricter than the four off (hifi4, step cache off, VAE decoder HiFi4)"
pair("s3-49-ex4", "s3a-ex4", "s3d-ex4", "ex4", f"Sulphur 3, 49 forwards, {HEDGE}: blx04 jobs 156 and 142 of task 1140", S3C)
pair("s3-49-alley", "s3a-alley", "s3d-alley", "alley", f"Sulphur 3, 49 forwards, {ALLEY}: blx04 jobs 154 and 140 of task 1140", S3C)
SP = "the split, served tree 9cf21b09f31b, this task's driver, the same start noise"
pair("split-ends", "e0", "e1", "ex4", f"Split ends: ErosMax low-step file, 8 forwards, {HEDGE}: the four on against the four off", OURS + "; " + SP)
for key, what in (("ox", "ring SDPA"), ("og", "the matmul mode"), ("of", "FF-up"), ("oq", "to_qkv")):
    pair(f"split-{key}", "e0", key, "ex4", f"Split: only {what} off against the four on ({HEDGE}, 8 forwards)", SP)
pair("check-tree", "j155", "e0", "ex4", f"Check: the four on twice, task 1125's job 155 (tree 3159993419c8) against this task's arm (served tree), {HEDGE}",
     "check only: the same arm from two trees and drivers, no verdict")
pair("check-route", "fd301-v1t8-ex4", "e0", "ex4", f"Check: the four on twice, f301 front door against this task's blx04 arm, {HEDGE}", "check only: the same arm by two routes, no verdict")

extra = json.loads((HERE / "sections1150.json").read_text()) if (HERE / "sections1150.json").exists() else {}
cfg = {"clips": clips, "pairs": pairs, "page_notes": extra.get("page_notes", []), "sections": extra.get("sections", {})}
(HERE / "pairs1150.json.tmp").write_text(json.dumps(cfg, indent=1) + "\n")
(HERE / "pairs1150.json.tmp").replace(HERE / "pairs1150.json")
print(f"wrote pairs1150.json: {len(clips)} clips, {len(pairs)} pairs; longest label {max(len(v['label']) for v in clips.values())}")
