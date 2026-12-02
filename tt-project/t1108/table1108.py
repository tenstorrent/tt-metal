#!/usr/bin/env python3
"""t1108: writes TABLE.txt of the output folder from the records (python -I; no clip is opened here).

  table1108.py <commit> [output folder]

Reads per arm <data>/out/<sha12>-<label>/{results.jsonl,setup.jsonl}, bgkept.<label>.jsonl beside this script, and
looks.json beside this script: {"<clip>": {"read": "kept" | "repainted" | "unclear", "note": "<what the stills show>"}}
(the AI's reading of the 0/50/100% stills, by RULE.txt). TABLE-notes.txt beside this script is appended as it is.
"""
import json
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t1108/out")
# 19:00 PST 12-01 (coordinator): the re-packed arms are void: Turbo through the re-pack repaints on main while the same
# request on ltx-rt keeps, so neither row says anything about main's tree
VOID = {"m025", "v1t"}
ARMS = (("m025", "Mystic 0.25", "mystic8-main"), ("v1t", "10Eros-Max Turbo", "turbo8-main"), ("hf", "HyperFlow", "hyperflow-main"), ("lx", "LightX2V", "lightx2v-main"))
WORD = {"kept": "kept on main", "repainted": "repainted on main too", "unclear": "unclear"}


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def served_look(looks, stem, seed):
    look = looks.get(f"ltxrt-served-{'m025' if stem == 'mystic8d' else 'v1t'}-ex4-s{seed}")
    return f"{look['read']}: {look['note']}" if look else "not read by this task"


def main(sha, dest):
    dest = Path(dest)
    looks = json.loads((D / "looks.json").read_text()) if (D / "looks.json").exists() else {}
    os_env = dict(TZ="America/Los_Angeles")
    import os

    os.environ.update(os_env)
    time.tzset()
    out = [
        "t1108: is the background repainted on tt-metal main? Case ex4 (the hedgehog), start frame only, 10 s (243 frames), 1344x768.",
        f"written {time.strftime('%Y-%m-%d %H:%M PST')}; the rule is RULE.txt in this folder, written before any clip was opened.",
        f"tree: tt-metal main at its tip {sha[:12]}, built in a worktree of its own; no file of main's edited.",
        "attention mode: main's own attention, all dense (main has no Sol or sparse switch); one forward a step, no guidance branch.",
        "prompt kind: the video half of ex4's prompt.txt (the text after 'Generated video:').",
        "start frame: first.jpg as image= of main's pipeline call (its fl2va path), as the served start-frame request does: EXIF-transposed, RGB,",
        "  stretched to 1344x768, VAE-encoded as the first latent frame and noised to t = 0.999, and shown to the text encoder as a picture block.",
        "seed: seed N is main's draw_request_latents with torch.Generator().manual_seed(N), the same call as the request path on ltx-rt;",
        "  each row's start-noise sha256 (video rows) is given so the ltx-rt sister task's clips can be compared.",
        "models: Mystic 0.25 and 10Eros-Max Turbo are single pruned files main's loader cannot read. BOTH went through the same driver-side",
        "  re-pack into main's layout (the folded step table unfolded again; error of the re-packed AdaLN output about 0.13% of the whole, CPU check).",
        "  HyperFlow and LightX2V are adapters on base H3, loaded by main's own turbo pipeline.",
        "export: x264 veryfast crf 17, no sharpen, yuv420p (the served stream recipe), from the lossless frames; measure and stills are of that export.",
        "measure: /home/smarton/chat-run/bgkept.py (kept_min under about 0.4 = repainted: the relayer's line; given beside the stills, never alone).",
        "stills: read by an AI on the frames at 0/50/100% of each clip; the strips (0/25/50/75/100%) are under strips/. Every cell is NEW.",
        "",
        "arm | seed | tree | forwards | attention | new | kept_50 | kept_100 | kept_min | measure says | stills read (AI) | by RULE.txt | strip | video shift | noise sha256",
    ]
    verdicts = []
    for label, name, cell in ARMS:
        o = R / f"{sha[:12]}-{label}"
        recs = {r["clip"]: r for r in lines(o / "results.jsonl")}
        setup = (lines(o / "setup.jsonl") or [{}])[-1]
        kept = {Path(r["clip"]).stem: r for r in lines(D / f"bgkept.{label}.jsonl")}
        words = []
        for seed in (42, 43, 44):
            clip = f"main-{label}-ex4-s{seed}"
            r, k, look = recs.get(clip), kept.get(clip), looks.get(clip)
            if r is None or not (dest / "clips" / f"{clip}.mp4").exists():
                out.append(f"{name} | {seed} | {sha[:12]} | - | - | not rendered | - | - | - | - | - | - | - | - | -")
                continue
            says = "-" if k is None else ("repainted" if k["kept_min"] < 0.4 else "kept")
            read = look["read"] if look else "not read yet"
            if look is None or k is None:
                word = "no verdict: " + ("stills not read yet" if look is None else "no measure")
            elif read == "unclear":
                word = "unclear"
            elif read == says:
                word = WORD[read]
            else:
                word = f"stills and measure disagree (stills decide: {WORD[read]})"
            if look and read in WORD:
                words.append(read)
            if label in VOID:
                word = f"VOID, no answer (through the re-pack: {word})"
            nums = " | ".join("-" if k is None else f"{k[x]:.2f}" for x in ("kept_50", "kept_100", "kept_min"))
            out.append(
                f"{name} | {seed} | {sha[:12]} | {r.get('events_denoise') or r['forwards']} | all dense | NEW | {nums} | {says} | "
                f"{read}{': ' + look['note'] if look and look.get('note') else ''} | {word} | strips/{clip}.jpg | "
                f"{setup.get('video_shift', '-')} | {(r.get('noise_sha256') or {}).get('video', '-')[:16]}"
            )
        if label in VOID:
            verdicts.append(
                f"{name} ({cell}): VOID, no answer about main (stills through our re-pack: {words.count('repainted')} of {len(words)} repainted; "
                "the re-pack control failed)"
            )
        elif len(words) < 2:
            verdicts.append(f"{name} ({cell}): no arm verdict ({len(words)} clip{'s' if len(words) != 1 else ''} read; the rule asks for 2 seeds)")
        else:
            top = max(("kept", "repainted", "unclear"), key=words.count)
            verdicts.append(f"{name} ({cell}): " + (f"{WORD[top]} ({words.count(top)} of {len(words)} seeds read)" if words.count(top) >= 2 else f"no arm verdict (seeds differ: {', '.join(words)})"))
    out += ["", "Per arm (at least 2 of its seeds, by RULE.txt; the stills decide where the measure differs):"] + ["  " + v for v in verdicts]
    out += [
        "  VOID (coordinator's decision, 19:00 PST 12-01): main's Mystic 0.25 and 10Eros-Max Turbo rows are void. Reason: Turbo is the control",
        "  for our driver-side re-pack; through it Turbo repaints on main (stills 3 of 3), while the same Turbo request on ltx-rt 2c54fa19e0ee",
        "  through our own driver keeps 3 of 3 (same-driver rows below: same start noise, prompt, step grid, all dense, box and export). So",
        "  these six clips show the re-pack (or the re-pack plus main), not main: they neither show the Mystic repaint on main nor clear or",
        "  blame ltx-rt. The re-pack is not repaired or debugged and gets no further job. The clips, strips and numbers stay as a record.",
        "  HyperFlow and LightX2V are loaded by main's own loader with no re-pack: their rows stand, and they answer only 'does main's tree",
        "  keep this background with these adapters' (no ltx-rt clip of the same request was rendered by this task).",
    ]
    # existing cells carried on the coordinator's order (15:32 PST update): the relayer's served-API clips, not ours
    rel = {r["clip"]: r for r in lines(D / "bgkept.relayer.jsonl")}
    if rel:
        out += [
            "",
            "Existing cells, NOT rendered by us: 'relayer, served API, 15:18-15:22 PST 12-01' (served ltx-rt tree on a serving box; clips and",
            "  strips read only: /home/smarton/chat-run/drift2/). Same case, start frame only, 10 s, 1344x768 (245 frames), 8 forwards, Sol off by",
            "  the rows' own field (all dense). export: the served stream's own x264 crf 17 (me=hex subme=2 in the file header; whether the web",
            "  path's sharpen is on cannot be read from the file), so not the same export run as our rows. The relayer's line: Mystic 0.38 / 0.59 /",
            "  0.25 (repainted on 42 and 44), Turbo 0.56 / 0.56 / 0.86 (kept). Numbers below: our own bgkept.py run on those six files (they match).",
            "  Stills of these six were read by the relayer; the three Turbo ones also by this task (strips/look/ltxrt-served-v1t-ex4-s<seed>.jpg).",
            "model | seed | tree | forwards | attention | new | kept_50 | kept_100 | kept_min | measure says | stills read by this task (AI) | strip",
        ]
        for stem, name in (("mystic8d", "Mystic 0.25"), ("turbo8", "10Eros-Max Turbo")):
            for seed in (42, 43, 44):
                k = rel.get(f"{stem}-ex4-i2v-10s_{seed}.mp4")
                if k:
                    out.append(
                        f"{name} | {seed} | served ltx-rt | 8 | all dense (Sol off) | existing (relayer, served API, 15:18-15:22 PST 12-01) | "
                        f"{k['kept_50']:.2f} | {k['kept_100']:.2f} | {k['kept_min']:.2f} | {'repainted' if k['kept_min'] < 0.4 else 'kept'} | "
                        f"{served_look(looks, stem, seed)} | /home/smarton/chat-run/drift2/{stem}-ex4-i2v-10s_{seed}.strip.jpg"
                    )
    # existing cells of the sister task (17:55 PST update: the like-for-like ltx-rt rows for the reconcile), not ours
    box = {Path(r["clip"]).stem: r for r in lines(D / "bgkept.ltxrt-box.jsonl")}
    if box:
        out += [
            "",
            "Existing cells, NOT rendered by this task: 'task #1109, same driver, blx04, 12-01' (ltx-rt 2c54fa19e0ee through our own driver on the",
            "  same box: label s000 = the Turbo file as served, job 042, 18:42 PST; s025 = Mystic 0.25, that task's same-box end). Same case, start",
            "  frame only, 10 s, 1344x768, 243 frames, 8 forwards, all dense (H3_SOL_ATTN=0, pattern dddddddd by the rows' records), ltx-rt's own",
            "  loader (no re-pack). export: the same recipe as our rows (x264 veryfast crf 17, no sharpen, from lossless frames). Copies in",
            "  clips/ltxrt-box-<arm>-ex4-s<seed>.mp4; numbers: our bgkept.py run on those copies. These are task #1109's rows to report; they are",
            "  here as the like-for-like ltx-rt side. The Turbo stills were read by this task; the Mystic ones are task #1109's read, not ours.",
            "model | seed | tree | forwards | attention | new | kept_50 | kept_100 | kept_min | measure says | stills read by this task (AI) | strip | noise sha256",
        ]
        for label, name, src in (("m025", "Mystic 0.25", "s025"), ("v1t", "10Eros-Max Turbo", "s000")):
            for seed in (42, 43, 44):
                clip = f"ltxrt-box-{label}-ex4-s{seed}"
                k, look = box.get(clip), looks.get(clip)
                if not k:
                    continue
                rec = Path(f"/home/smarton/fasth3/data/t1109/out/{src}/{src}-f8-d-s{seed}.json")
                rec = json.loads(rec.read_text()) if rec.exists() else {}
                nsha = ((rec.get("noise_sha256") or [{}])[0] or {}).get("video", "-")
                strip = f"strips/{clip}.jpg" if (dest / "strips" / f"{clip}.jpg").exists() else f"/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/strips/{src}-f8-d-s{seed}.jpg"
                out.append(
                    f"{name} | {seed} | ltx-rt 2c54fa19e0ee | 8 | all dense (Sol off) | existing (task #1109, same driver, blx04 job {rec.get('job', '-')}) | "
                    f"{k['kept_50']:.2f} | {k['kept_100']:.2f} | {k['kept_min']:.2f} | {'repainted' if k['kept_min'] < 0.4 else 'kept'} | "
                    f"{look['read'] + ': ' + look['note'] if look else 'not read by this task'} | {strip} | {nsha}"
                )
    # the adapters on ltx-rt: task #1109's cells hyperflow-ltxrt and lightx2v-ltxrt (its records and its own bgkept run, read only)
    q = Path("/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt")
    qk = {r["clip"]: r for r in lines(q / "bgkept.jsonl")}
    qi = [r for r in lines(q / "clips" / "index.jsonl") if r.get("label") in ("hf", "lx")]
    out += [
        "",
        "Existing cells, NOT rendered or read by this task: the adapters on ltx-rt, task #1109's rows (ltx-rt 2c54fa19e0ee, our own driver, blx04,",
        "  12-01; that task's records and its own bgkept.py run, read at this table's time; the stills read and the verdict are that task's to",
        "  give: /home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/TABLE.txt). Same case, start frame only, 10 s, 1344x768, same export",
        "  recipe. The attention mode is the tree's own for the adapter, as its record names it: a row that is not all dense is not like for",
        "  like with main's all-dense row.",
    ]
    if not qi:
        out.append("  none on record yet at this table's time.")
    else:
        out.append("model | seed | tree | forwards | attention (pattern run) | new | kept_50 | kept_100 | kept_min | measure says | strip | noise sha256")
        for r in sorted(qi, key=lambda r: (r["label"], r["name"])):
            k = qk.get(r["name"] + ".mp4")
            nums = " | ".join("-" if k is None else f"{k[x]:.2f}" for x in ("kept_50", "kept_100", "kept_min"))
            out.append(
                f"{'HyperFlow' if r['label'] == 'hf' else 'LightX2V'} | {r['seed']} | ltx-rt 2c54fa19e0ee | {r['forwards']} | {r.get('attention', '-')} ({r.get('pattern_ran', '-')}) | "
                f"existing (task #1109, blx04 job {r.get('job', '-')}) | {nums} | {'-' if k is None else ('repainted' if k['kept_min'] < 0.4 else 'kept')} | "
                f"{q}/strips/{r['name']}.jpg | {((r.get('noise_sha256') or [{}])[0] or {}).get('video', '-')}"
            )
    # main beside ltx-rt for the adapters, pairs of the same request only: same seed, same start-noise sha256, same sigmas
    # (main records 1 - sigma per forward), every forward dense on both
    out += [
        "",
        "Main beside ltx-rt, the adapters (main's own loader, no re-pack), pairs of the same request: same seed, same start-noise sha256,",
        "  same step grid, every forward dense on both trees, same prompt text, same box, same export recipe. Both sides' numbers are one",
        "  bgkept.py; main's stills were read by this task, the ltx-rt stills by task #1109 (its table: the adapters keep on the seeds tried).",
        "model | seed | main kept_min | ltx-rt kept_min | difference | start noise | step grid | ltx-rt attention | pair",
    ]
    for label, name in (("hf", "HyperFlow"), ("lx", "LightX2V")):
        o = R / f"{sha[:12]}-{label}"
        kept = {Path(r["clip"]).stem: r for r in lines(D / f"bgkept.{label}.jsonl")}
        for r in lines(o / "results.jsonl"):
            seed, mine = r["seed"], kept.get(r["clip"])
            theirs = [x for x in qi if x["label"] == label and x["seed"] == seed]
            dense = [x for x in theirs if set(x.get("pattern_ran") or "s") == {"d"}]
            if mine is None or not theirs:
                out.append(f"{name} | {seed} | {'-' if mine is None else format(mine['kept_min'], '.2f')} | no ltx-rt clip of this seed on record | - | - | - | - | -")
                continue
            x = (dense or theirs)[0]
            k = qk.get(x["name"] + ".mp4")
            rec = Path(f"/home/smarton/fasth3/data/t1109/out/{label}/{x['name']}.json")
            rec = json.loads(rec.read_text()) if rec.exists() else {}
            same_noise = r["noise_sha256"]["video"].startswith(((x.get("noise_sha256") or [{}])[0] or {}).get("video", "?"))
            grid, theirs_grid = [1 - v for v in r["sigmas"]], rec.get("video_sigmas", [])
            same_grid = len(theirs_grid) == len(grid) + 1 and all(abs(a - b) < 2e-5 for a, b in zip(grid, theirs_grid))
            pair = f"pairs/ex4-s{seed}-{label}-ltxrt-samedriver{'' if dense else '-dsss'}_left-main{'' if dense else '-dense'}_right.mp4"
            out.append(
                f"{name} | {seed} | {mine['kept_min']:.3f} | {'-' if k is None else format(k['kept_min'], '.3f')} | "
                f"{'-' if k is None else format(mine['kept_min'] - k['kept_min'], '+.3f')} | {'same' if same_noise else 'DIFFERS'} | "
                f"{'same' if same_grid else 'DIFFERS or not on record'} | "
                f"{'all dense (' + x['pattern_ran'] + ')' if dense else 'NOT like for like: ' + str(x.get('pattern_ran')) + ' (Sol on the s forwards); no all-dense clip of this seed'} | "
                f"{pair if (dest / pair).exists() else '-'}"
            )
    out += [
        "  Not the same on the two sides, and not checked further: the trees' own code (attention, pipeline); ltx-rt runs LightX2V with",
        "  LoFi ring matmuls (its record) and main has no such setting; the start frame is first.jpg on main and task #1109's PNG copy of",
        "  it on ltx-rt (pixels not compared by this task).",
    ]
    head = D / "TABLE-head.txt"
    if head.exists():
        out[2:2] = head.read_text().rstrip("\n").split("\n") + [""]
    notes = D / "TABLE-notes.txt"
    if notes.exists():
        out += ["", notes.read_text().rstrip()]
    tmp = dest / "TABLE.txt.tmp"
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(dest / "TABLE.txt")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt")
