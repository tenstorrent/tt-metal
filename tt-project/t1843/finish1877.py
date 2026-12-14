#!/usr/bin/env python3
"""Task 1877 (continues task 1843): build the texts of the finish from the clip rows. No device, no render, no send.

  finish1877.py OUT_DIR [RESULT_JSON]

Reads   /home/smarton/fasth3/data/flash-drift/t1843/rows/clip-bf16-vs-fp32.txt   (clip1843.sh: authors' bf16 clip
        against the authors' fp32 clip) and task 1792's row of our served arm against the same fp32 clip.
Writes  OUT_DIR/note.txt (the ROWS note line), reply.txt (the note to ltx-rt-mac, under 1000 characters),
        section.md (the NOTES.md section) and, when RESULT_JSON is given, the hand-off.
Exit 1 with one line when the rows are not what the two lines need (no FINAL line, other frame count or size).
"""
import json
import re
import subprocess
import sys

D = "/home/smarton/fasth3/data/flash-drift/t1843"
ROWS = f"{D}/rows/clip-bf16-vs-fp32.txt"
OURS = "/home/smarton/fasth3/data/flash-authors-ref/rows/text-clip-dense.txt"
FINAL = re.compile(r"^FINAL .*?: PSNR ([\d.]+) dB \(min ([\d.]+)\) \| PCC ([\d.]+) \(min ([\d.]+)\) \| flicker ours/ref (\S+)", re.M)
SHAPE = re.compile(r"^clipcmp .*?: (\d+) frames compared, (\d+x\d+)", re.M)
BOTH = re.compile(r"blocks still in both: ours ([\d.]+)\s+ref ([\d.]+)\s+ours/ref ([\d.]+)")
FLICK = re.compile(r"^\s+ours ([\d.]+)\s+ref ([\d.]+)\s+ours/ref ([\d.]+)", re.M)


def read(path, what):
    try:
        text = open(path).read()
    except OSError as e:
        sys.exit(f"finish1877: {what}: {e}")
    m, s = FINAL.search(text), SHAPE.search(text)
    if not m or not s:
        sys.exit(f"finish1877: {what}: no FINAL or shape line in {path}")
    f, b = FLICK.search(text), BOTH.search(text)
    return {"psnr": float(m[1]), "psnr_min": float(m[2]), "pcc": float(m[3]), "pcc_min": float(m[4]), "flicker": m[5],
            "frames": int(s[1]), "size": s[2],
            "flick_abs": (float(f[1]), float(f[2])) if f else None, "flick_both": float(b[3]) if b else None}


def main():
    out = sys.argv[1]
    a, o = read(ROWS, "the control's clip rows"), read(OURS, "task 1792's row")
    if (a["frames"], a["size"]) != (o["frames"], o["size"]):
        sys.exit(f"finish1877: the control's clip is {a['frames']} frames {a['size']}, ours {o['frames']} frames {o['size']}: "
                 "the two lines are not the same measure")
    now = subprocess.run(["date", "+%H:%M %Z %m-%d"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True).stdout.strip()
    theirs = (f"PSNR {a['psnr']:.2f} dB (min {a['psnr_min']:.2f}), PCC {a['pcc']:.4f} (min {a['pcc_min']:.4f}), "
              f"still-area flicker against fp32 {a['flicker']} x")
    ours = (f"PSNR {o['psnr']:.2f} dB (min {o['psnr_min']:.2f}), PCC {o['pcc']:.4f} (min {o['pcc_min']:.4f}), "
            f"still-area flicker against fp32 {o['flicker']} x")
    gap = f"theirs minus ours: PSNR {a['psnr'] - o['psnr']:+.2f} dB, PCC {a['pcc'] - o['pcc']:+.4f}"
    case = f"text, seed 42, 6 forwards, {a['frames']} frames {a['size']}, luma, each clip against the authors' fp32 clip"
    line1 = f"authors' bf16 clip (their code on CPU): {theirs}"
    line2 = f"our clip (task #1792, served arm dense, ltx-rt 721c4cfd08d2): {ours}"
    note = (f"ROWS flash authors bf16 clip vs fp32: {case}. {line1}. {line2}. {gap}. Final video latent PCC of the same "
            f"two runs: 0.938 theirs, 0.880 ours. Rows: {ROWS}")
    reply = ("No request, a result for your Flash work: the last open row of task 1843's hand-over, the clip of the "
             f"authors' bf16 control. Case: {case}. (1) {line1}. (2) {line2}. {gap}; final video latent PCC of the same "
             f"two runs 0.938 theirs, 0.880 ours. Rows on g15blx04: {ROWS}; ours: {OURS}. You own what to do with it "
             "(order 5751); FastH3 changed nothing on ltx-rt and reruns nothing. [Authored by AI]")
    if len(reply) >= 1000:
        sys.exit(f"finish1877: the reply is {len(reply)} characters, over the 1000 of the spec")
    extra = ""
    if a["flick_abs"]:
        extra = (f" Flicker values: bf16 {a['flick_abs'][0]:.3f}, fp32 {a['flick_abs'][1]:.3f}"
                 + (f"; on blocks still in both clips the ratio is {a['flick_both']:.3f}" if a["flick_both"] else "") + ".")
    section = f"""
## State at {now} (task 1877, continues this task): the control's clip rows are in; nothing is left

- The authors' bf16 control (pid 2113660 on yyz2-d30u08) ended by itself; `clip1843.sh` copied its clip, `run.log` and
  the watcher's end table to `{D}/` and ran task 1792's `clipcmp1792.py` through fasth3-cpu.
- **Clip rows** ({case}; `{ROWS}`):
  - {line1}.{extra}
  - {line2}.
  - {gap}. Final video latent PCC of the same two runs: 0.938 theirs, 0.880 ours.
- Sent: the `ROWS flash authors bf16 clip vs fp32` note line and the reply to ltx-rt-mac on note 099500074bcf7011.
  No device job, no render, no fix (order 5751: ltx-rt-mac owns what to do).
"""
    open(f"{out}/note.txt", "w").write(note + "\n")
    open(f"{out}/reply.txt", "w").write(reply + "\n")
    open(f"{out}/section.md", "w").write(section)
    if len(sys.argv) > 2:
        msg = (f"Flash, the clip of the authors' own bf16 run beside ours ({case}):\n- {line1}\n- {line2}\n{gap}. "
               "Final video latent PCC of the same two runs: 0.938 theirs, 0.880 ours.\n"
               "ltx-rt-mac has both lines (reply on its note 099500074bcf7011) and owns what to do. "
               "No device job, no render and no change on ltx-rt.")
        res = {
            "status": "done",
            "summary": (f"The authors' bf16 control ended and its clip was compared with the authors' fp32 clip on blx04 "
                        f"(CPU only, clipcmp1792.py through fasth3-cpu): {theirs}. Ours against the same fp32 clip "
                        f"(task #1792, served arm dense): {ours}. {gap}. The ROWS note is posted, the two lines went to "
                        "ltx-rt-mac as a reply on note 099500074bcf7011 and tt-project/t1843/NOTES.md has them. "
                        "No device job, no render, nothing on ltx-rt."),
            "message": msg,
            "no_push": "measurement only: rows, notes and the finish scripts under tt-project/t1843",
            "outcome": "kept",
            "artifacts": [ROWS, f"{D}/rows/clip-bf16-vs-fp32/clipcmp.json", f"{D}/cmp/ref-bf16-vs-fp32-end.txt",
                          "tt-project/t1843/NOTES.md", "tt-project/t1843/finish1877.sh", "tt-project/t1843/finish1877.py"],
            "metrics": {"authors_bf16_clip_psnr_db": a["psnr"], "authors_bf16_clip_psnr_min_db": a["psnr_min"],
                        "authors_bf16_clip_pcc": a["pcc"], "authors_bf16_clip_pcc_min": a["pcc_min"],
                        "authors_bf16_clip_flicker_vs_fp32": a["flicker"],
                        "ours_dense_clip_psnr_db": o["psnr"], "ours_dense_clip_pcc": o["pcc"],
                        "ours_dense_clip_flicker_vs_fp32": o["flicker"], "frames": a["frames"], "size": a["size"]},
            "tried": [{"title": "clip of the authors' bf16 control against their fp32 clip", "outcome": "kept",
                       "result": f"PSNR {a['psnr']:.2f} dB, PCC {a['pcc']:.4f}; ours {o['psnr']:.2f} dB, {o['pcc']:.4f}"}],
            "context_gaps": [],
            "followups": [],
        }
        json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(note)


if __name__ == "__main__":
    main()
