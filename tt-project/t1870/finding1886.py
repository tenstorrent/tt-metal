#!/usr/bin/env python3
# t1870, project host: writes findings/FINDING-1886.md of the packet (and copies task 1886's three files beside it)
# from /home/smarton/fasth3/data/t1886 (rows-ref.json, rows-fl.json, par/accept.txt). gen1870.py appends it to the
# README. Safe to run again:  python3 -I tt-project/t1870/finding1886.py
import hashlib, json, os, shutil, time

os.environ["TZ"] = "America/Los_Angeles"
time.tzset()

S = "/home/smarton/fasth3/data/t1886"
P = "/home/smarton/fasth3/data/flash-fl-voice-packet/findings"
os.makedirs(P + "/t1886", exist_ok=True)
sha = {}
for n in ("rows-ref.json", "rows-fl.json", "par/accept.txt"):
    dst = P + "/t1886/" + os.path.basename(n)
    shutil.copyfile(S + "/" + n, dst)
    sha[n] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
rows = {c: json.load(open(f"{S}/rows-{c}.json")) for c in ("ref", "fl")}
L = []
A = L.append
A("## Finding added " + time.strftime("%H:%M PST %m-%d") + ": encoding the voice at its own length (ltx-rt 0ef5cfaa8ead, task 1886) does not bring the voice back")
A("")
A("- Every clip of this packet was rendered on tree bd5ff4ccf50e, **before** ltx-rt 0ef5cfaa8ead (on ltx-rt since 06:19 PST 12-14). Until that "
  "commit Flash padded the reference voice with zeros to a fixed length before the voice encoder; since it, Flash encodes the voice at its own "
  "length, as the authors' code does. The clips were not rendered again (no duplicate render campaign): the likeness is in the same range after it.")
A("- Task 1886 rendered both sides from the same noise on yyz2-d30u08 through the broker (6 forwards, seeds 42-44) and read the likeness with the "
  "ECAPA model of this packet (whole track / speaking span; line 0.68). PSNR Y of frame 0 and of the last frame against the two pictures, before / after.")
A("")
A("| case | seed | likeness before (zero pad) | likeness after (own length) | frame 0 dB | last frame dB |")
A("|---|---|---|---|---|---|")
names = {"fl": "hedgehog case of this packet (arm v6 without its forward dump)", "ref": "task 1793's speaker case (task 1842's arm c)"}
for c in ("fl", "ref"):
    sp = {"before": [], "after": []}
    for p in rows[c]["pairs"]:
        b, a = p["before"], p["after"]
        sp["before"].append(b["voice_cos"]["span"]); sp["after"].append(a["voice_cos"]["span"])
        A(f"| {names[c]} | {p['key'][1:]} | {b['voice_cos']['whole']:.4f} / {b['voice_cos']['span']:.4f} | {a['voice_cos']['whole']:.4f} / {a['voice_cos']['span']:.4f} "
          f"| {b['vs_first']['psnr_y']:.2f} / {a['vs_first']['psnr_y']:.2f} | {b['vs_last']['psnr_y']:.2f} / {a['vs_last']['psnr_y']:.2f} |")
    m = {k: sum(v) / len(v) for k, v in sp.items()}
    A(f"| {names[c]} | mean, speaking span | {m['before']:.3f} | {m['after']:.3f} | | |")
A("")
A("- Reading: the zero pad before the voice encoder is ruled out as the cause of the lost voice on this cell. No row crosses 0.68 on either side.")
A("- Both cases carry both pictures: task 1886's cell `ref` is task 1842's arm c, whose references are the first and last anchors and the voice "
  "(`kit/drive1842.py` lines 245-248; its frame 0 and last frame hold the pictures at 38.7 and 40.2 dB). So with first + last pictures the speaker "
  "case reads 0.48-0.63 and the hedgehog case 0.02-0.08: the two pictures alone do not explain the loss here. The cases differ in pictures, prompt, "
  "voice file and packed length before the pad (78205 rows here, 78025 there, both padded to 79872). Why this case loses the voice (conditioning "
  "order, mask or strength against the authors' code, or scene and prompt) is ltx-rt-mac's diagnosis to design; FastH3 runs the jobs it names.")
A("- The device voice encoder alone against the authors' fp32 encoder (task 1886's acceptance, `findings/t1886/accept.txt`, 68 rows, tolerance 5 %, "
  "all pass): on random input 0.29-0.43 % mean relative error; on the real voice the last row 0.28 %, the last 15 rows 0.35 %, the rows before "
  "them 2.59 % (max abs 0.56). Task 1886's summary of the same: 2.51 % on the real voice against 0.3-0.9 % on random input, sitting in a few rows "
  "(row 30 of 255 RMSE 0.25, row 74 0.11, median 0.016), the same before and after the change; not searched further.")
A("- Files (copies, read-only source `/home/smarton/fasth3/data/t1886/`): " + "; ".join(
    f"`findings/t1886/{os.path.basename(n)}` sha256 {h}" for n, h in sha.items()) + ". Task 1886's clips and logs stay on the box: "
  "`/mnt/raid/smarton/fasth3-d30u08/t1886/out/{before,after}/{fl,ref}`.")
open(P + "/FINDING-1886.md", "w").write("\n".join(L) + "\n")
print(P + "/FINDING-1886.md", len(L), "lines")
