"""post1257.py <cmp dir> <main clip json> <main setup.jsonl>: the one comparison of task 1257, read by RULE.txt. CPU only.
Reads ours-crf17.mp4 and main-crf17.mp4 (the served-recipe exports post1257.sh made from the lossless frames), decoded
back to yuv420p: mean Y per frame, frames 0, 40, 79, 120, 157 and the clip mean, the verdict by RULE.txt, and as support
only PSNR and PCC of Y between the two exports and the same means on the lossless frames. Writes TABLE.txt and
rows.json in the cmp dir and prints TABLE.txt (short). No time figures."""
import json
import os
import subprocess
import sys

import numpy as np

W, H = 1344, 768
FRAME = W * H * 3 // 2
PICK = [0, 40, 79, 120, 157]
PICS = 125.05  # mean luma of ex4's two pictures (task 1227)
OURS_YUV = "/home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44.yuv"
MAIN_YUV = os.environ.get("T1257_MAIN_YUV", "/home/smarton/fasth3/data/t1257/out/main-fp-d/main-fp-d-s44.yuv")
LINE_OURS = (
    "ltx-rt 51a4e808fa4c, blx04 job 477 (task 1227 arm fp-d): MINIMAX_H3_DYNAMIC_LENGTH=0 (bucketed, 52206 rows padded "
    "to rung 55296); MINIMAX_H3_AGMM_MODE, _QKV_MM_FIDELITY, _FF_UP_MM_FIDELITY, _SDPA_MM_FIDELITY not set (the tree's "
    "defaults); preset lightx2v-ref, every forward dense; VAE encoder float32. Not set like main."
)


def ys(path):
    if path.endswith(".yuv"):
        d = np.memmap(path, dtype=np.uint8, mode="r")
    else:
        cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        d = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype=np.uint8)
    assert d.size % FRAME == 0, (path, d.size)
    return d.reshape(-1, H * 3 // 2, W)[:, :H]


def means(y):
    return np.array([f.mean(dtype=np.float64) for f in y])


def r2(v):
    return round(float(v), 2)


def main():
    x, clip_json, setup_jsonl = sys.argv[1:4]
    rec = json.load(open(clip_json))
    setup = [json.loads(l) for l in open(setup_jsonl) if l.strip()][-1]
    yo, ym = ys(f"{x}/ours-crf17.mp4"), ys(f"{x}/main-crf17.mp4")
    mo, mm = means(yo), means(ym)
    n = min(len(mo), len(mm))
    pick = [i for i in PICK if i < n]
    d5 = [abs(mo[i] - mm[i]) for i in pick]
    dmean = abs(mo.mean() - mm.mean())
    noise_same = bool(rec.get("noise_same_as_ltx_rt"))
    comparable = noise_same and len(mo) == len(mm) == 158
    same = comparable and max(d5) <= 10 and dmean <= 10
    verdict = "not comparable" if not comparable else ("same as main" if same else "ours differs from main")
    psnr, pcc = [], []
    for i in range(n):
        a, b = yo[i].astype(np.float32), ym[i].astype(np.float32)
        mse = float(((a - b) ** 2).mean())
        psnr.append(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse))
        pcc.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    lo, lm = means(ys(OURS_YUV)), means(ys(MAIN_YUV))
    attrs = setup.get("attrs", {})
    rows = {
        "verdict": verdict,
        "noise_same": noise_same,
        "frames": {"ours": int(len(mo)), "main": int(len(mm))},
        "pick": pick,
        "ours": [r2(mo[i]) for i in pick],
        "main": [r2(mm[i]) for i in pick],
        "abs_diff": [r2(v) for v in d5],
        "clip_mean": {"ours": r2(mo.mean()), "main": r2(mm.mean()), "abs_diff": r2(dmean)},
        "lowest": {"ours": [r2(mo.min()), int(mo.argmin())], "main": [r2(mm.min()), int(mm.argmin())]},
        "low_by_level_line": {"ours": bool(mo.mean() < PICS - 20), "main": bool(mm.mean() < PICS - 20)},
        "under_0.85_of_frame0": {"ours": int((mo < 0.85 * mo[0]).sum()), "main": int((mm < 0.85 * mm[0]).sum())},
        "lossless": {"ours": [r2(lo[i]) for i in pick], "main": [r2(lm[i]) for i in pick],
                     "clip_mean": [r2(lo.mean()), r2(lm.mean())]},
        "psnr_y_db": {"mean": r2(np.mean(psnr)), "min": r2(np.min(psnr))},
        "pcc_y": {"mean": round(float(np.mean(pcc)), 4), "min": round(float(np.min(pcc)), 4)},
        "main_job": rec.get("job"),
        "main_tree": rec.get("tree"),
        "main_noise": rec.get("noise"),
        "main_frames_sha256": str(rec.get("frames_sha256"))[:16],
        "main_load_line": {"dit_weight_mode": setup.get("dit_weight_mode"),
                           "attrs": {k: attrs.get(k) for k in ("dynamic_length", "bucket_denoise", "agmm_mode", "dit_fsdp",
                                                               "trace_denoise", "video_shift", "audio_shift")},
                           "switches": setup.get("switches")},
        "ours_load_line": LINE_OURS,
    }
    json.dump(rows, open(f"{x}/rows.json", "w"), indent=1)
    f5 = "/".join(str(i) for i in pick)
    t = [
        f"task 1257, the one comparison, by RULE.txt (measures on the x264 veryfast crf 17 exports): {verdict}",
        f"noise same on both sides: {noise_same} (main's draw {rec.get('noise')})",
        f"mean luma at frames {f5}: ours {'/'.join(f'{mo[i]:.1f}' for i in pick)}; main {'/'.join(f'{mm[i]:.1f}' for i in pick)}",
        f"abs difference at those frames: {'/'.join(f'{v:.1f}' for v in d5)}; clip mean ours {mo.mean():.1f}, main {mm.mean():.1f}, "
        f"difference {dmean:.1f} (rule: 10 or less at each and in the mean)",
        f"lowest frame: ours {mo.min():.1f} at {int(mo.argmin())}, main {mm.min():.1f} at {int(mm.argmin())}; frames under 0.85 x "
        f"frame 0: ours {rows['under_0.85_of_frame0']['ours']}, main {rows['under_0.85_of_frame0']['main']}",
        f"low by the level line (clip mean more than 20 under {PICS}): ours {rows['low_by_level_line']['ours']}, "
        f"main {rows['low_by_level_line']['main']}",
        f"support: lossless frames at {f5}: ours {'/'.join(f'{lo[i]:.1f}' for i in pick)}; main "
        f"{'/'.join(f'{lm[i]:.1f}' for i in pick)}; PSNR(Y) mean {np.mean(psnr):.1f} dB, min {np.min(psnr):.1f}; "
        f"PCC(Y) mean {np.mean(pcc):.3f}, min {np.min(pcc):.3f}",
        f"load line, ours: {LINE_OURS}",
        f"load line, main: tree {str(rec.get('tree'))[:12]}, blx04 job {rec.get('job')}, weight mode {setup.get('dit_weight_mode')}, "
        f"dynamic_length={attrs.get('dynamic_length')}, bucket_denoise={attrs.get('bucket_denoise')}, "
        f"agmm_mode={attrs.get('agmm_mode')}, dit_fsdp={attrs.get('dit_fsdp')}; switches set in the job: "
        f"{json.dumps(setup.get('switches'))[:400]}",
    ]
    if verdict == "ours differs from main":
        t.append("not decided: the ltx-rt arm was not set like main; the deciding job is ltx-rt 51a4e808fa4c set like main.")
    open(f"{x}/TABLE.txt", "w").write("\n".join(t) + "\n")
    print("\n".join(l[:600] for l in t))


if __name__ == "__main__":
    main()
