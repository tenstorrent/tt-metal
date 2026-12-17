"""Task 2077 lip sync: SyncNet (joonson/syncnet_python, syncnet_v2.model) LSE-D / LSE-C of a clip's own video against given audio.
Face detector: S3FD (sfd_face.pth) at facedet_scale 0.25, crop_scale 0.40, min_track 100 frames, min_face_size 100 px, 25 fps (the repo's
run_pipeline.py defaults; 24 fps clips are resampled to 25 fps by its ffmpeg call); crop = the repo's 224x224 face-track crop.
LSE-D = minimum over the 15-frame offsets of the mean audio-video feature distance, LSE-C = median of that curve minus the minimum
(the repo's `conf`), per face track; the row keeps the longest track.  No face track -> lse null, face "no track".
Usage (via score2077.py sync): audio is the raw npy (muxed in a scratch mkv) so the sound is what the order measures."""
import glob
import os
import pickle
import runpy
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

D = Path("/home/smarton/fasth3/data/t2077")
CODE = D / "code-syncnet/syncnet_python-master"
W = D / "dl/syncnet-weights"


def sync_clip(label, video, wav, threads=8):
    import torch

    torch.set_num_threads(threads)
    wd = D / "sync-work" / label
    wd.mkdir(parents=True, exist_ok=False)
    mkv = wd / "in.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "pcm_s16le", "-shortest", str(mkv)], check=True)
    sys.path.insert(0, str(CODE))
    import detectors.s3fd as s3

    s3.PATH_WEIGHT = str(W / "sfd_face.pth")
    old_argv, old_cwd = sys.argv, os.getcwd()
    sys.argv = ["run_pipeline.py", "--data_dir", str(wd), "--videofile", str(mkv), "--reference", "c"]
    os.chdir(wd)
    try:
        runpy.run_path(str(CODE / "run_pipeline.py"), run_name="__main__")
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    tracks = pickle.load(open(wd / "pywork/c/tracks.pckl", "rb"))
    flist = sorted(glob.glob(str(wd / "pycrop/c/0*.avi")))
    for d in ("pyframes", "pyavi"):  # frames and the 25 fps copy are large; the face crops and tracks stay for a look
        shutil.rmtree(wd / d, ignore_errors=True)
    mkv.unlink()
    row = {"detector": "S3FD facedet_scale 0.25, min_face_size 100, min_track 100 frames @25 fps", "crop": "repo 224x224 face-track crop, crop_scale 0.40",
           "face_tracks": len(flist)}
    if not flist:
        row.update(face="no track", lse_d=None, lse_c=None, offset=None)
        return row
    from SyncNetInstance import SyncNetInstance

    s = SyncNetInstance(device="cpu")
    s.loadParameters(str(W / "syncnet_v2.model"))
    res = []
    for i, f in enumerate(flist):
        opt = Namespace(tmp_dir=str(wd / "pytmp"), reference=f"c{i}", batch_size=20, vshift=15)
        offset, conf, dists = s.evaluate(opt, videofile=f)
        m = np.mean(dists, axis=0)
        n = len(tracks[i]["track"]["frame"])
        res.append((n, float(m.min()), float(np.median(m) - m.min()), int(offset), float(np.mean(tracks[i]["proc_track"]["s"]))))
    shutil.rmtree(wd / "pytmp", ignore_errors=True)
    best = max(res)
    row.update(face="track", track_frames=best[0], lse_d=round(best[1], 3), lse_c=round(best[2], 3), offset=best[3], face_half_size_px=round(best[4], 1),
               all_tracks=[[r[0], round(r[1], 3), round(r[2], 3), r[3]] for r in res])
    return row
