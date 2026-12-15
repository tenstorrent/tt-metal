#!/usr/bin/env python3
# task 1937: the ledger keeps 300 characters of an entry's text, so the entries that name files task 1937 removed
# get a full text of at most 300 characters that says what is gone. usage: ledger-edit2.py [--go]
import subprocess, sys
go = "--go" in sys.argv
NEW = {
 "9660": "task 1707: folder t1707 (job files, outputs) in FastH3's lane folder, for the audio-reference timing jobs of message id 5000. Its models/minimax-h3/transformer_ref (62 G, from public Hugging Face) was removed by task 1937 on 12-15 14:27 PST (sha256 equal at the public source; refetch 5 min)",
 "8515": "task 1617: tasks/t1617.env, in/drive_flash1617.py, bin/job1617.sh, out/t1617*, jobs/fl*,tx*,kf* under /mnt/raid/smarton/fasth3-c21u08 (Flash low-res first forward arms, order o639). Task 1937 removed 12-15: 72 files of out/t1617fl, out/t1617flb (0.84 G, sha256 equal on the project host)",
 "8827": "FastH3 task 1686 picture jobs (Flash 10 s text, stock against LoFi arms): job folder t1686 and staged tree in FastH3's lane folder (change 8470); no device change. Task 1937 removed 12-15 14:25 PST: 90 files of t1686/out (9.8 G, sha256 equal on the project host), t1686/cache/jit-ee42344e8464",
 "8987": "FastH3 task 924 (Sol-H3-VAE decode): tree-606bbb2b9876, folder t924 (drivers, CPU reference, latent, weights 6.5 GB), out/t924l, out/t924v, t924-a, t924-b, bin/job924.sh, bin/box924.sh in FastH3's lane folder. Task 1937 removed 12-15: 2 files of out/t924v (1.4 G), 25 of t924/ref (copies on blx04)",
 "9086": "FastH3 task 1700 picture jobs (Flash 10 s text, stock and LoFi arms, scene sc1): job folder t1700 with staged tree tree-d9649bb06011, env files, clip records, frame packs in FastH3's lane folder; no device change. Task 1937 removed 12-15: 58 files of t1700/out (2.3 G, sha256 equal on blx04)",
 "9699": "FastH3 task 1712: folder t1712 (job script, driver, out/, jobs/, pack/: as-served clips and records) in FastH3's lane folder /mnt/raid/smarton/fasth3-c21u08. Task 1937 removed 12-15 14:25 PST: 27 files of pack (4.6 G), 36 of out (0.25 G), 2 of tree-2714361fe8e8 (sha256 equal on blx04)",
 "9777": "FastH3 task 1713 (Flash low-res-first A/B jobs): in FastH3's lane folder bin/job1713.sh, in/t1713/drive_flash1713.py, tasks/t1713ab-{l4,l3,l2,m2}.env, models/upscaler/upscaler.safetensors (364 MB, sha256 e45171c819d6e80b), out/t1713-*, jobs/t1713*. Task 1937 removed 12-15: 45 files of out/t1713-*",
}
for i, t in NEW.items():
    assert len(t) <= 300, (i, len(t))
    print(i, len(t))
    if go:
        r = subprocess.run(["ttp", "machines", "change", "edit", i, "--what", t], capture_output=True, text=True)
        print("  rc", r.returncode, (r.stdout + r.stderr).strip()[:90])
