# FastH3 items lost on yyz2-d30u08 and yyz2-d35u02

Summary (written 12-15, PST). Both boxes were handed to Prodia and re-installed 12-15. FastH3 ledger entries were closed about 10:15 PST 12-15 without running undos: 117 on d30u08, 17 on d35u02. Counts below are items named in the tables.

- yyz2-d30u08 (bh-glx-803-d30u08): lane folder /mnt/raid/smarton/fasth3-d30u08, plus the folders /mnt/raid/smarton/fasth3-t1793, -t1841, -t1843, -t1874, -t1876, -t1895 and fasth3-checks. By kind: 42 trees, 9 weight sets, 12 kernel/device caches, 39 kit/bin folders, 73 per-task result folders, 3 CPU-render folders, 13 other (lane folder, builds, venvs, checks stage).
- d30u08, lost with no copy on blx04: the lane build of ba296b215de6; the lane venv and the venv of task 1843; the 40 GB card file (task 1735), v1t and MysticXXX_MMH3-V5 weights (task 1737); the author tree and prebuilt main of task 1672; builds, hook trees, patch files and scripts of task 1874; the main build of task 1899; the checks stage (task 1799, can be made again); kit scripts of tasks 1631, 1652, 1725, 1783, 1803, 1814, 1862; results of tasks 1783, 1809, 1814, 1842, 1862, 1916, 1925, and the logs and outputs of 1926 and 1930.
- yyz2-d35u02 (bh-glx-803-d35u02): lane folder /mnt/raid/smarton/fasth3-d35u02, plus /mnt/raid/smarton/fasth3-t1792, -t1825fold, -t1841, -t1895. By kind: 2 trees, 3 weight sets, 1 kernel/device cache, 4 kit/bin folders, 1 per-task result folder, 5 CPU-render folders, 2 other (lane folder, venv).
- d35u02, lost with no copy on blx04: the lane venv; the fused v1tm025.safetensors (40 GB; the recipe is kept); the 26 GB Flash reference weights of task 1841 (the 28 GB set at D/flash/ref2va_bf16 was not compared); the venvs of fasth3-t1792, -t1825fold, -t1841; the frames and latents (about 8 GB) of task 1825.
- Trees can be rebuilt from git, caches rebuild on first use, and most scripts, rows and clips were copied here earlier. Raw frames (frames.yuv) were mostly not copied.

Legend: D = /home/smarton/fasth3/data, T = /home/smarton/fasth3/tt-metal/tt-project, M = /home/smarton/models. L = the lane folder on that box. A path in the last column is a folder or file on this host (blx04) that was checked to exist; its contents were not compared with the box file by file. "none found" means no copy was found in the places listed in the task. Raw frame files (frames.yuv) were mostly not copied, as the task notes say. Counts in the summary are items named in the table.


## yyz2-d30u08 (bh-glx-803-d30u08), lane folder /mnt/raid/smarton/fasth3-d30u08

L = /mnt/raid/smarton/fasth3-d30u08 (task folders and kit folders named below are under it unless a full path is given).

| task | ledger ids | on the box (kind) | copy on the project host |
|---|---|---|---|
| task #924 | 8988 | staged tree tree-606bbb2b9876 (tree) | rebuildable (commit 606bbb2b9876 in git) |
| task #924 | 8988 | L/t924 Sol-H3-VAE weights (6.5 GB) (weights) | D/t915/sol-h3-vae/sol_h3_vae.safetensors |
| task #924 | 8988 | L/t924 drivers, reduced CPU reference, bin/job9* scripts (kit) | T/t924 |
| task #924 | 8988 | L/out/t924l, L/out/t924v, job folders L/t924-a, L/t924-b, latent (result) | D/t924 |
| task #1588 | 8450 | L = /mnt/raid/smarton/fasth3-d30u08, the whole lane folder (parts listed in the next rows) (other) | see the rows of this task |
| task #1588 | 8450 | L/build-* : built tt-metal files for ltx-rt ba296b215de6 (other) | none found (commit ba296b215de6 is in git, so a new build is possible) |
| task #1588 | 8450 | L python venv (other) | none found |
| task #1588 | 8450 | L/models : H3 and HyperFlow Flash weights (weights) | M/minimax-h3, D/flash/fl2va_bf16, D/flash/ref2va_bf16 |
| task #1588 | 8450 | L/cache : device caches (cache) | cache, rebuilt on first use |
| task #1588 | 8450 | L/out, L/jobs : job output (result) | D/t1588 |
| task #1631 | 8558 | L/bin/job1631.sh, L/in/drive_flash1631.py, L/in/export1631.py (kit) | none found |
| task #1631 | 8564 | staged tree tree-e22a55b68f4d (hard-link copy of tree-e6b750851e27 plus 5 files) (tree) | rebuildable (commit e22a55b68f4d in git) |
| task #1631 | 8558, 8564 | L/out/t1631tx10, L/out/t1631hd*, L/jobs/tx10*, L/tasks/t1631-head.env (result) | D/t1631/rows, D/t1631/lane |
| task #1652 | 8711, 8734, 8754 | L/in/hook1652.py, L/bin/job1652.sh, L/bin/abjob1652.sh, L/in/drive_flash1652.py, L/tasks/t1652-*.env (kit) | none found |
| task #1652 | 8734 | L/build-d376121a6dc3 (about 2 GB) (other) | D/builds/d376121a6dc3 |
| task #1652 | 8734, 8769 | staged trees tree-72fdc3112d9d, tree-acbfaec90d1d (256 MB each; entry 8734 also names other tree-* folders) (tree) | rebuildable (commit 72fdc3112d9d, acbfaec90d1d in git) |
| task #1652 | 8711, 8734, 8754, 8769 | L/out/win1652t, win1652e, lz1652-*, ss1652* (about 0.4 GB lossless frames a clip), t1652q, L/jobs/t1652-* (result) | D/t1652/RESULT-win1652.txt, D/t1652/out, D/t1652/jobs (lossless frames not checked) |
| task #1661 | 8753 | staged trees tree-68a82269c1e7, tree-29a433ebbce3 (tree) | rebuildable (commit 68a82269c1e7, 29a433ebbce3 in git) |
| task #1661 | 8753 | L/out/ and job output of the warm-up proof and the balanced-pin pairs (result) | D/t1661/out, D/t1661/post |
| task #1663 | 8731 | L/models/minimax-h3/transformer_ref (62 GB) (weights) | M/minimax-h3/transformer_ref |
| task #1663 | 8731 | L/models LightX2V ref2v v1.0 adapter (1.3 GB) (weights) | M/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (entry does not say 4-step or 8-step) |
| task #1663 | 8731 | L/cache/dit converted transformer_ref leaf (63 GB) (cache) | cache, rebuilt on first use |
| task #1663 | 8743 | L/bin/box1663.sh, L/bin/job1663.sh (kit) | T/t1663 |
| task #1663 | 8743 | L/jobs/1663-*, DONE-ref1663, tmp/box1663.*, tmp/hf-ref1663.log, models/minimax-h3/.cache (result) | D/t1663 |
| task #1666 | 8783 | L/bin job bodies replaced from the ported tracked copies (stop path of commit 610bb9728a6a) (kit) | T/t1666 (commit 610bb9728a6a in git) |
| task #1667 | 8773, 8778 | staged trees tree-88aa69b23bb0, tree-4ffa7ad671bf (tree) | rebuildable (commit 88aa69b23bb0, 4ffa7ad671bf in git) |
| task #1667 | 8773, 8778 | L/ timing row and same-noise pair of the 212,992 rung (result) | D/t1667/out |
| task #1672 | 8768 | L/t1672/ the author's tree and his prebuilt main (other) | none found |
| task #1672 | 8768 | L/t1672/jit/ kernel cache (cache) | cache, rebuilt on first use |
| task #1672 | 8768 | L/t1672/ job records (result) | D/t1672/chain, D/t1672/lane-yyz2-d30u08 |
| task #1677 | 8784 | L/t1677/ driver, cases.json (kit) | T/t1677 |
| task #1677 | 8784 | L/t1677/ job records, three clips with lossless frames (result) | D/t1677/out, D/t1677/post (lossless frames not checked) |
| task #1678 | 8794 | L/in/t1678 scripts (kit) | T/t1678 |
| task #1678 | 8794 | L/out/t1678 job A dumps, logs, tables (about 14 GB) (result) | D/t1678/jobA, D/t1678/blk (the 14 GB dumps themselves not checked) |
| task #1686 | 8842 | staged tree tree-1952d7838cf3 (tree) | rebuildable (commit 1952d7838cf3 in git) |
| task #1686 | 8842 | L/t1686 job folder: timing A/B, default-path clip (result) | D/t1686/out, D/t1686/rows1686 |
| task #1691 | 8856 | L/in/t1691 scripts (kit) | T/t1691 |
| task #1691 | 8856 | L/out/t1691 forward-1 dumps (about 15 GB), L/jobs/t1691-* logs (result) | D/t1691/job1, D/t1691/cmp (the dumps themselves not checked) |
| task #1693 | 9035 | staged tree tree-d9649bb06011 (tree) | rebuildable (commit d9649bb06011 in git) |
| task #1693 | 9035 | L/t1693 job folder, clip records (result) | D/t1693/out, D/t1693/rows1693, D/t1693/post |
| task #1700 | 9087 | staged tree tree-d9649bb06011 (same tree as task 1693, counted once) (tree) | rebuildable (commit d9649bb06011 in git) |
| task #1700 | 9087 | L/t1700 job folder: env files, clip records (result) | D/t1700/out, D/t1700/rows1700 |
| task #1707 | 9689 | L/t1707 folder: driver, job script, two wav references, out/, jobs/ (result) | D/t1707 |
| task #1707 | 9689 | L/cache/dit t2va LightX2V fl2v cache leaf (cache) | cache, rebuilt on first use |
| task #1709 | 9769 | staged tree tree-731af3ffe2de (hard-linked to the t1700 tree) (tree) | rebuildable (commit 731af3ffe2de in git) |
| task #1709 | 9769 | L/t1709 kernel cache jit-7521c0d87053 (cache) | cache, rebuilt on first use |
| task #1709 | 9769 | L/t1709 build-7521c0d87053 (if it was copied) (other) | D/builds/7521c0d87053 |
| task #1709 | 9769 | L/t1709 job1709.sh, driver copy, job output (result) | D/t1709 |
| task #1712 | 9698 | L/t1712 folder: job script, driver, out/, jobs/, pack/ (as-served clips and records) (result) | D/t1712, T/t1712 |
| task #1725 | 9882, 9889, 9895 | staged trees tree-662374041e5c, tree-3dba04a274bc, tree-ea5093611227 (under L/t1725) (tree) | rebuildable (commit 662374041e5c, 3dba04a274bc, ea5093611227 in git) |
| task #1725 | 9882, 9889, 9895 | L/t1725 runtip1725.sh, drive1725u.py, job1725u.sh, runtip2.sh, jobs files (kit) | none found |
| task #1725 | 9882, 9889, 9895 | L/t1725/out/srvw4def-t*, out/casebase, job output (result) | D/t1725 |
| task #1735 | 9862 | L/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors (40 GB, public file) (weights) | none found |
| task #1735 | 9862 | L/fetch-card.sh (kit) | none found |
| task #1737 | 9813 | L/models/v1/v1t.safetensors (weights) | none found |
| task #1737 | 9813 | L/models/mystic-h3/MysticXXX_MMH3-V5.safetensors (weights) | none found |
| task #1738 | 9846 | staged tree tree-d038639c71d6 (tree) | rebuildable (commit d038639c71d6 in git) |
| task #1738 | 9846 | L/bin/job1738.sh, L/in/t1738, L/tasks/t1738-pair.env (kit) | T/t1738 |
| task #1738 | 9846 | L/ job output of the pair (result) | T/t1738/ROWS-speed.md (rows only) |
| task #1744 | 9860 | staged tree tree-f262f850d736 (L/t1744) (tree) | rebuildable (commit f262f850d736 in git) |
| task #1744 | 9860 | L/t1744 drive1744.py, job1744.sh (kit) | T/t1744 |
| task #1744 | 9860 | L/t1744/out job output (result) | D/t1744/out |
| task #1749 | 9880 | staged trees tree-b81e9c0ca24f, tree-54bc1bd94258 (hard-link trees in L/t1749) (tree) | rebuildable (commit b81e9c0ca24f, 54bc1bd94258 in git) |
| task #1749 | 9880 | L/t1749 driver copy (kit) | T/t1749 |
| task #1749 | 9880 | L/t1749 voice inputs, clips, card.hdr, card.sha256 (result) | D/t1749/out, D/t1749/table.txt |
| task #1749 | 9901 | L/cache/dit/minimax-h3/comfy_pruned_10Eros_Max_8stepTurbo... weight cache leaf of the card file (cache) | cache, rebuilt on first use |
| task #1756 | 9915 | staged tree tree-3dba04a274bc (hard-link tip tree; same tree as task 1725, counted once) (tree) | rebuildable (commit 3dba04a274bc in git) |
| task #1756 | 9915 | L/t1756 driver copy, job script (kit) | T/t1756 |
| task #1756 | 9915 | L/t1756 pictures inputs, clips, rows of the card-file jobs (result) | D/voice-cardfile |
| task #1761 | 9940 | L/in/t1761 driver copy, L/bin/jobda1761.sh (kit) | T/t1761 |
| task #1761 | 9940 | L/t1761da rows, logs, clips; L/jobs/jobda1761-* (result) | D/t1761/da |
| task #1783 | 10016, 10068 | staged trees tree-264031bf5552, tree-3eac3ce13fc9 (tree) | rebuildable (commit 264031bf5552, 3eac3ce13fc9 in git) |
| task #1783 | 10016 | L/in/t1783, L/bin/job1783.sh, L/t1783 driver, procs (kit) | none found |
| task #1783 | 10016, 10068 | L/t1783 job results of the split + voice jobs sv1..sv6 (result) | none found |
| task #1785 | 10008 | staged tree tree-b5fe2096ada7 (tree) | rebuildable (commit b5fe2096ada7 in git) |
| task #1785 | 10008 | L/in/t1785, L/bin/job1785.sh (kit) | T/t1785 |
| task #1785 | 10008 | L/t1785 clips and raw frames of two cells (result) | D/ref-cells-base (named in the task notes; frames not checked) |
| task #1786 | 10012 | staged tree tree-b5fe2096ada7 (same tree as task 1785, counted once) (tree) | rebuildable (commit b5fe2096ada7 in git) |
| task #1786 | 10012 | L/t1786 inputs, logs, raw frames of 12 clips (result) | D/ref-cells-erosmax (named in the task notes; frames not checked) |
| task #1789 | 10042 | L/t1789 driver and job script (kit) | T/t1789 |
| task #1789 | 10042 | L/t1789 inputs, logs, raw frames of 24 clips (about 9 GB) (result) | D/ref-cells-erosmax/in-novel, D/ref-cells-erosmax/out/novel-em-fl (frames not checked) |
| task #1793 | 10040 | /mnt/raid/smarton/fasth3-t1793 HyperFlow H3 Flash reference weights ref2va_bf16 (28 GB, public Hugging Face) (weights) | D/flash/ref2va_bf16 |
| task #1793 | 10040 | fasth3-t1793 pull script, proof job files (kit) | T/t1793 |
| task #1793 | 10040 | fasth3-t1793 proof job output (result) | D/flash-ref-weights/out |
| task #1799 | 10079 | /mnt/raid/smarton/fasth3-checks check stage (about 4 GB) and mirror base (other) | none found (made by bin/fasth3-checks-stage, so it can be made again) |
| task #1802 | 10080 | L/t1802 driver, inputs (kit) | T/t1802 |
| task #1802 | 10080 | L/t1802 logs and raw frames of 9 LightX2V clips (about 3.5 GB) (result) | D/ref-cells-base/out/fwd-lx, D/ref-cells-base/in-novel (frames not checked) |
| task #1803 | 10101, 10107 | staged trees tree-efeadf7e9c7d, tree-608e213b7de3, tree-03233f69b13d, tree-45a6056d414e (tree) | rebuildable (commit efeadf7e9c7d, 608e213b7de3, 03233f69b13d, 45a6056d414e in git) |
| task #1803 | 10101, 10107 | L/in/t1803 driver and job files (kit) | none found |
| task #1804 | 10099 | L/t1804 driver, reader (kit) | T/t1804 |
| task #1804 | 10099 | L/t1804 inputs, clips of the sheet-only no-anchor job; L/jobs/job-t1804-* (result) | D/ref-cells-base/out/noanchor-lx, D/ref-cells-base/jobs/t1804-1.log |
| task #1808 | 10125 | fasth3-t1793/bin/drive1808... (kit) | T/t1808 |
| task #1808 | 10125 | fasth3-t1793/out/t1808 Flash clips of voice arms (about 3.5 GB raw frames), in/t1808/sheet.png (result) | D/flash-voice-arms (raw frames not checked) |
| task #1809 | 10133 | staged tree tree-13e7d49f9579 (tree) | rebuildable (commit 13e7d49f9579 in git) |
| task #1809 | 10133 | L/t1809 driver, job files (kit) | T/t1809 |
| task #1809 | 10133 | L/t1809 job results (result) | none found |
| task #1810 | 10124 | L/t1810 driver, job script (kit) | T/t1810 |
| task #1810 | 10124 | L/t1810 inputs and 6 raw LightX2V clips (about 2.3 GB) (result) | D/ref-cells-base/out/twolevel-lx (raw frames not checked) |
| task #1814 | 10154 | staged tree tree-9d749251aa44 (tree) | rebuildable (commit 9d749251aa44 in git) |
| task #1814 | 10154 | L/in/t1814 driver, procs, cases, frames; L/bin/job1814.sh; job output (result) | none found |
| task #1818 | 10155 | L/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors (1.3 GB, copied from blx04) (weights) | M/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors |
| task #1831 | 10209 | L/cache/dit/minimax-h3/transformer_ref_resident_adaln_..._x0.7 (63 GB device-weight entry) (cache) | cache, rebuilt on first use |
| task #1839 | 10196 | staged tree tree-0443ec2fe0de (hard links, inside L/t1839) (tree) | rebuildable (commit 0443ec2fe0de in git) |
| task #1839 | 10196 | L/t1839 job kit (kit) | T/t1839 |
| task #1839 | 10196 | L/t1839 about 33 Flash text clips (10 s) and their reads (result) | D/flash-4step-twothirds |
| task #1841 | 10208 | /mnt/raid/smarton/fasth3-t1841 authors Flash voice render rig (host CPUs) and dump kit (cpu) | D/flash-voice-authors, D/flash-voice-authors/stage/fasth3-t1841 |
| task #1842 | 10200, 10228, 10254, 10263 | staged trees tree-721c4cfd08d2, tree-56e843dbbcb0, tree-14e5f5e16c25, tree-dc803793a692 (tree) | rebuildable (commit 721c4cfd08d2, 56e843dbbcb0, 14e5f5e16c25, dc803793a692 in git) |
| task #1842 | 10200 | L/t1842 job folder scripts (kit) | T/t1842 |
| task #1842 | 10200 | L/t1842 job results of the Flash reference device checks (result) | none found |
| task #1843 | 10202 | /mnt/raid/smarton/fasth3-t1843 authors-code rig, saved states, block dumps of the Flash drift check (cpu) | D/flash-drift/t1843, D/flash-authors-ref (dumps not checked) |
| task #1843 | 10202 | fasth3-t1843 python venv (other) | none found |
| task #1847 | 10248 | L/t1847 kit and tree delta of the two-thirds key device check (result) | D/t1882/kit1847 (folder with the same kit name, not compared) |
| task #1857 | 10265 | L/t1857 driver, box script (kit) | T/t1857 |
| task #1857 | 10265 | L/t1857 scene inputs, raw clips of the LightX2V reference cells (about 8 GB) (result) | D/t1857/out, D/t1857/in-B (raw frames not copied, see notes) |
| task #1862 | 10283 | staged tree tree-cfce12888e58 (tree) | rebuildable (commit cfce12888e58 in git) |
| task #1862 | 10313 | L/t1842/bin/drive1862.py, job1862.sh, brk1862.sh, jobs/t1862-jf.* (kit) | none found |
| task #1862 | 10313 | L/t1842/out/tree-cfce12888e58/mx-ref and mx-plain (rows, sound, logs) (result) | none found |
| task #1868 | 10310, 10319 | L/t1868 scripts, r2.sh, r3.sh, box1868r4.sh (kit) | T/t1868 |
| task #1868 | 10310, 10319 | L/t1868 job.env, rc, logs, out; L/quiet pause log and rows; r2, r4, cwd out folders (result) | D/t1868, D/t1868/r2 |
| task #1868 | 10311 | staged tree tree-bd5ff4ccf50e (L/t1847/tree-bd5ff4ccf50e, hard-link copy) (tree) | rebuildable (commit bd5ff4ccf50e in git) |
| task #1868 | 10311 | L/t1847/out/t1868r1-served rows, L/t1847/jobs/t1868r1*, env file (result) | D/t1868/r1a |
| task #1870 | 10304, 10680 | L/t1870 device kit, inputs, dumps, clips of the Flash first + last + voice packet; L/t1870/p (result) | D/flash-fl-voice-packet, D/t1870/kit-p |
| task #1870 | 10305 | staged tree tree-bd5ff4ccf50e (L/tree-bd5ff4ccf50e) (tree) | rebuildable (commit bd5ff4ccf50e in git) |
| task #1873 | 10303 | L/t1873 driver, box script (kit) | T/t1873 |
| task #1873 | 10303 | L/t1873 scene B inputs, raw clips of cell B-fl (about 3 GB) (result) | D/t1873/out, D/t1873/post (raw frames not copied, see notes) |
| task #1874 | 10307 | /mnt/raid/smarton/fasth3-t1874 copy of build-a29b7b89691c with the legacy-compute candidate built in, dumps, control outputs (other) | none found (base build is in D/builds/a29b7b89691c; the candidate build is not) |
| task #1874 | 10338 | L/t1874c job.env of the candidate build (other) | none found |
| task #1874 | 10444 | fasth3-t1874/b/a0b45d78475b (second candidate build), src-a0b45d78475b, ns1874b.sh, build1874b.sh, build-b.log (other) | none found (commit a0b45d78475b is in git; the build is not) |
| task #1874 | 10502, 10544, 10641 | fasth3-t1874 hook trees b/a0b45d78475b-pv and -cap (hook v3g), hook-v3-files, packet, rows-replay, test_plain_1874.py, mock-v3g.log (other) | none found |
| task #1874 | 10502, 10544, 10641 | fasth3-t1874 cache-pv, cache-cap, cache-pv3g (kernel caches) (cache) | cache, rebuilt on first use |
| task #1874 | 10644, 10672 | fasth3-t1874 pv-hook-v3g.patch, unifdef1874.py, elfalloc1874.py, packet/mkmanifest7.sh, capture hook v3 header (kit) | none found |
| task #1874 | 10668, 10670 | fasth3-t1874 rows-pvinj2/, cmp-pvinj2.log, hyp_pvinj1874.py, rows-pvinj2-hyp/ (result) | D/flash-drift/t1874/rows-pvinj2, D/flash-drift/t1874/rows-pvinj2-hyp (cmp-pvinj2.log and hyp_pvinj1874.py not found) |
| task #1876 | 10315 | /mnt/raid/smarton/fasth3-t1876 kit (kit) | T/t1876 |
| task #1876 | 10315 | fasth3-t1876 LightX2V v1.3 forward-1 device dumps per block, inputs of task 1825 (result) | D/lightx2v-block-read (dumps not checked) |
| task #1882 | 10359 | L/t1882 driver, job scripts (kit) | T/t1882 |
| task #1882 | 10359 | L/t1882 clips of the Flash NVIDIA-schedule measurement (result) | D/flash-sol/nvidia-schedule, D/t1882 |
| task #1886 | 10375, 10385 | staged trees tree-7fb3b2075fbd, tree-759b1ee379de (tree) | rebuildable (commit 7fb3b2075fbd, 759b1ee379de in git) |
| task #1886 | 10375 | L/t1886 drivers, job scripts (kit) | T/t1886 |
| task #1886 | 10375 | L/t1886 clips of the reference-voice encode check (result) | D/t1886 |
| task #1890 | 10392, 10423 | L/t1890 capture driver, arm script, hedgehog inputs (kit) | T/t1890 |
| task #1890 | 10392, 10423 | L/t1890 Q / K / mask dumps (up to 6 GB), out/v6s sink dump (about 5 GB), in/sink-text_audio-v6.npy (result) | D/t1890 (notes show the big files were skipped (only files up to 60 MB copied)) |
| task #1891 | 10400 | L/t1891 driver, job script, 3 voice files, 2 pictures, job outputs (result) | D/t1891 |
| task #1892 | 10431 | staged tree tree-0ef5cfaa8ead (tree) | rebuildable (commit 0ef5cfaa8ead in git) |
| task #1892 | 10431 | L/t1886/bin edited kit scripts (kit) | T/t1886 |
| task #1893 | 10455 | L/t1893 timing driver, plans, kit files (kit) | T/t1893 |
| task #1893 | 10455 | L/t1893 job outputs (fresh-input timing; jobs 3-5 never ran) (result) | T/t1893/out |
| task #1895 | 10467 | L/t1895 calibration files, driver copy, clips of the Flash arm A first + last cohort (result) | D/flash-sol/a-fl-acceptance, D/t1895-author |
| task #1895 | 10536, 10671, 10798 | /mnt/raid/smarton/fasth3-t1895 authors' reference renders (CPU only; ref-ex2-* folders and others) (cpu) | D/t1895-author/rows (rows only; renders and working folders not found) |
| task #1895 | 10790 | L/t1895/author copy of each author clip (264 MB) and D-R calibration runs (result) | D/t1895-author |
| task #1896 | 10491 | L/t1896 rig files, voice-row control dumps (result) | D/t1896, T/t1896 |
| task #1897 | 10515 | staged tree tree-5d6801a59ed5 (hard links against tree-bd5ff4ccf50e) (tree) | rebuildable (commit 5d6801a59ed5 in git) |
| task #1897 | 10515 | L/t1897 fixture driver, job script (kit) | T/t1897 |
| task #1897 | 10515 | L/t1897 job outputs (a few MB) (result) | D/t1897/job267 |
| task #1899 | 10487 | L/main-ef845e9eb28a tt-metal main build + tree (about 2.4 GB) (other) | none found (commit ef845e9eb28a is in git; the build is not) |
| task #1899 | 10487 | L/cache/dit-main (2 VAE leaves, 4.7 GB) and L/cache/jit-main (cache) | cache, rebuilt on first use |
| task #1899 | 10487 | staged tree tree-c1386094baad (tree) | rebuildable (commit c1386094baad in git) |
| task #1899 | 10487 | L/t1899 job folder (result) | T/t1899 |
| task #1900 | 10493 | L/t1900 driver, plans, inputs, clips of the eros voice scene job (result) | D/t1900/clips, D/t1900/rows, T/t1900 |
| task #1901 | 10495 | L/t1901 driver, plan, picture copies, weights manifest, job rows (result) | T/t1901/out, T/t1901 |
| task #1902 | 10507 | L/t1902 driver, launcher, saved 60800-sample case, job.env, out (result) | D/t1902, T/t1902 |
| task #1905 | 10524 | L/t1905 kit, clips, logs of the ErosMax voice job (result) | D/t1905/clips, D/t1905/rows, T/t1905 |
| task #1908 | 10563 | L/t1908 tree copy c1386094baad, driver, inputs, norm dumps (result) | D/t1908/g1 |
| task #1909 | 10568 | staged tree tree-bd1364aa100a (tree) | rebuildable (commit bd1364aa100a in git) |
| task #1909 | 10568 | L/t1909 driver, launcher, saved inputs, out (result) | D/t1909, T/t1909 |
| task #1912 | 10601 | L/t1912 kit (copy of task 1882 kit), inputs, clips (result) | D/t1912, T/t1912 |
| task #1913 | 10645 | staged tree tree-866e64f2e43c (tree) | rebuildable (commit 866e64f2e43c in git) |
| task #1913 | 10645 | L/t1913 drivers, inputs, outputs of its one job (result) | D/t1913, T/t1913 |
| task #1916 | 10650 | L/t1916 tree of 6529b06a6551, job script, driver, inputs, clip outputs (result) | none found (commit 6529b06a6551 is in git) |
| task #1917 | 10659, 10732, 10733 | L/t1917 drivers, sheet tool, per-forward files of fp32 and half-precision runs, device rows, raw decodes (out/r5a, out/sheet, out/r5b, out/r4b), in/cpu-* links (result) | D/t1917, T/t1917 (raw decodes not checked) |
| task #1918 | 10658 | L/t1918 job kit, 3-6 clips, logs (result) | D/t1918, T/t1918 |
| task #1919 | 10689 | L/t1918/bin/drive1919.py, job1919.sh, in/other6.wav, out/vs-f6-x483329 (4 clips, logs) (result) | D/t1918/out/vs-f6-x483329, D/t1918/t1919, T/t1919 |
| task #1922 | 10698 | L/t1918/bin/drive1922.py, job1922.sh, out folder (result) | D/t1918/out/ps-f6-x483329, D/t1918/t1922, T/t1922 |
| task #1925 | 10704 | L/t1925 trees, job files, outputs of the tables-first proof (result) | none found |
| task #1926 | 10718 | L/t1926 tree of land head 6e3ab229be9b, job scripts, outputs of warm passes and the reference voice split proof (result) | T/t1930/drive1926.py (driver copy only; commit 6e3ab229be9b is in git) |
| task #1930 | 10741 | L/t1930 job script, driver copy, logs, clip of one capture-first job (result) | T/t1930 (scripts only; logs and clip not found) |
| task #1931 | 10764 | L/t1931 driver, job script, encoded rows, logs (about 50 MB) (result) | T/t1931 |
| task #1932 | 10789 | L/t1932 Flash a2 voice clips (3 clips, audio rows, decoded tracks, logs; about 1.2 GB) (result) | D/t1932, T/t1932 |

## yyz2-d35u02 (bh-glx-803-d35u02), lane folder /mnt/raid/smarton/fasth3-d35u02

L = /mnt/raid/smarton/fasth3-d35u02 (task folders and kit folders named below are under it unless a full path is given).

| task | ledger ids | on the box (kind) | copy on the project host |
|---|---|---|---|
| task #1725 | 9827 | L/models/minimax-h3/transformer_ref (16 files, 66.3 GB) (weights) | M/minimax-h3/transformer_ref |
| task #1731 | 9791 | L = /mnt/raid/smarton/fasth3-d35u02, the whole lane folder (parts in the next rows) (other) | see the rows of this task |
| task #1731 | 9791 | staged tree tree-a03c58046a92 (L/tree-a03c58046a92; also a copy at D/t1717/tree-a03c58046a92) (tree) | rebuildable (commit a03c58046a92 in git) |
| task #1731 | 9791 | L venv (other) | none found |
| task #1731 | 9791 | L/cache device caches (three converted-weight entries were already removed 12-13 by task 1849) (cache) | cache, rebuilt on first use |
| task #1731 | 9791 | L/out results (result) | D/t1731 |
| task #1735 | 9868 | L/bin/job1735d.sh (kit) | T/t1735/job1735d.sh (task notes say the box copy was an older, stale version) |
| task #1735 | 9868 | L/t1735 folder (404 MB): already removed 12-13 22:47 PST by task 1854, before the ledger close (result) | T/t1854 |
| task #1736 | 9810, 9835, 9837, 9867 | L/bin/job1736.sh, bin/run1736.sh, in/drive_flash1736.py, tasks/t1736-*.env (sol, lofi, 5d1, 6lofi, 6t10, 36/46/56 arms) (kit) | T/t1736 |
| task #1736 | 9810 | L/out/fl1736-* results: already removed earlier (entry text) (result) | D/flash-sol/out, D/flash-sol/rows1700 |
| task #1737 | 9806 | L/models/v1/v1tm025.safetensors (40 GB, fused v1t + Mystic LoRA x0.25) (weights) | none found (recipe in D/t1737; device-format cache of v1tm025 at D/shared/v1tm025, not compared) |
| task #1737 | 9806, 9809 | L/tmp/fuse_det.py, fuse-box.sh, fuse.log, verify-box.sh, verify.log, verify.done (kit) | D/t1737 |
| task #1747 | 9866 | staged tree tree-b81e9c0ca24f (hard-linked against tree-a03c58046a92) (tree) | rebuildable (commit b81e9c0ca24f in git) |
| task #1747 | 9866 | L/bin/job1747.sh, L/in/t1747/drive_flash1738.py, L/tasks/t1747-tip.env (kit) | T/t1747, T/t1738/drive_flash1738.py |
| task #1792 | 10183 | /mnt/raid/smarton/fasth3-t1792 second CPU render queue of the authors' Flash code (about 5 GB with its venv) (cpu) | D/flash-authors-ref, T/t1792 (venv not found) |
| task #1825 | 10175 | /mnt/raid/smarton/fasth3-t1825fold 107-frame CPU fold-check render: scripts and venv (about 1.5 GB), frames and latents (about 8 GB) (cpu) | D/fold-check, T/t1825 (frames and latents, venv not found) |
| task #1841 | 10256 | /mnt/raid/smarton/fasth3-t1841 authors Flash voice render on host CPUs, venv (cpu) | D/flash-voice-authors, D/flash-voice-authors/stage/fasth3-t1841 (venv not found) |
| task #1841 | 10256 | fasth3-t1841 26 GB Flash reference weights (public Hugging Face) (weights) | none found (D/flash/ref2va_bf16 (28 GB, task 1793) exists but was not compared) |
| task #1895 | 10537 | /mnt/raid/smarton/fasth3-t1895 authors' reference renders (ref1517.py, CPU only) for the six-case cohort (cpu) | D/t1895-author/rows (rows only; renders and working folders not found) |
| task #1917 | 10690, 10728, 10731 | L/cpu1917 scripts (bin/ref1917e.py, cpu1917e.sh, convert_comfy_minimax_h3.py, r5chain1917.sh), inputs (in/eros, in/fl/text-state.pt), run output (detach/, ref-*) (cpu) | T/t1917, D/t1917/r5, D/t1917/r5-in (run output not checked) |

## Not checked / uncertain

- No connection to either box was opened. What was on the box comes from the ledger text only. Sizes are the ledger's, not measured. A lane folder may have held more than its entries name.
- Some ledger texts are cut off inside the snapshot (entries 10183, 10728, 10731, 9810). Their file lists may be incomplete.
- A path in the last column was only checked to exist. Contents were not compared with the box. "none found" means nothing was found in the task's own folders under D and T, the topic folders named in the task notes, M, D/builds and D/flash. The other folders under D were not searched.
- Weights were matched by name and file count only (for example transformer_ref has 16 files on both sides), not by checksum.
- Big dumps were not checked for size or completeness: task 1678 (about 14 GB), 1691 (about 15 GB), 1876, 1890. The notes say only files up to 60 MB were copied for task 1890.
- Raw frame files (frames.yuv) were not copied for most clips (notes of tasks 1857, 1868, 1873). Clips, rows and tables were. Whether every clip of every task has its rows here was not checked.
- Already gone before the ledger close, not counted in the totals: three converted-weight caches of the d35u02 lane (removed 12-13 by task 1849); the t1735 folder on d35u02 (404 MB, removed 12-13 22:47 PST by task 1854, all 152 files are on blx04 in T/t1854 with equal sha256); the out/fl1736-* results on d35u02.
- Task 1893 jobs 3-5 never ran, so nothing was lost for them.
- D/shared/v1tm025 is a device-format cache of the same model name from 11-29. It was not compared with the box file.
- D/t1882/kit1847 is listed for task 1847 by kit name only.
- The task 1895 CPU renders (ref-ex2-*) were killed by the 12-14 power cycle and the 12-15 05:17 restart and started again. Their state at 10:15 PST is not known.

Written 12-15 from the ledger snapshots and local task folders; no connection to either box was opened.
