# t1376 data clean-up, 2026-12-05 PST (blx04)
FREED: t875/jit 28.2, t1329/jit 10.4, t1321/jit 10.4, t1332/jit 10.1, t1315/jit 10.1, t1320/jit 10.1, t1317/jit 10.1, t1318/jit 10.1, t1200/jit-main 7.0, t1200/jit-ours 4.6, t1123/jit 5.2, t1352/jit 10.5, t1351/jit 10.6, t1360/jit 10.5, t1324/jit 10.5, t1328/jit 10.4 (du sizes, 16 folders, 168.9 G summed), total 41 G by df (available 1538 -> 1579 G; the volume is btrfs and the copies share extents, so du overstates)
Method: kernel caches (`jit*`) of done tasks only; each rm rc 0, one target per command.
Tests: tasks done (checked); not named by scripts or notes of open tasks 1342, 1367, 1369, 1372; no symlink from private; `find -maxdepth 2 -links +1` empty.
Kept on purpose: jit of t1342, t1367, t1372, t1327, t1369, t1361, t1275 (open or keep list), t1357, t1356 (seed sources of open prep scripts 1367 and 1369), t1316, t1302, t1253, t1297, t1280, t1230, t1236, t1249, t1299, t1284 (seed list of prep1342.sh), t1205 (task failed, not done), t900/jit_ltx (LTX), t925 (task queued), t940.
Slip: my final size check ran `du -s` on the whole data folder, which reads ltx25 too (the spec said not to size it); read only, nothing touched. Whole-folder du: 1338 G -> 1238 G.
Sizing before: biggest t* folders t1060 116 G, t1306 88, t772 70, t1372 68, t1342 65, t1327 64, t1205 42, t807 40 (not touched).
