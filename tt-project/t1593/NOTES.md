# Task 1593: FastH3 device lane on yyz2-c21u08 (hostname bh-glx-803-c21u08)

Same set-up as task 1588 (yyz2-d30u08), another box. Lane folder T = /mnt/raid/smarton/fasth3-c21u08
(change ledger entry #8470 records it with its undo; we never run that undo while the lane is in use).

## Scripts (copies of t1588's, names changed; read before use)
- stage1593.sh (blx04 side): small | build | weights | more. Stage dir /home/smarton/fasth3/data/t1593/stage.
- box1593.sh (box side): venv | check | fetch flash|base|transformer | sha <list> <folder> <marker> [regex].
- job1593.sh (box side): one device job as a direct run, 150..570 s; the caller holds `ttp lock yyz2-c21u08`.
- drive_flash1593.py: byte copy of t1588/drive_flash1588.py; its cache-build switch keeps the name T1588_BUILD
  (tasks/build.env on the box), its log lines the prefix `T1588 `.
- Build: blx04's build /home/smarton/fasth3/data/builds/f1d42f712847 (ttnn and tt_metal equal ltx-rt tip ba296b215de6),
  copied, not compiled on the box; python tree = git archive of the tip. The box-side import check proves it loads there.

## State read (00:40 EST 12-09), posted as FIRST
32 chips on PCI and in /dev/tenstorrent, no process holds a chip, load 3.5 on 64 cores, 508 G RAM free, 32/32 1G
hugepages free, /mnt/raid 762 G free, box restarted about 23:45 EST 12-08. c6:00.0 at Gen4 with 0 correctable errors
this boot. Quad's row in /home/smarton/quad/results/yyz2-803/box-status.tsv: still `busy`, others_device_ok `no`
(Quad task 15448 is handing it over). Note to Quad: 1f96c02626d1c449 (read by Quad's daemon): asks for the hand-over
time and whether `ttp lock yyz2-c21u08` is the lock for our device jobs.

## Rules on this box
Every device command under `ttp lock yyz2-c21u08 -- <cmd>`; at most 600 s a run (job1593.sh takes 570 at most); no
reset, no chip write, no sudo, no token or key on the box; only our own processes and T. No device run before Quad's
row or note says the box is ours.

## Proof clip and twin
Plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44, label flashon-c21. blx04 twin:
/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json (job 343, tree 14036f3c9c2f):
latent_sha256 9e4ba95f7a2ecf18..., frames_sha256 0b9816e082610250..., noise video 66c38c4a09d8..., audio 71125d391cae....

## Progress
- 00:55 EST 12-09: lane folder made, ledger #8470, scripts written.

## Next step
1. `ttp detach small1593 ... stage1593.sh small`, `ttp detach build1593 ... stage1593.sh build`; then on the box
   `bin/box1593.sh venv` and `bin/box1593.sh check` (IMPORT_OK -> DONE-check).
2. `stage1593.sh weights` (Flash + base parts from Hugging Face on the box, sha256 against blx04's lists) and
   `stage1593.sh more` (transformer, two adapters), both detached.
3. When Quad's row says free and `ttp lock --probe yyz2-c21u08` is free: read-only checks (change list, occupancy,
   `job1593.sh holders`), then
   `ttp lock yyz2-c21u08 -- ssh -o BatchMode=yes yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/job1593.sh flash <tag> 570 flashon-c21 wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44 build.env`
   (exit 7 = stopped on time while it builds cache leaves: send again with a new tag).
4. Compare the record with the twin, post ROWS, write T/READY, post `READY: yyz2-c21u08`, result.json (no_push).
