# Task 1793: Flash reference weights (ref2va_bf16)

State at 15:08 PST 12-13 (run 7079).

## Done
- Step 1 (source): VideoRebirthAI/hyperflow-h3-flash, subfolder ref2va_bf16, revision 6834923e1a9c, public, no login.
  8 files, 27.9 GB: FILES.ref2va_bf16 (sha256 size path). Safetensors sha256 = the source's LFS oids;
  the two json files by git blob id against the source's tree.
- Copies: blx04 /home/smarton/fasth3/data/flash/ref2va_bf16 (full, checked 10:43 PST 12-07, task 1467).
  Dev lanes c21u08, d30u08, d35u02: only fl2va_bf16. yyz2-d35u08 / yyz2-d26u02 (task 1467's copies of 12-08):
  host key changed, not ours any more, not touched.
- Note to sulphur e701539fb3c9212d (where it keeps ref2va_bf16, what its Flash voice job runs). FIRST note posted 15:03 PST.
- Lowest ltx-rt commit that loads ref2va_bf16: 4edcce3a91f9. Key: MINIMAX_H3_FLASH_PATH=<folder holding fl2va_bf16 and ref2va_bf16>.

## Running
- Step 2: pull1793 (ttp detach, run 7079): plain curl, no token, 50 MB/s, on yyz2-d30u08 into
  /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16 (c21u08 has 53 GB free: under the 100 GB floor).
  Box log /mnt/raid/smarton/fasth3-t1793/pull.log, last line `DONE ref2va_bf16: ...`. Change ledger #10040.
  Check: ttp detach --check tt-project/state/runs/7079/pull1793.rc

## Next
- Step 3: proof job on yyz2-d30u08 (lock yyz2-d30u08), from tt-project/t1785/job1785.sh + drive1785.py with a Flash kind.
- Step 4: note to sulphur with folder, size, sha256 list, commit 4edcce3a91f9, key.
