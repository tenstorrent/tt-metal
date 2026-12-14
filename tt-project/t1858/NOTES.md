# Task 1858: Flash hand-over to ltx-rt-mac (notes only; no code, no device job, no render)

State at 00:18 PST 12-14 (run 7257).

## Done
- Note 1 to ltx-rt-mac@Steve-Martons-Mac: id 160fe9a2657935f1, sent 23:48 PST 12-13 (its text says 12-14 by mistake). The owner's agent confirms it was read.
- Parts a, b, c, d, e, f, j of the hand-over file: `/home/smarton/fasth3/private/flash-handover/parts/*.md` (each line measured / guess / not found).
- Box facts for items g, h, i read (read only) from yyz2-d30u08, yyz2-c21u08, yyz2-d35u02.
- Coordinator updates of 00:01 and 00:10 PST 12-14 acked: the split is agreed on ltx-rt-mac's terms (FastH3 stays the one writer on ltx-rt and runs device jobs; ltx-rt-mac owns diagnosis, quality decisions, fix design).

## Facts found that the replies need
- Build key of ltx-rt 33060df8d39f, 6c3371f0f70e and dc803793a692: 7521c0d87053 (`fasth3-build --key`). Built: blx04 `/home/smarton/fasth3/data/builds/7521c0d87053`; yyz2-d35u02 `/mnt/raid/smarton/fasth3-d35u02/build-7521c0d87053` (marker DONE-build).
- On yyz2-d30u08 and yyz2-c21u08 our jobs ran Python overlay trees (`<lane>/t1847/tree-33060df8d39f`; d30u08 also `<lane>/tree-dc803793a692` with `.changed.sha256`) over the C++ build `<lane>/build-a29b7b89691c`, kernel cache `<lane>/cache/jit`, DiT cache `<lane>/cache/dit/minimax-h3`.
- Device-form weights on yyz2-d30u08 `cache/dit/minimax-h3`: comfy_pruned_v1t_40222982712_resident_adaln, comfy_pruned_v1tm025_40222982784_resident_adaln, comfy_pruned_10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_40222934056_resident_adaln, transformer_ref_resident_adaln_flash_ref2va_bf16_223c9f59da32, transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9. None of the ErosMax ones on yyz2-c21u08 or yyz2-d35u02.
- Flash reference source weights: blx04 `/home/smarton/fasth3/data/flash/ref2va_bf16`.
- No SHA256SUMS of a build or kernel cache exists; `in/SHA256SUMS.flash|minimax-h3|adapters` and `SHA256SUMS.small` cover inputs.

## Next steps, in order
1. Write parts split, g, h, i; assemble `/home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md`; copy to `tt-project/t1858/FLASH-HANDOVER.md`; tp-commit.
2. `ttp note --reply a63c65cbf6b9ebc4` (numbered parts): accepted split, writer details, tasks 1792/1843/1841/1859/1842/1856, timings as YYZ2 dev-box rows, the GitHub link.
3. `ttp note --reply 17116117c96d6ad0` and `--reply 9bbefd54dd67a76b` to sulphur (paths, build key, caches, device weights, SHA256SUMS state; the paused CPU renders on yyz2-d35u02).
4. `ttp obligation progress o922`, then `receipt`; result.json with the chat message.

## 00:30 PST 12-14: hand-over file assembled
- File: /home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md, copy tt-project/t1858/FLASH-HANDOVER.md (Split
  as agreed 00:00 PST on ltx-rt-mac's terms, records-differ list, items a-j, the first + last + voice section, still to come).
- Build key of ltx-rt 33060df8d39f / 6c3371f0f70e / dc803793a692 is 7521c0d87053 (fasth3-build --key); the box jobs ran
  Python trees over build-a29b7b89691c.
- Next: reply series on a63c65cbf6b9ebc4 (3 parts, texts in /home/smarton/fasth3/private/flash-handover/notes/r1-r3.txt),
  replies to sulphur 17116117c96d6ad0 and 9bbefd54dd67a76b (s1.txt, s2.txt), obligation o922, result.json.
