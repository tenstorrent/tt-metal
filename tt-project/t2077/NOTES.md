# t2077 notes (CPU sound scores)
- Done: loud + dnsmos on all 96 clips; nisqa on 40 calibration clips; FIRST note sent (calibration rows).
- Running: detached `t2077-rest` (tt-project/t2077/run-rest.sh): nisqa rest, then spk, then sync. Log: tt-project/state/runs/8450/t2077-rest.log ("== finished all" at the end). Resume-safe (done labels skipped).
- Extra clips LUFS: control -9.2, coarse -9.0 (coordinator expected -9.2 / -9.1; check the exact value at 2 decimals).
- Next: if sync fails (untested sync2077.py), fix and rerun `score2077.py sync`; build merged CSV/JSON + SHA256SUMS in private/t2077-sound-scores; spectrogram look (best/worst NISQA, private); ROWS note; note to ltx-rt-mac; o1134 receipt; result.json (cells, message with table, no AI tag, no_push).
