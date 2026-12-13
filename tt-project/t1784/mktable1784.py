import json,sys
rows={}
for l in open('luma1784.jsonl'):
    r=json.loads(l); p=r['clip'].split('/'); rows[(p[0],p[-1][:-4])]=r
M={'lightx2v':('lx-v3-ref','lx-v3-fl'),'erosmax':('eros-v3-ref','eros-v3-fl')}
S={'42':('a','42'),'43':('b','43'),'44':('w','44')}
F=('0','8','24','120')
def y(r): return [r['y'][k] for k in F]
def r3(r): return [r['R3'][k] for k in ('8','24','120')]
out=["luma lines are read on raw clips; the serving host corrects them for users","",
"# Voice clips (first + last + voice reference): dark in the middle? (task 1784)","",
"Source: task 1761's kept clips on yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08/t1761da/out/{lx,eros}-v3-{ref,fl}/clips/`), 48 clips, 10 s, 1344x768, 243 frames; LightX2V 4 forwards, ErosMax v1t 6 forwards one pass. Read by `tt-project/t1784/luma1784.py` (PyAV gray plane mean, same as ffmpeg YAVG) on the mp4 as the job wrote it (raw, not the served export). R3 = rule of task 1543: y(f) - (y(0)+y(242))/2 at frames 8/24/120, band -6.0..+6.0 (line 6.0). Reference: the two-picture + references route reads -7.1/-22.9/-25.7 (seed 44), down to -41.0 (s43) and -67.2 (s42). Picture luma (BT.601 gray, limited range, approximate): first 45.63, last 52.93.","",
"Voice clip = state 3 (voice and prompt repeated, `v?-sNN`); twin = repeated-prompt first+last clip `fl-sNN`. States 1/2 (new voice / repeated voice with new prompt) and round-2 repeats are in the second table.","",
"## R3 at frames 8 / 24 / 120","","| cell | seed | voice | plain twin | voice - twin |","|---|---|---|---|---|"]
for mn,(ref,fl) in M.items():
    for s,(L,_) in S.items():
        v=rows[(ref,f'v{L}-s{s}')]; t=rows[(fl,f'fl-s{s}')]
        a,b=r3(v),r3(t)
        out.append(f"| {mn}-voice / {mn}-twin | {s} | "+" / ".join(f"{x:+.1f}" for x in a)+" | "+" / ".join(f"{x:+.1f}" for x in b)+" | "+" / ".join(f"{x-z:+.1f}" for x,z in zip(a,b))+" |")
out+=["","## Mean Y at frames 0 / 8 / 24 / 120, and against the start picture (first 45.63)","","| cell | seed | voice Y | twin Y | voice - twin | voice - picture | twin - picture |","|---|---|---|---|---|---|---|"]
for mn,(ref,fl) in M.items():
    for s,(L,_) in S.items():
        v=rows[(ref,f'v{L}-s{s}')]; t=rows[(fl,f'fl-s{s}')]
        a,b=y(v),y(t); pf=v['pic_first']
        f=lambda l:" / ".join(f"{x:.1f}" for x in l)
        g=lambda l:" / ".join(f"{x:+.1f}" for x in l)
        out.append(f"| {mn} | {s} | {f(a)} | {f(b)} | {g([x-z for x,z in zip(a,b)])} | {g([x-pf for x in a])} | {g([x-pf for x in b])} |")
out+=["","## All voice states, R3 at 8 / 24 / 120 (state 1 `npv`, state 2 `pv`, state 3 `v`; `-r2` second round)","","| model | seed | clip | R3 | min mid - E |","|---|---|---|---|---|"]
for mn,(ref,fl) in M.items():
    for (m,t),r in sorted(rows.items()):
        if m!=ref: continue
        out.append(f"| {mn} | {t[-2:]} | {t} | "+" / ".join(f"{x:+.1f}" for x in r3(r))+f" | {r['min_mid_minus_E']:+.2f} |")
    for (m,t),r in sorted(rows.items()):
        if m!=fl: continue
        out.append(f"| {mn} | {t[-2:]} | twin {t} | "+" / ".join(f"{x:+.1f}" for x in r3(r))+f" | {r['min_mid_minus_E']:+.2f} |")
out+=["","## Verdicts","",
"- **Dark in the middle as the two-picture route (line 6.0)?** No, on both models. No voice clip reads below -3.9 at frames 8/24/120 against E (lowest: erosmax s43 npvb-r2 -3.94; lightx2v s44 voice -2.42 at frame 8). The two-picture + references route reads -7 to -67. The voice clips run slightly brighter in the middle (+4 to +11 at frames 24/120), and so do their twins: that is the first+last route's own brightening, not a voice effect.",
"- **Differs from its twin by more than the seed spread?** ErosMax: no (voice minus twin within 1.2 grey levels on all seeds; twin seed spread 3.9 at frame 8, 6.1 at frame 24, 2.3 at frame 120). LightX2V: mostly no (seeds 42 and 43 within 2.9), but seed 44 is lower than its twin by 3.2 / 5.6 / 3.0 at frames 8 / 24 / 120 (R3 -2.1 / -0.3 / +4.5 against twin +1.1 / +5.4 / +7.5), which is beyond the twins' seed spread at frames 24 and 120 (1.8 and 1.2) and beyond the 1.4 same-seed repeat difference. It is a dimmer middle on one seed, still inside the -6.0..+6.0 band (it is not a darkening; voice states 1 and 2 on s44 read within about 1 of state 3). Three seeds cannot say whether it is the voice or the seed-by-voice noise.",
"- Caveat: raw clips only; frame-0 luma is about 31 (LightX2V) and 28.5 (ErosMax) against the picture's 45.6, the raw offset the serving host corrects for users. This read says nothing about served clips beyond that; no device job or render was run.",""]
open(sys.argv[1],'w').write("\n".join(out))
