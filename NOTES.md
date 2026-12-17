# Task 2019 notes (HyperFlow 8 with ErosMax's matmul and pin settings)

State 16:05 PST 12-16: rule written (tt-project/t2019/RULE.md). Kit copied from task 2010 into tt-project/t2019/
(drive2019.py, run2019-box.sh, stage2019-box.sh, fasth3_ab.py): NOT yet adapted, nothing staged or sent.

Next step: adapt drive2019.py (start picture + export from t1971/drive1971.py lines 495-560, scenes ex4 and home,
PROMPT_KEYFRAMES=1, arms by T2019_LABEL), run2019-box.sh (W=tree-4f60c90b109a, no H3_VAE_TILE_OVERLAP, arms A B C C2),
stage to /mnt/raid/smarton/fasth3-c21u08/t2019, device-lint, send J1 (A + B) then J2 (C + C2 + A timing) through
templates/broker-box/send.sh under ttp detach. Then readers (t1971 kit: flk, pic, sound, judge) -> ROWS notes -> verdict.

Inputs: ex4 picture /home/smarton/fasth3/data/t1444/frames/ex4-first.png, prompt cases.json key ex4.video_prompt in
/home/smarton/fasth3/data/t1586/cases.json; home picture and prompt /home/smarton/fasth3/data/t1912/in/{home.png,prompt.txt}.
