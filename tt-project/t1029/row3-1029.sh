#!/bin/bash
# t1029 row 3: the chat agent's fine-noise tools (read only, run with -I from our own folder) on the torch reference
# clip and the device clip from the same noise. CPU only, through fasth3-cpu. The window and the line are in
# /home/smarton/fasth3/private/fine-noise/row3-torch-vs-device/RULE.txt, written before this ran.
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1029/row3
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; C=/home/smarton/chat-run
W=344:200:96:96
cd $R || exit 10
L="torch-4s-lossless.mp4 device-4s-lossless.mp4 torchf4-4s-lossless.mp4 torch-4s-crf17.mp4 device-4s-crf17.mp4"
$CPU $PY -I $C/finenoise.py $(for c in $L; do echo $c@$W; done) > finenoise.jsonl 2> finenoise.err
$CPU $PY -I $C/bandnoise.py $L > bandnoise-whole.jsonl 2> bandnoise.err
$CPU $PY -I $C/bandnoise.py $(for c in $L; do echo $c@$W; done) > bandnoise-window.jsonl 2>> bandnoise.err
$CPU $PY -I $P/t1029/look1029.py sheet-torch.png "torch fp32 exact attention, torch VAE (frames 48-55)=torch-4s-lossless.mp4:344:200" > look.log 2>&1
$CPU $PY -I $P/t1029/look1029.py sheet-device.png "device dense, device VAE (frames 48-55)=device-4s-lossless.mp4:344:200" >> look.log 2>&1
$CPU $PY -I $P/t1029/look1029.py sheet-both.png "torch fp32 exact attention, torch VAE=torch-4s-lossless.mp4:344:200" "device dense, device VAE=device-4s-lossless.mp4:344:200" "torch forward 4 from the device's state, torch VAE=torchf4-4s-lossless.mp4:344:200" >> look.log 2>&1
echo done > row3.done
