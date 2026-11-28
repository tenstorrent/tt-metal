#!/bin/bash
# t940 camera-motion job: run940.sh on the default-on head (its tree snapshot from `setup940.sh d0d559511a56`), 6 s
# text clips on the two camera-motion prompts of drive_t940.py (T940_CAM), into out/f158cam.
export T940_CAM=1 T940_COMMIT=d0d559511a56 T940_KEY=f158cam
exec bash /home/smarton/fasth3/tt-metal/tt-project/t940/run940.sh 158
