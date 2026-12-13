#!/bin/bash
for a in A-stock D-sol-first-dense; do /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1736/scratch/misswhere.py flicker /home/smarton/fasth3/private/flash-sol/clips/$a-text-s44.mp4; done
for a in A-stock D-sol-first-dense; do /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1736/scratch/misswhere.py edge 120 /home/smarton/fasth3/private/flash-sol/clips/$a-text-s42.mp4; done
