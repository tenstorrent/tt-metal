#!/bin/bash
# Task 1526: the arm off-sc1 on yyz2-d35u08 (see arm1526d.sh); the lane runs job scripts without arguments.
exec bash "$(dirname "$0")/arm1526d.sh" off-sc1
