#!/usr/bin/env bash
# Live demo on the Pi: real detection, a plot of what the Pluto sees, then fake alerts.
# To run: bash tools/demo.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
step() { echo; echo "=== $1"; read -rp "Enter to start "; }

step "1/4 Live detection from the Pluto (30 s), events go to the ESP and dashboard"
timeout -s INT 30 $PY -m rfsense

step "2/4 Record one sweep (5 LOs) and plot it, red boxes are detected bursts"
$PY tools/capture.py -n 5 -o captures/demo.npy
$PY tools/plot_capture.py captures/demo.npy --all
ls captures/demo_*.png
command -v code >/dev/null && code captures/demo_*.png  # opens them in VS Code over Remote SSH

step "3/4 Simulated drone control link (FHSS, 20 s): critical, red LED, buzzer"
timeout -s INT 20 $PY -m rfsense --scenario fhss

step "4/4 ESP console: type TEST -c, TEST -w, TEST -i or STATUS, then Ctrl+] to quit"
$PY -m serial.tools.miniterm --eol LF --echo /dev/ttyUSB0 115200
