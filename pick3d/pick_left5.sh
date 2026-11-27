#!/usr/bin/env bash
# Pick the object under the right wrist camera and put it down 5 cm to the left.
# "Left" = +Y of the right arm's base frame; if it goes the wrong way, run with DY=-0.05.
#   pick3d/pick_left5.sh            # DY=0.05
#   DY=-0.05 pick3d/pick_left5.sh
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python pick3d/pick.py --arm right --depth 0.015 --clearance 0.015 \
    --place-offset "${DX:-0}" "${DY:-0.05}" "$@"
