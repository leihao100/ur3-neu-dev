#!/usr/bin/env bash
# Fastest single-object pick & place with the right arm: click the object, then the place spot,
# in the top D435i image. Straight-line air moves (lift, one full-speed straight leg, set down),
# 0.8 m/s / 3 m/s^2 travel, 0.10 m/s final approach, 3 scan views, short settle and smoothing.
# Extra pick.py options pass through, e.g. pick3d/pick_fast.sh --vmax 0.6 --amax 2.0
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python pick3d/pick.py --arm right --click --count 1 --path line --reach line \
    --vmax 0.8 --amax 3.0 --approach-v 0.10 --views 3 --scan-settle 0.15 --smooth 0.08 \
    --depth 0.015 --clearance 0.015 "$@"
