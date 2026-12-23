#!/bin/sh
# Builds exercises, runs the physical checks and saves a contact sheet for each.
#   check.sh bench-press push-up            full sheets; the path of each picture is printed
#   STRIP=side check.sh push-up             twelve moments of the rep from one angle
#   TAKE=swing STRIP=side check.sh ...      the same for a mistake
#   TILES='30_80_2@1.2,side@far/good/g' check.sh push-up   your own angles (azimuth_polar_zoom@seconds); W=390 H=480 for the shape of the phone's stage
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
# Small matrices: extra threads only get in each other's way when several builds run at once.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p /tmp/forge-shots
[ -n "$NOBUILD" ] || uv run --no-project --quiet --with numpy --with scipy python tools/human/make.py "$@"
stamp=$(date +%H%M%S)   # a fresh name every time, because image viewers may keep showing an old picture under a reused name
for id in "$@"; do
  if [ -n "$STRIP" ]; then node tools/review/shoot.mjs "tools/review/sheet.html?id=$id&cols=4&w=250&h=250&strip=$STRIP&take=${TAKE:-good}&flags=$FLAGS" "/tmp/forge-shots/strip-$id-$stamp.png"
  elif [ -n "$TILES" ]; then node tools/review/shoot.mjs "tools/review/sheet.html?id=$id&cols=${COLS:-2}&w=${W:-500}&h=${H:-440}&tiles=$TILES&flags=$FLAGS" "/tmp/forge-shots/tiles-$id-$stamp.png"
  else node tools/review/shoot.mjs "tools/review/sheet.html?id=$id" "/tmp/forge-shots/s-$id-$stamp.png"; fi
done
