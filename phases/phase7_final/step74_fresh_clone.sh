#!/usr/bin/env bash
# Fresh-clone test: clone the committed repo into a temporary folder and run both demo levels there.
set -uo pipefail
SRC=$(pwd); W=$(mktemp -d /tmp/p7clone.XXXXXX); LOG=$SRC/results/phase7/logs; rc=0
git clone -q "$SRC" "$W/qdyn_conformal" || exit 1; cd "$W/qdyn_conformal"; echo "clone at $(git rev-parse --short HEAD) in $W"
echo "### light demo (no data)"; ( time bash phases/phase7_final/demo.sh ) 2>&1 | tee "$LOG/demo_log_light.txt"; [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
ln -s "$SRC/data" data
echo "### demo with data"; ( time bash phases/phase7_final/demo.sh --with-data ) 2>&1 | tee "$LOG/demo_log_with_data.txt"; [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
cd "$SRC"; echo "clone kept at $W"; exit $rc
