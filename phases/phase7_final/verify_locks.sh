#!/usr/bin/env bash
# Verify every lock. superseded_* locks fail by design (listed).
# PARTIAL: no hash mismatch, and the only missing files are under data/ (archive not downloaded) or the regenerable
# Phase 5 intermediates (shift_runs_*, traj_flags_*). Any mismatch or any other missing file fails.
cd "$(git rev-parse --show-toplevel)"
ok=0; part=0; bad=0; sup=0
for f in locks/*.sha256; do
  b=$(basename "$f"); out=$(sha256sum -c "$f" 2>&1); rc=$?
  mism=$(echo "$out" | grep -c -E ': FAILED$')
  miss=$(echo "$out" | grep -E ': FAILED open or read$')
  nd=$(echo "$miss" | grep -c -E '^data/'); ni=$(echo "$miss" | grep -c -E 'shift_runs_|traj_flags_'); nm=$(echo "$miss" | grep -c .)
  if [ $rc -eq 0 ]; then echo "OK         $b ($(wc -l < "$f") entries)"; ok=$((ok+1))
  elif [[ $b == superseded_* ]]; then echo "SUPERSEDED $b (expected)"; sup=$((sup+1))
  elif [ "$mism" -eq 0 ] && [ "$nm" -eq $((nd+ni)) ]; then echo "PARTIAL    $b ($nd files under data/ and $ni regenerable intermediates not present; the rest verified)"; part=$((part+1))
  else echo "FAIL       $b"; echo "$out" | grep -E 'FAILED' | head -5; bad=$((bad+1)); fi
done
echo "locks ok=$ok partial=$part superseded=$sup fail=$bad"; [ "$bad" -eq 0 ]
