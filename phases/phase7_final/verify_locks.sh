#!/usr/bin/env bash
# Verify every lock. superseded_* locks fail by design (listed). Untracked regenerable Phase 5 intermediates
# (shift_runs_*, traj_flags_*) may be absent in a fresh clone; any other missing file or hash mismatch fails.
cd "$(git rev-parse --show-toplevel)"
ok=0; bad=0; sup=0
for f in locks/*.sha256; do
  b=$(basename "$f"); out=$(sha256sum -c "$f" 2>&1); rc=$?
  mism=$(echo "$out" | grep -c -E ': FAILED$')
  miss=$(echo "$out" | grep -c -E ': FAILED open or read$')
  missok=$(echo "$out" | grep -E ': FAILED open or read$' | grep -c -E 'shift_runs_|traj_flags_')
  if [ $rc -eq 0 ]; then echo "OK         $b ($(wc -l < "$f") entries)"; ok=$((ok+1))
  elif [[ $b == superseded_* ]]; then echo "SUPERSEDED $b (expected)"; sup=$((sup+1))
  elif [ "$mism" -eq 0 ] && [ "$miss" -eq "$missok" ]; then echo "OK         $b ($miss regenerable intermediates not present)"; ok=$((ok+1))
  else echo "FAIL       $b"; echo "$out" | grep -E 'FAILED' | head -5; bad=$((bad+1)); fi
done
echo "locks ok=$ok superseded=$sup fail=$bad"; [ "$bad" -eq 0 ]
