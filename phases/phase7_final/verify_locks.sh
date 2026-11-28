#!/usr/bin/env bash
# Verify every lock; superseded_* locks are expected to fail and are only listed.
cd "$(git rev-parse --show-toplevel)"
ok=0; bad=0; sup=0
for f in locks/*.sha256; do
  b=$(basename "$f"); tmp=$(mktemp)
  if sha256sum -c --quiet "$f" >"$tmp" 2>&1; then
    echo "OK         $b ($(wc -l < "$f") entries)"; ok=$((ok+1))
  elif [[ $b == superseded_* ]]; then
    echo "SUPERSEDED $b ($(grep -c -E 'FAILED' "$tmp") mismatches, expected)"; sup=$((sup+1))
  else
    echo "FAIL       $b"; head -5 "$tmp"; bad=$((bad+1))
  fi
  rm -f "$tmp"
done
echo "locks ok=$ok superseded=$sup fail=$bad"
[ "$bad" -eq 0 ]
