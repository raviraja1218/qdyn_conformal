#!/usr/bin/env bash
# Creates (or reuses) a DRAFT Zenodo deposition and uploads the data archive. It never publishes.
# Needs ZENODO_TOKEN with scope deposit:write only. Safe to rerun: files already uploaded are skipped.
export S="${S:-$HOME/zenodo_staging/qdyn_data_v1}"
REPO="$HOME/projects/qdyn_conformal"
API=https://zenodo.org/api
UA="qdyn_conformal-upload/1.0 (+https://github.com/raviraja1218/qdyn_conformal)"
[ -n "$ZENODO_TOKEN" ] || { echo "set ZENODO_TOKEN first (read -rs ZENODO_TOKEN; export ZENODO_TOKEN)"; exit 1; }
H=(-H "Authorization: Bearer $ZENODO_TOKEN" -H "User-Agent: $UA")
IDF="$S/deposition_id.txt"
if [ -s "$IDF" ]; then
  ID=$(cat "$IDF")
else
  R=$(curl -sS -X POST -H "Content-Type: application/json" "${H[@]}" --data '{}' "$API/deposit/depositions")
  ID=$(printf '%s' "$R" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])') || { echo "draft creation failed: $R"; exit 1; }
  echo "$ID" > "$IDF"
fi
D=$(curl -sS "${H[@]}" "$API/deposit/depositions/$ID")
STATE=$(printf '%s' "$D" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("state"))')
[ "$STATE" = "unsubmitted" ] || { echo "deposition $ID is in state '$STATE', not an open draft - stopping"; exit 1; }
BUCKET=$(printf '%s' "$D" | python3 -c 'import sys,json; print(json.load(sys.stdin)["links"]["bucket"])')
PAGE=$(printf '%s' "$D" | python3 -c 'import sys,json; print(json.load(sys.stdin)["links"].get("html",""))')
HAVE=$(printf '%s' "$D" | python3 -c 'import sys,json; print("\n".join(f["filename"] for f in json.load(sys.stdin).get("files",[])))')
echo "draft id: $ID"; echo "draft page: $PAGE"
for f in "$S"/qdyn_data_* "$S/README_restore.txt" "$S/SHA256SUMS.txt" "$REPO/paper/release/archive_manifest.csv" "$REPO/DATA.md"; do
  n=$(basename "$f"); [ "$n" = "DATA.md" ] && n="README_data.md"
  if printf '%s\n' "$HAVE" | grep -qx "$n"; then echo "skip (already there): $n"; continue; fi
  echo "$(date +%T) uploading $n ($(du -h "$f" | cut -f1))"
  if curl -sS --fail --retry 5 --retry-delay 15 --retry-all-errors -T "$f" "${H[@]}" "$BUCKET/$n" -o /dev/null; then echo "ok: $n at $(date +%T)"; else echo "FAILED: $n (rerun the script to retry)"; fi
done
echo "--- what Zenodo holds now (draft, NOT published)"
curl -sS "${H[@]}" "$API/deposit/depositions/$ID" | python3 -c '
import sys, json, os
d = json.load(sys.stdin)
for f in sorted(d.get("files", []), key=lambda x: x["filename"]):
    n = f["filename"]; p = os.path.join(os.environ["S"], n)
    chk = ("size OK" if os.path.getsize(p) == f["filesize"] else "SIZE MISMATCH") if os.path.exists(p) else ""
    print(f"{n:34s} {f[\"filesize\"]:>14d} {chk}")
print("state:", d.get("state"), "| submitted:", d.get("submitted"))
'
