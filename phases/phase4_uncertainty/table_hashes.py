import gzip, hashlib, sys
from pathlib import Path
skip = {"supp_table_coverage_width.csv"}
for p in sorted(Path("results/phase4/tables").iterdir()):
    if p.name in skip:
        continue
    b = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
    print(hashlib.sha256(b).hexdigest()[:16], p.name)
