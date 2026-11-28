"""Content hashes of every array in the Phase 5 npz files (zip timestamps are ignored). Usage: step55_content_hash.py OUT.txt"""
import glob
import hashlib
import sys
from multiprocessing import Pool

import numpy as np


def hf(f):
    z = np.load(f, allow_pickle=False)
    out = []
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k])
        d = hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()[:24]
        out.append(f"{d}  {f}::{k}")
    return out


if __name__ == "__main__":
    files = sorted(glob.glob("results/phase5/tables/*.npz") + glob.glob("data/predictions/intervals/shift/*/*.npz"))
    with Pool(4) as p:
        lines = [x for r in p.imap(hf, files, chunksize=2) for x in r]
    open(sys.argv[1], "w").write("\n".join(lines) + "\n")
    print(len(files), "files,", len(lines), "arrays ->", sys.argv[1])
