# Environment decisions (Phase 1, step 1.3)
Date: 2026-11-26

1. QuSpin is not installed. Following the execution plan's contingency, the two
   independent simulation implementations are QuTiP (stable release) and
   SciPy sparse (expm_multiply / dense expm). No source build was attempted.
2. QuTiP was moved from a development build (5.3.0.dev0) to a stable release
   because it serves as a reference simulator. Version recorded in
   results/phase1/tables/environment_report.txt.
3. PyTorch uses the CUDA 13.0 wheel and sees the RTX 4050 (6 GB). CPU-only training
   remains acceptable as a fallback.
4. environment.yml, requirements.txt, locks/conda-linux-64-explicit.txt and
   locks/pip-freeze.txt were regenerated on 2026-11-26. requirements.txt no longer
   contains local build paths.
