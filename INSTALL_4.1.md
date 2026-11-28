# Step 4.1 code drop (new files only; nothing locked is touched)
From the repo root, with qdyn_conformal active:
  unzip -n ~/Downloads/phase4_step41_code.zip        # -n: never overwrite an existing file
  git status --short                                  # expect only new files under src/uncertainty, phases/phase4_uncertainty
  PYTHONPATH=src pytest -q phases/phase4_uncertainty/tests phases/phase3_models/tests 2>&1 | tail -5
  PYTHONPATH=src python phases/phase4_uncertainty/step41_exchangeability.py | tee results/phase4/logs/exchangeability.txt
Expected: guard/unit tests pass with 0 skipped (the 5 data tests run on your machine).
