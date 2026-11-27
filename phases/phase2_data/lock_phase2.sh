#!/usr/bin/env bash
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONPATH=src
PASS=0; FAIL=0
chk() { if eval "$2" >/dev/null 2>&1; then echo "PASS  $1"; PASS=$((PASS+1)); else echo "FAIL  $1"; FAIL=$((FAIL+1)); fi; }

echo "=== Phase 2 final verification ==="
chk "working tree clean" '[ -z "$(git status --porcelain)" ]'
chk "on branch main" '[ "$(git branch --show-current)" = main ]'
for t in phase1-locked step2.1b-locked step2.2c-locked step2.3-design-frozen step2.3-locked step2.4-locked; do
  chk "tag $t exists and is an ancestor of HEAD" "git merge-base --is-ancestor $t HEAD"
done
chk "Phase 1 lock intact (sha256)" 'sha256sum -c locks/phase1.sha256 --quiet'
for f in configs/phase2.json 00_admin/preregistration/07_amendment_2.md 00_admin/preregistration/08_amendment_3.md \
         00_admin/decision_memo/02_phase2_data_design.md data/splits/splits.json data/shift_sets/shift_sets.json \
         data/metadata/manifest.json data/metadata/schema.md results/phase2/tables/audit_report.md \
         results/phase2/figures/example_trajectories.pdf results/phase2/figures/parameter_coverage.pdf \
         results/phase2/figures/split_shift_diagram.pdf results/phase2/tables/rehearsal_validity.csv; do
  chk "file exists and is non-empty: $f" "[ -s $f ]"
done
chk "30 dataset directories (3 families x 10 sets)" '[ "$(ls -d data/raw_trajectories/{tfim,lfim,xxz}/* | wc -l)" -eq 30 ]'
NTRAJ=$(python -c "
import numpy as np, glob
print(sum(len(np.load(f)['N']) for f in glob.glob('data/raw_trajectories/*/*/batch_*.npz') if '/pilot/' not in f and '_superseded' not in f))")
chk "22200 trajectories in data/raw_trajectories (found $NTRAJ)" "[ $NTRAJ -eq 22200 ]"
pytest -q phases/phase2_data/tests > /tmp/p2_pytest.txt 2>&1
chk "all tests pass ($(tail -1 /tmp/p2_pytest.txt))" 'grep -q " passed" /tmp/p2_pytest.txt && ! grep -qE " (failed|error)" /tmp/p2_pytest.txt'
chk "audit OVERALL: PASS" 'grep -q "OVERALL: PASS" results/phase2/tables/audit_report.md'
chk "audit has no FAIL rows" '! grep -q ",FAIL" results/phase2/tables/audit_checks.csv'
chk "TFIM m_z symmetry: 0 mismatches" 'grep -q "mismatches (constant m_z vs anti-palindromic Z-bitstring): 0" results/phase2/logs/step2_4_tfim_mz_symmetry.log'
chk "rehearsal pipeline complete" 'grep -q "PIPELINE: COMPLETE" results/phase2/logs/step2_5_rehearsal.log'
chk "rehearsal validity rows all ok" '! grep -qE ",False$" results/phase2/tables/rehearsal_validity.csv'
chk "rehearsal reads only the train set" '! grep "load_set(" phases/phase2_data/rehearsal.py | grep -v "\"train\"" | grep -q .'
echo "=== $PASS passed, $FAIL failed ==="
if [ "$FAIL" -ne 0 ]; then echo "VERIFICATION FAILED: NOT LOCKING"; exit 1; fi

echo "=== Locking Phase 2 ==="
PARENT=$(git rev-parse HEAD)
LOCKED="configs 00_admin/preregistration 00_admin/decision_memo src/simulation src/qdata src/qeval phases/phase2_data data results/phase2 locks/phase1.sha256"
find $LOCKED -type f ! -name '*.pyc' ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' -print0 | sort -z | xargs -0 sha256sum > locks/phase2.sha256
NFILES=$(wc -l < locks/phase2.sha256)
sha256sum -c locks/phase2.sha256 --quiet && echo "lock hashes verify ($NFILES files)"

cat > locks/phase2_lock_note.md <<EOF_N
# Phase 2 lock note

Locked (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)
Parent commit: $PARENT
Tag: phase2-locked
Verification: $PASS checks passed, 0 failed (phases/phase2_data/lock_phase2.sh)
Hashes: locks/phase2.sha256 ($NFILES files)

## Locked
configs, 00_admin/preregistration (including Amendments 2 and 3), 00_admin/decision_memo, src/simulation, src/qdata, src/qeval,
phases/phase2_data (scripts and tests), data (raw trajectories, splits, shift sets, metadata, pilot), results/phase2, locks/phase1.sha256.
Changes to any locked file need a new amendment and a new lock version.

## Not locked
src/qmodels/fno.py is rehearsal-grade and is replaced in Phase 3. The rehearsal results (results/phase2/*/rehearsal_*) come from a throwaway model.

## Dataset
22,200 trajectories (3 families x 7,400). ID per family: train 2,880, val 720, ccal 240, tcal 240, test 720 (N = 8, 10, 12).
Shifts per family: S1 reuses test on tau in (5, 10]; S2 500 (N = 14: 300, N = 16: 200); S2N18 100 (Amendment 2); S3 700; S4a 650; S4b 650.
train/val/ccal/tcal store tau <= 5 only; test and shift sets store tau <= 10. Test and shift sets are sealed in the loader (unseal=True).

## Findings that shape Phase 3 and later
- m_x is identically zero for about 85% of TFIM and XXZ trajectories; TFIM m_z is identically zero for anti-palindromic Z-bitstrings (about 17%); XXZ m_z and e are conserved.
- Amendment 3 defines pooled relative L2 error, the persistence baseline, trivial pairs, stratified reporting and the trust-horizon observable (m_z for TFIM and LFIM, c_zz for XXZ).
- LFIM and XXZ ID test sets have 100 Hamiltonian cells with a median of 7 trajectories; S3 results should be reported against the margin outside the ID domain.
- Rehearsal validity over 500 splits (calibration 240): conformal mean coverage 0.899-0.901 (target 0.90) and 0.950 (target 0.95); CRC horizon violation 0.098-0.099 (target 0.10).
- N = 18 generation took about 2 h with 4 workers and one batch was rebuilt after a worker died; the data are unaffected (every set passed the exact-ID audit).

## Phase 3 entry check
git describe --tags --exact-match phase2-locked
sha256sum -c locks/phase1.sha256 --quiet && sha256sum -c locks/phase2.sha256 --quiet && echo BOTH LOCKS OK
EOF_N

chmod a-w locks/phase2.sha256 locks/phase2_lock_note.md
find $LOCKED -type f ! -name '*.pyc' ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' -print0 | xargs -0 chmod a-w
git add -A
git commit -q -m "Phase 2 lock: exact simulation and datasets" \
  -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_013XUGoRJK4cR8utrLFPiEs2"
git tag -a phase2-locked -m "Phase 2 locked: exact simulation and datasets"
git log --oneline -1; git tag --list 'phase2*' 'step2*'
sha256sum -c locks/phase1.sha256 --quiet && sha256sum -c locks/phase2.sha256 --quiet && echo "BOTH LOCKS OK"
git status --short | wc -l | xargs echo "uncommitted files:"
