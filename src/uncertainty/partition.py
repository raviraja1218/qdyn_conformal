"""Re-partitions of the calibration + test pool (design item G7).

Seeding: SeedSequence(20261126, spawn_key=(4, family_id, slot, r)).
slot 0 = the real ccal+test pool; slot 1 = the pilot code test.
family_id follows the Phase 2 order (tfim, lfim, xxz)  [VERIFY against Phase 2 datagen].
Trajectory-level partition: step 4.1 showed ccal and test share Hamiltonian cells,
so a cell-level split would not reproduce the real design.
"""
import numpy as np

FAMILY_ID = {"tfim": 0, "lfim": 1, "xxz": 2}
MASTER_SEED = 20261126


def partition_rng(family, r, slot=0):
    return np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(4, FAMILY_ID[family], int(slot), int(r))))


def repartition_trajectory(n_pool, n_cal, rng):
    """Random split of pool indices into (calibration, test) of sizes n_cal, n_pool - n_cal."""
    perm = rng.permutation(n_pool)
    return np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
