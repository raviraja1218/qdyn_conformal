# Preregistration Amendment 1b

Date: 2026-11-26
Status: clarification written before any simulation data exist. It changes no
threshold, tolerance or protocol item in Amendment 1. It only fixes hypothesis labels
and the status of the hypotheses in document 01.

## 1. Label clash and resolution
Document 01 has hypotheses H1-H5. The project report has a different set of five
hypotheses, which Amendment 1 sections 4, 6 and 7 also called H1-H5. To remove the
ambiguity:
- Document 01 keeps the labels H1-H5.
- The project-report hypotheses, as written in Amendment 1 section 7, are renamed
  R1-R5:
  R1 conformal vs heuristic interval coverage on ID data
  R2 coverage under shift along time, size, parameter and initial state
  R3 conformal risk control of the trust-horizon stopping rule
  R4 (exploratory) energy-density drift vs ensemble spread, by AUROC
  R5 conditional coverage near criticality and at late times
- In Amendment 1, comparison K4 tests R4 and K5 tests R3. Where Amendment 1 section 7
  says document 01's numbering governs, this means the labels H1-H5 are document 01's
  and R1-R5 are the report's. They are all tested.

## 2. Status of the document 01 hypotheses
- H1 restated. On the ID test set, the FNO reaches mean relative error under 5% on
  m_z, m_x, c_zz and e (Amendment 1 section 3). Differences from DeepONet and the
  Gaussian process are measured, not assumed. Phase-invariant distance and fidelity
  outcomes in documents 01 and 02 are superseded by Amendment 1 section 2.
- H2 retained as written. It is tested together with R1.
- H3 retained as written. It holds if any of S1, S2, S3, S4a or S4b shows measurable
  degradation in accuracy, coverage or efficiency. R2 gives the directional
  predictions.
- H4 superseded. The 90% sensitivity objective and persistence rule become a secondary
  descriptive comparator (Amendment 1 section 6). "The signals contain information
  about failures" is evaluated through R3 and R4: a signal is informative if the
  cluster-bootstrap 95% interval of its AUROC excludes 0.5.
- H5 retained and restated. It is measured by the certified-to-oracle horizon ratio and
  by the fraction of trajectories whose certified stop falls at or before the oracle
  horizon. The three-point persistence rule is dropped. A negative result is reported.

## 3. Primary outcomes
Any primary outcome or metric in documents 01 to 04 based on state distance or
fidelity is superseded by the observable-based outcomes in Amendment 1 sections 2 to 6.
