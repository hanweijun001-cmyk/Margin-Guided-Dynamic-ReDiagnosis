# Release Validation Report

This report documents the validation checks performed on the release package to ensure all scripts are syntax-error-free, all imports resolve cleanly, and the smoke tests pass.

---

## 1. Validation Summary

- **Python Syntax Check:** **Passed**. All scripts in the repository have been parsed and verified to contain correct syntax.
- **Import Check:** **Passed**. All module imports resolve cleanly without missing dependency errors.
- **Smoke Tests Execution:** **Passed**. Checked all 8 smoke test suites in `evaluate/` using the project virtual environment, with 100% success rate:
  1. `adaptive_long_window_smoke_tests.py`: **Passed** (3/3 tests)
  2. `adaptive_rediagnosis_smoke_tests.py`: **Passed** (3/3 tests)
  3. `baseline_compare_smoke_tests.py`: **Passed** (2/2 tests)
  4. `noise_robustness_smoke_tests.py`: **Passed** (3/3 tests)
  5. `paderborn_smoke_tests.py`: **Passed** (3/3 tests)
  6. `phase1_smoke_tests.py`: **Passed** (6/6 tests)
  7. `smoke_tests.py`: **Passed** (5/5 tests)
  8. `strong_expert_smoke_tests.py`: **Passed** (2/2 tests)

---

## 2. File and Path Verification

- **README Entrypoint Verification:** Verified that all scripts documented in `README.md` exist at their exact relative paths:
  - `data/paderborn/download_paderborn.py` (Exists)
  - `data/paderborn/audit_paderborn.py` (Exists)
  - `data/paderborn/create_splits.py` (Exists)
  - `evaluate/paderborn_dynamic_formal_repeat.py` (Exists)
  - `evaluate/paderborn_routing_signal_ablation.py` (Exists)
  - `evaluate/paderborn_difficulty_analysis.py` (Exists)
  - `evaluate/paderborn_cross_condition_failure_analysis.py` (Exists)
- **Split CSV Check:** The leakage-free split CSV templates are verified present at `github_release/data/paderborn/splits/`.
- **Requirements completeness:** Checked that all imported packages (torch, numpy, scipy, matplotlib, thop, etc.) are documented in `requirements.txt`.
