# Margin-Guided Dynamic Re-diagnosis for Efficient Bearing Fault Diagnosis

This repository contains the official implementation and reproducibility scripts for the paper: **"Margin-Guided Dynamic Re-diagnosis for Efficient Bearing Fault Diagnosis"**.

---

## 1. Methodology Overview
Our proposed dynamic re-diagnosis framework addresses the limitation of fixed computation allocation in traditional bearing fault diagnosis by adapting the inference path to sample difficulty:
- **CNN First-Pass Expert:** A lightweight, fast CNN processes all input vibration windows first.
- **Probability Margin Difficulty Estimation:** Softmax probability margin is computed for each sample to estimate its classification difficulty (small margin indicates high difficulty).
- **Selective Re-diagnosis:** Low-margin (difficult) samples are dynamically routed to a higher-capacity **ResNet1D Expert** for re-diagnosis, while high-margin (easy) samples keep the CNN output.
- **No Learnable Router:** Routing thresholds are calibrated offline using validation-set margin quantiles.

---

## 2. Key Experimental Results (In-condition)
Evaluating on the Paderborn University bearing dataset under in-condition splits:
- **Dynamic top50:** F1 Score = $0.9739 \pm 0.0008$ with average FLOPs of **25.48M** (approaching the pure ResNet1D expert F1 of $0.9808 \pm 0.0010$ with **39.29M** FLOPs).
- **Efficiency Gains:** Dynamic top50 achieves approximately a **35% reduction in average FLOPs** compared to always executing the ResNet1D model.
- **Baseline Comparison:** Margin-guided dynamic routing consistently outperforms matched random routing.

> [!NOTE]
> **Limitations under condition shift:** Dynamic margin-guided routing does not outperform matched random routing under domain shift (cross-condition split) due to high error overlap, harmful routing, and weaker validation difficulty signals. This method is supported primarily as an in-condition efficiency strategy.

---

## 3. Installation
Create a Python virtual environment and install the required dependencies:
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 4. Data Preparation
We use the official **Paderborn University Bearing DataCenter** dataset. Since the raw data is approximately 25 GB, it is not distributed with this repository. Follow the steps below to download and prepare the dataset:

1. **Download Raw Data:**
   Run the download script to fetch the official `.rar` archives directly from the university site. (Note: You must have `7z` or another extractor on your PATH for automatic extraction).
   ```bash
   python data/paderborn/download_paderborn.py
   ```
2. **Audit Raw Files:**
   Run the audit script to verify data integrity and parse condition codes.
   ```bash
   python data/paderborn/audit_paderborn.py
   ```
3. **Generate Leakage-Free splits:**
   Generate the deterministic file-level splits for in-condition and cross-condition setups.
   ```bash
   python data/paderborn/create_splits.py
   ```

---

## 5. Experiment Reproduction
To train the expert baselines and reproduce the dynamic routing results, run the following scripts:

- **Main In-condition Dynamic Routing (Repeat=3):**
  Trains fixed CNN/ResNet1D experts over 3 seeds and evaluates the dynamic top30/top50 configurations:
  ```bash
  python evaluate/paderborn_dynamic_formal_repeat.py
  ```
- **Routing Signal Ablation Study:**
  Compares different uncertainty signals (margin, confidence, entropy) against random routing:
  ```bash
  python evaluate/paderborn_routing_signal_ablation.py
  ```
- **Difficulty Signal AUC Analysis:**
  Evaluates the area under the ROC curve for identifying wrong CNN predictions:
  ```bash
  python evaluate/paderborn_difficulty_analysis.py
  ```
- **Cross-condition Failure Analysis:**
  Analyzes recoverable samples, harmful routing, and error overlap under load/speed shift:
  ```bash
  python evaluate/paderborn_cross_condition_failure_analysis.py
  ```

---

## 6. Citation
If you find this codebase or paper useful, please cite:
```bibtex
@article{han2026margin,
  title={Margin-Guided Dynamic Re-diagnosis for Efficient Bearing Fault Diagnosis},
  author={Han, Weijun and Zhang, Danni},
  journal={Submitted},
  year={2026}
}
```
*(Please update this citation block after official publication).*

---

## 7. License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
