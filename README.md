# Shortcut-Audited Two-Stage Cascade for CCTV Anomaly Detection

CS-245 Machine Learning term project (Fall 2026), SEECS, NUST.

We detect anomalies in CCTV clips from the **SCVD** dataset (481 clips: Normal / Violence / Weaponized) with a two-stage cascade:

- **Stage 1:** normal vs. anomalous
- **Stage 2:** unarmed violence vs. weaponized violence

The main finding is that **clip length is a shortcut** in SCVD: length alone gives a cross-validated Stage 1 AUC of 0.94 but only 0.54 when clips of similar length are compared. Every model is therefore scored with a **duration-matched AUC**, and evaluated with **scene-grouped cross-validation** because near-duplicate clips inflate ordinary CV.

## Team and module ownership

| Member | CMS | Module |
|---|---|---|
| Hamza Muhammad Iqbal | 503052 | Data pipeline and features (pose + optical flow, CLIP, person crops, YOLO-World), shared helpers, notebooks, paper integration |
| Muhammad Abdullah | 503781 | Models: model zoo (LR → SVM → MLP), NumPy MLP and Parzen window from scratch, R3D-18 fine-tuning, PCA and unsupervised baselines, imbalance study, information theory / gradient descent / calibration |
| Muhammad Faran | 506706 | Evaluation and analysis: shortcut audit, paired bootstrap, learning curves and error analysis, scene-grouped CV, robust final evaluation and cascade, deployment timing and drift, figures |

## Repository layout

```
src/        all scripts (run from one working folder, see run_all.sh)
data/       extracted features and the clip manifest (gzipped CSV)
results/    tables, figures, predictions and logs of the final run
notebooks/  Kaggle notebooks (Part 1, Part 2, fine-tuning)
paper/      IEEE paper (LaTeX + PDF)
```

## How to run

1. Create a Kaggle notebook with a GPU (T4), Internet on, and attach the dataset
   *Smart-City CCTV Violence Detection Dataset (SCVD)*.
2. Clone this repo inside the notebook and run:
   ```bash
   bash run_all.sh /kaggle/working
   ```
   The extracted features in `data/` are reused. Set `REDO_FEATURES=1` to extract them again from the videos (about 1 hour on a T4).

## Main results (scene-grouped 5-fold CV × 5 repeats, all 481 clips)

| | Best model | AUC | Duration-matched AUC |
|---|---|---|---|
| Stage 1 | CLIP + crops + zero-shot, logistic regression | 0.963 ± 0.007 | 0.945 |
| Stage 2 | CLIP, linear SVM | 0.849 ± 0.018 | 0.816 |
| (control) | clip length only | 0.949 | 0.563 |

Three-class cascade: **79.8 ± 1.0 % accuracy**, anomaly recall 0.91 (grouped CV); **81.7 % accuracy with zero false alarms** on the official test split.

## Dataset

T. Aremu *et al.*, "SSIVD-Net: A Novel Salient Super Image Classification & Detection Technique for Weaponized Violence," arXiv:2207.12850. Videos are not included in this repository.
