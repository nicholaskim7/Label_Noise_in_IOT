# Label Noise Investigation in IoT Intrusion Detection Datasets

## Overview

This project investigates label noise and class imbalance in IoT intrusion detection datasets. The primary focus is on understanding how synthetic label noise impacts model performance and how stratified sampling can protect minority classes during experimentation. Specifically:

- Symmetric synthetic noise is introduced by flipping 20% of the labels in the training sets.
- The CICIOT23 dataset is extremely large, containing over 1 million instances, which motivated the creation of smaller stratified subsets.
- Confident learning techniques are applied to detect and correct potentially mislabeled instances.

---

## Datasets Used

This project uses the following publicly available intrusion detection datasets:

- CICIOT23 (2023 CIC IoT Dataset)
https://www.kaggle.com/datasets/himadri07/ciciot2023
- RTIOT22 (Real-Time IoT 2022 Dataset)
https://archive.ics.uci.edu/dataset/942/rt-iot2022

These datasets are publicly available and may be found through academic release pages or platforms such as Kaggle.

Note: The raw datasets are not included in this repository due to file size constraints.

---

## Class Imbalance and Minority Class Preservation

Both datasets exhibit significant class imbalance, where certain attack categories are heavily underrepresented compared to dominant classes.

During early experimentation, random sampling caused minority classes to become nearly extinct in reduced training splits. This led to unstable training behavior and unreliable evaluation results.

To address this issue, stratified sampling was implemented to preserve proportional class representation across splits. This ensures that minority attack classes remain present in both training and testing subsets.

---

## Stratified Subsets Created

The following stratified datasets were generated:

- `train_stratified_200k.csv`
  - Approximately 200,000 samples
  - Stratified to preserve minority class distribution

- `test_stratified_50k.csv`
  - Approximately 50,000 samples
  - Maintains proportional class representation

These subsets were created to:

- Prevent minority class collapse
- Enable stable label noise experiments
- Ensure fair evaluation across attack categories

---

## Research Focus

This project explores:

- Synthetic label noise injection
- Noise correction techniques
- Robust learning under class imbalance
- Minority class preservation during sampling

---

## Reproducibility

To reproduce results:

1. Download CICIOT23 and RTIOT22 datasets from their public sources.
2. Place them in the following directory structure:

   CICIOT23/
   RTIOT22/

3. Run:
   - `explore_ciciot23.py`
   - `explore_rtiot22.py`
   - Stratification scripts
   - Notebook experiments