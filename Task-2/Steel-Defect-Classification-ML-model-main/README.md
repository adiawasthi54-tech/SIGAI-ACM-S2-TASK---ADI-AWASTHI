# Steel-Defect-Classification-ML-model
# Steel Defect Classification (SIGAI_M03)

## Overview
This project solves the **Steel Defect Classification** task using the UCI Steel Plates Faults dataset. The goal is to classify steel plate records into one of 7 defect types using **Decision Tree** and **Random Forest** classifiers.

**Dataset:** [Steel Plates Faults (UCI)](https://archive.ics.uci.edu/dataset/198/steel+plates+faults)  
1,941 records, 27 numerical features, 7 defect classes: `Pastry`, `Z_Scratch`, `K_Scratch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`.

## Approach
1. **Data Cleaning & Checks:** Verified no missing values or duplicate rows, checked value ranges, and validated that the 7 one-hot target columns form a valid single-label multi-class target.
2. **EDA:** Generated 5+ exploratory plots (class distribution, boxplots by defect type, steel type proportions, correlation heatmap) and recorded 3 key findings.
3. **Splitting:** Used a stratified **Train / Validation / Test** split. Validation was used for hyperparameter tuning and model selection; the test set was kept untouched until final evaluation.
4. **Models & Tuning:**
   - **Decision Tree:** Tuned `max_depth`, `min_samples_leaf`, and `class_weight`.
   - **Random Forest:** Tuned `n_estimators`, `max_depth`, and `class_weight`.
   - Handled severe class imbalance using `class_weight='balanced'` and evaluated with Macro F1.
5. **Selection & Final Evaluation:** Random Forest achieved the best validation Macro F1 (0.8242 vs 0.7671 for Decision Tree), was refit on train+validation, and evaluated once on the test set (Accuracy 0.798, Macro F1 0.831).
