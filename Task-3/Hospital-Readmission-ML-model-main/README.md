# Hospital-Readmission-ML-model
# SIGAI_M02: Hospital Stay and Readmission Prediction

Predicts how long a diabetic patient stays in hospital (linear regression) and whether the patient is readmitted soon after discharge (logistic regression), using the Diabetes 130-US Hospitals dataset (UCI). Submitted by [Name], [Roll No].

## Targets and features
- **Regression target:** `time_in_hospital` (days, 1 to 14).
- **Classification target:** readmission. The dataset's `readmitted` column only records `<30`, `>30` and `NO`, with no 1-week information, so I defined the positive class as readmission within 30 days (`<30`) [or: as defined by the organizers: ...]. About 11% of visits are positive.
- **Features (as specified in the task):** `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`. For logistic regression, `time_in_hospital` is also used as a feature.

## Approach
1. **Exploration (Q2):** checked the selected columns for missing values (none), duplicates and strange values (none impossible), and plotted the targets and the relationships between features and targets. Stays are right-skewed, longer stays go with more medications and lab procedures, and readmission is related most to the number of earlier inpatient visits.
2. **Split:** one 80/20 train/test split, stratified on the readmission target, with `random_state=42`.
3. **Linear regression (Q3):** compared with a baseline that always predicts the average stay. I report the fitted equation, interpret the intercept and coefficients, and evaluate with MAE, MSE, RMSE and R². I also include actual-vs-predicted and residual plots, and a hand calculation of the MSE on 5 test rows.
4. **Logistic regression (Q4):** compared with a baseline that never predicts readmission. I interpret the coefficients as odds ratios, calculate one patient's probability by hand, and choose the decision threshold (0.10) from cross-validated probabilities on the training set only. The test set was used once at the end.
5. **Comparison (Q1):** training vs test scores for both models, why each model suits only its own target, and what the residuals say about the assumptions of linear regression.

## Main results (test set)
| Model | Result |
|---|---|
| Baseline (mean stay) | MAE 2.35, RMSE 2.98, R2 0.00 |
| Linear regression | MAE 1.95, RMSE 2.55, R2 0.27 (train and test are nearly identical) |
| Logistic regression, threshold 0.10 | Accuracy 0.58, precision 0.15, recall 0.62, F1 0.25, ROC-AUC 0.64 |
| Baseline (never readmitted) | Accuracy 0.89, recall 0.00 |

The baseline's accuracy is higher than the model's even though it catches no readmissions, which shows why accuracy alone is misleading on this imbalanced target. Both models are modest, because the 7 features carry limited information.

## Setup
1. Install Python 3.9 or later.
2. Install the libraries: `pip install -r requirements.txt`
3. Download `diabetic_data.csv` from https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 and place it in the same folder as the notebook. The dataset is not included in this repository. (`IDS_mapping.csv` is not used.)

## How to run
Run `jupyter notebook`, open `[notebook name].ipynb`, and choose Kernel > Restart Kernel and Run All Cells. A fixed random seed (`random_state=42`) is used throughout, so results are reproducible.

## Files
- `[notebook name].ipynb`: code, outputs and written answers
- `requirements.txt`: required libraries
- `README.md`: this file
