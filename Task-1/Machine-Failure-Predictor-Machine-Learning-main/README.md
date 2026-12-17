# Machine-Failure-Predictor-Machine-Learning
# SIGAI_M01: Machine Failure Prediction

Predicts whether a machine will fail, using the AI4I 2020 Predictive Maintenance dataset (UCI). Submitted by [Name], [Roll No].

## Approach
1. **Data understanding and cleaning (Q2):** checked for missing values, duplicates and strange values (none found). Dropped the ID columns (UDI, Product ID) and the failure-type columns (TWF, HDF, PWF, OSF, RNF), because the failure types are only known after a failure and would leak the answer.
2. **Exploration and features (Q3):** made box plots, a count plot, a bar plot and a scatter plot comparing failed and healthy machines. Created three new features: `power` (torque x speed, in watts), `temp_diff` (process minus air temperature) and `strain` (tool wear x torque). A with/without comparison showed they improve cross-validation scores. All preparation (scaling, one-hot encoding of `type`) is in one scikit-learn Pipeline, so statistics are learned from training data only and the test data does not leak.
3. **Modelling (Q1):** only about 3.4% of machines fail, so accuracy is misleading (a model that always predicts "no failure" scores 96.6% accuracy with 0 recall). I used `class_weight="balanced"` and compared logistic regression, decision tree, random forest and KNN with 5-fold cross-validation on the training set. Settings (tree depth, KNN neighbours) were tuned the same way. The final model is a random forest (`max_depth=4`) with a decision threshold of 0.7, chosen from cross-validated probabilities.
4. **Final test:** evaluated once on a held-out 20% test set: accuracy 0.987, precision 0.81, recall 0.81, F1 0.81.

## Setup
1. Install Python 3.9 or later.
2. Install the libraries: `pip install -r requirements.txt`
3. Download `ai4i2020.csv` from https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset and place it in the same folder as the notebook. The dataset is not included in this repository.

## How to run
Run `jupyter notebook`, open `[notebook name].ipynb`, and choose Kernel > Restart Kernel and Run All Cells. A fixed random seed (`random_state=42`) is used throughout, so results are reproducible.

## Files
- `Machine_predictor.ipynb`: code, outputs and written answers (Q2, Q3, then Q1)
- `requirements.txt`: required libraries
- `README.md`: this file
