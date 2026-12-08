# Credit Risk Modelling — Leak-Free Pipeline & FLAML AutoML

## About This Project
A machine learning pipeline to predict loan defaults (`loan_status`: `0` = Non-Default, `1` = Default) from borrower demographics, credit history, and loan characteristics.

Rather than manually tuning one model by trial and error, I used **FLAML (Fast and Lightweight AutoML)** to automatically search, benchmark, and tune **7 model families** (`LightGBM`, `XGBoost`, `XGBoost LimitDepth`, `Random Forest`, `Extra Trees`, `L1 Logistic Regression`, and `SGD`) under 5-fold cross-validation optimizing `ROC-AUC`, followed by validation-set threshold tuning and a single unbiased evaluation on the held-out test set.

## Project Structure
- `credit_risk_modelling.ipynb` — Full walkthrough: data quality checks, EDA, leak-free split and preprocessing, feature engineering, FLAML AutoML, threshold tuning, and final test evaluation.
- `credit_risk_dataset.csv` — Credit risk dataset (`32,581` rows, `12` columns; `32,416` rows after dropping `165` duplicates; `78.1%` non-default vs. `21.9%` default).

## Workflow & Key Findings

### 1. Data Quality & EDA
- Dropped `165` exact duplicate rows upfront (`32,416` remaining) so identical records cannot appear in both train and test.
- Identified missing values in `person_emp_length` (`895`) and `loan_int_rate` (`3,116`), plus impossible numeric values (`person_age` up to `144`, `person_emp_length` up to `123`).
- EDA showed default risk climbs monotonically with `loan_grade` from **A (~10%)** to **G (~98%)**, while renters (~31%) and borrowers with a prior default on file (~38%) default well above the `21.9%` baseline.
- `loan_percent_income` (`+0.38`) and `loan_int_rate` (`+0.34`) showed the strongest positive correlation with default, while `person_age` and `cb_person_cred_hist_length` were strongly collinear (`+0.86`).

### 2. Leak-Free Preprocessing & Feature Engineering
- Split data **80% Train (`25,932`) / 10% Validation (`3,242`) / 10% Test (`3,242`)** with stratification before any learned transformations.
- Fit `SimpleImputer(strategy="median")` (`person_emp_length`, `loan_int_rate`) and percentile + IQR outlier bounds (`person_age`, `person_income`, `person_emp_length`) **only on `X_train`**, leaving real risk signals like `loan_int_rate` and `loan_percent_income` uncapped.
- Engineered three domain ratios on each split: `loan_to_income` (principal burden), `interest_to_income` (annual interest cost vs. income), and `loan_to_age` (loan size relative to age).
- Encoded `loan_grade` in natural `A → G` order, one-hot encoded `person_home_ownership` and `loan_intent`, and standard-scaled numeric features fit on `X_train` only (`20` final features).

### 3. FLAML AutoML & Model Leaderboard
Ran FLAML (`metric="roc_auc"`, 5-fold CV on `X_train_prep`) across 7 model families:

| Rank | Model | 5-Fold CV ROC-AUC |
| :--- | :--- | :--- |
| 1 | **LightGBM (`lgbm`)** | **0.9487** |
| 2 | XGBoost (`xgboost`) | 0.9444 |
| 3 | XGBoost LimitDepth (`xgb_limitdepth`) | 0.9401 |
| 4 | Random Forest (`rf`) | 0.9163 |
| 5 | Extra Trees (`extra_tree`) | 0.9102 |
| 6 | L1 Logistic Regression (`lrl1`) | 0.8693 |
| 7 | SGD (`sgd`) | 0.8455 |

### 4. Threshold Tuning & Final Test Evaluation
- Swept decision thresholds on `X_val` (`Val ROC-AUC: 0.9501`, `Val PR-AUC: 0.9075`) and selected **`0.45`** for the best F1 (`0.835`) with `95.0%` precision and `74.5%` recall.
- Evaluated once on the untouched `X_test` split at threshold `0.45`:
  - **Test ROC-AUC:** `0.9482` | **Test PR-AUC:** `0.9096` | **Accuracy:** `94%`
  - **Default (Class 1):** `0.94` Precision, `0.75` Recall, `0.84` F1-Score — catching **535 of 709** defaults with only **36 false alarms** out of 2,533 non-defaults.

## Tech Stack
- `pandas`, `numpy`, `matplotlib`, `seaborn`
- `scikit-learn`, `flaml`, `lightgbm`, `xgboost`
