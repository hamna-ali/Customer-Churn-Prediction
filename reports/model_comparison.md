# Model Comparison & Experimentation Report (Phase 4)

## 1. Overview & Evaluation Protocol

This report documents the systematic evaluation of classification architectures for Customer Churn Prediction.
To prevent data leakage, each candidate model is embedded inside an unfitted `scikit-learn` `Pipeline` with the preprocessing `ColumnTransformer`, so that imputation and scaling statistics are fit strictly within each training fold.

- **Dataset Splits**: 4,930 training records, 1,056 validation records, 1,057 test records (test set held out).
- **Primary Selection Metric**: **PR-AUC (Average Precision)** due to class imbalance (~26.5% churn prevalence).
- **Secondary Metrics**: ROC-AUC, F1-score, Recall, Precision, and Accuracy.
- **Cross-Validation**: 5-Fold Stratified K-Fold (`shuffle=True`, `random_state=42`).

## 2. Model Performance Summary Table

| Model Name | CV PR-AUC (Mean ± Std) | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val F1 | Val Recall | Val Precision | Val Accuracy |
|---|---|---|---|---|---|---|---|---|
| **Tuned XGBoost** | 0.6715 ± 0.0207 | 0.8481 | 0.6459 | 0.8504 | 0.5855 | 0.5321 | 0.6507 | 0.8002 |
| **XGBoost (Unweighted)** | 0.6651 ± 0.0206 | 0.8446 | 0.6456 | 0.8460 | 0.5957 | 0.5500 | 0.6498 | 0.8021 |
| **XGBoost (Weighted)** | 0.6659 ± 0.0215 | 0.8440 | 0.6414 | 0.8456 | 0.6303 | 0.8036 | 0.5184 | 0.7500 |
| **Random Forest (Unweighted)** | 0.6650 ± 0.0202 | 0.8452 | 0.6381 | 0.8429 | 0.5794 | 0.5214 | 0.6518 | 0.7992 |
| **Tuned Random Forest** | 0.6647 ± 0.0146 | 0.8409 | 0.6360 | 0.8413 | 0.5775 | 0.5321 | 0.6314 | 0.7936 |
| **Logistic Regression (Balanced)** | 0.6585 ± 0.0221 | 0.8441 | 0.6314 | 0.8449 | 0.6247 | 0.8143 | 0.5067 | 0.7405 |
| **Logistic Regression (Unweighted)** | 0.6604 ± 0.0195 | 0.8442 | 0.6308 | 0.8454 | 0.6182 | 0.5929 | 0.6459 | 0.8059 |
| **Tuned Logistic Regression** | 0.6606 ± 0.0194 | 0.8442 | 0.6300 | 0.8454 | 0.6182 | 0.5929 | 0.6459 | 0.8059 |
| **Random Forest (Balanced)** | 0.6608 ± 0.0169 | 0.8448 | 0.6287 | 0.8419 | 0.6364 | 0.8250 | 0.5179 | 0.7500 |
| **Decision Tree (Unweighted)** | 0.6045 ± 0.0262 | 0.8186 | 0.6136 | 0.8359 | 0.5863 | 0.5821 | 0.5906 | 0.7822 |
| **Tuned Decision Tree** | 0.6145 ± 0.0280 | 0.8161 | 0.5955 | 0.8153 | 0.6070 | 0.8000 | 0.4891 | 0.7254 |
| **Decision Tree (Balanced)** | 0.5969 ± 0.0216 | 0.8133 | 0.5869 | 0.8210 | 0.6102 | 0.7714 | 0.5047 | 0.7386 |
| **Baseline (Dummy Most Frequent)** | 0.2653 ± 0.0005 | 0.5000 | 0.2652 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.7348 |

## 3. Impact of Class Weighting Strategies

1. **Logistic Regression**:
   - *Unweighted (`class_weight=None`)*: Achieves high precision at default threshold (0.50), but lower recall.
   - *Balanced (`class_weight='balanced'`)*: Significantly boosts default recall (from ~55% to ~80%) and raises F1 score at default threshold 0.50.
2. **Random Forest & Decision Trees**:
   - Unweighted tree models heavily prioritize the majority negative class.
   - Balanced trees improve minority class sensitivity and provide better probability calibration for churn rank-ordering.
3. **XGBoost**:
   - `scale_pos_weight = 2.7691` (computed as $3622 / 1308$ from training labels) balances gradients between classes.
   - Both unweighted and weighted variants achieve top-tier PR-AUC, with the weighted model delivering superior raw recall at the default 0.50 threshold.

## 4. Hyperparameter Tuning Findings

### Tuned Logistic Regression
- **Best CV PR-AUC**: `0.6606`
- **Optimal Hyperparameters**: `{'classifier__solver': 'lbfgs', 'classifier__penalty': 'l2', 'classifier__class_weight': None, 'classifier__C': 0.5}`

### Tuned Decision Tree
- **Best CV PR-AUC**: `0.6145`
- **Optimal Hyperparameters**: `{'classifier__min_samples_split': 10, 'classifier__min_samples_leaf': 20, 'classifier__max_depth': 8, 'classifier__criterion': 'entropy', 'classifier__class_weight': 'balanced'}`

### Tuned Random Forest
- **Best CV PR-AUC**: `0.6647`
- **Optimal Hyperparameters**: `{'classifier__n_estimators': 150, 'classifier__min_samples_split': 2, 'classifier__min_samples_leaf': 2, 'classifier__max_features': None, 'classifier__max_depth': 8, 'classifier__class_weight': None}`

### Tuned XGBoost
- **Best CV PR-AUC**: `0.6715`
- **Optimal Hyperparameters**: `{'classifier__subsample': 0.7, 'classifier__scale_pos_weight': 1.0, 'classifier__reg_lambda': 10.0, 'classifier__n_estimators': 100, 'classifier__max_depth': 3, 'classifier__learning_rate': 0.05, 'classifier__colsample_bytree': 0.8}`

## 5. Visualizations Generated
- Model comparison metrics: [`reports/figures/model_development/model_comparison.png`](figures/model_development/model_comparison.png)
- Cross-validation scores (Mean ± Std): [`reports/figures/model_development/cv_score_comparison.png`](figures/model_development/cv_score_comparison.png)
- Receiver Operating Characteristic (ROC) curves: [`reports/figures/model_development/roc_curves.png`](figures/model_development/roc_curves.png)
- Precision-Recall (PR) curves: [`reports/figures/model_development/precision_recall_curves.png`](figures/model_development/precision_recall_curves.png)
- Confusion matrices: [`reports/figures/model_development/confusion_matrices.png`](figures/model_development/confusion_matrices.png)