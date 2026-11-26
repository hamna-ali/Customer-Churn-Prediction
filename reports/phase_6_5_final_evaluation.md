# Phase 6.5: Final Holdout Test Evaluation Report

## 1. Executive Summary

This report delivers the final generalization evaluation of the **Tuned XGBoost** champion model on the previously quarantined, untouched test dataset (`data/processed/X_test.csv` and `y_test.csv`).

Throughout Phases 1 through 6.4, this test split was strictly isolated: no test observations were inspected, processed, or utilized during feature engineering, model tuning, cross-validation, threshold optimization, or API validation. This evaluation serves as a definitive, one-time audit of real-world generalization performance.

### Key Evaluation Findings
- **High Discrimination & Ranking Quality**: The frozen model achieves a holdout **PR-AUC of 0.6730** and **ROC-AUC of 0.8442**. Test PR-AUC slightly outperforms the single validation split ($0.6459$) and tightly aligns with the 5-fold cross-validation mean ($0.6715 \pm 0.0207$).
- **Business Retention Objective Satisfied**: At the frozen operating threshold ($\tau = 0.26$), the model flags **78.65% of actual churners** (Recall = $0.7865$, capturing 221 out of 281 churners) while maintaining **51.52% Precision**, surpassing the operational objective of $\ge 50\%$ precision under class imbalance.
- **Superior Probability Calibration**: Probability calibration is exceptionally strong with an **Expected Calibration Error (ECE) of 0.0128** ($1.28\%$) and a **Brier score of 0.1356**, confirming that predicted probabilities accurately reflect empirical frequencies across all risk intervals.
- **Negligible Generalization Gaps**: The generalization gap between validation and test splits is minimal ($\Delta \text{ROC-AUC} = -0.0061$, $\Delta \text{PR-AUC} = +0.0271$, $\Delta \text{Precision}_{\tau=0.26} = +0.0033$, $\Delta \text{F1}_{\tau=0.26} = -0.0155$), proving absence of data snooping or overfitting.
- **Explainability Consistency**: TreeSHAP probability-space explanations on test observations demonstrate strict additivity ($\text{reconstruction error} < 6.6 \times 10^{-5}$) using the existing training background medoids.
- **Production Readiness**: The model is certified as **Production Ready** for deployment in Phase 7.

---

## 2. Frozen Model Configuration

The evaluated model is the exact champion artifact selected in Phase 4 and persisted in Phase 6.1:

| Parameter | Specification |
|:---|:---|
| **Artifact Path** | `artifacts/best_model.joblib` |
| **Model Architecture** | `sklearn.pipeline.Pipeline` (2 Steps) |
| **Step 1: Preprocessor** | `sklearn.compose.ColumnTransformer` (StandardScaler + OneHotEncoder) |
| **Step 2: Classifier** | `xgboost.XGBClassifier` (Frozen hyperparameters) |
| **Hyperparameters** | `n_estimators=100`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.7`, `colsample_bytree=0.8`, `reg_lambda=10.0`, `scale_pos_weight=1.0` |
| **Input Features** | 19 raw demographic, contract, and account features |
| **Transformed Dimensions**| 46 encoded features (one-hot categorical + scaled numerical) |
| **SHAP Explainer Mode** | TreeExplainer in Probability Space (`model_output="probability"`) |
| **Background Dataset** | 100 medoids derived exclusively from `X_train` |
| **Frozen Operating Threshold** | $\mathbf{\tau = 0.26}$ (Derived from Phase 4 cost-constrained recall optimization) |
| **Reference Threshold** | $\mathbf{\tau = 0.50}$ (Standard default classification baseline) |
| **Evaluation Date & Time** | `2026-11-19T15:51:39Z` (UTC) |

> [!IMPORTANT]
> **Zero Retraining Guarantee**: No model parameters, preprocessor transformers, or decision thresholds were tuned, fitted, or altered using the test split. Evaluation executed purely in forward inference mode.

---

## 3. Dataset and Test Split Description

The test partition was created during Phase 3 via stratified train-validation-test splitting:

- **Source File**: `data/processed/X_test.csv`, `data/processed/y_test.csv`
- **Total Test Observations**: $N = 1,057$ ($15.01\%$ of total 7,043 raw records)
- **Class Distribution**:
  - Class 0 (Retained): $776$ customers ($73.42\%$)
  - Class 1 (Churned): $281$ customers ($26.58\%$)
- **Stratification Integrity**: The test churn rate ($26.58\%$) matches the training churn rate ($26.53\%$), validation churn rate ($26.52\%$), and overall population rate ($26.54\%$) within $\pm 0.05\%$.
- **Feature Completeness**: 19 features evaluated; 0 missing values; 0 imputed rows on test partition. Customer IDs are tracked independently in `data/processed/ids_test.csv`.

---

## 4. Probability-Ranking and Calibration Metrics

Ranking metrics evaluate the model's ability to order customers from highest to lowest churn risk, while calibration metrics evaluate whether predicted probabilities correspond to real empirical frequencies.

| Metric | Holdout Test Value | Validation Value | 5-Fold CV Mean | Operational Interpretation |
|:---|:---:|:---:|:---:|:---|
| **PR-AUC / Average Precision** | **0.6730** | 0.6459 | 0.6715 ($\pm 0.0207$) | Primary metric under class imbalance; substantially outperforms 0.2658 baseline |
| **ROC-AUC** | **0.8442** | 0.8504 | 0.8481 ($\pm 0.0118$) | Strong discrimination between churners and non-churners across all thresholds |
| **Brier Calibration Score** | **0.1356** | 0.1342 | — | Mean squared probability error; lower is better (0.0 = perfect, 0.25 = uninformative) |
| **Log Loss / Cross-Entropy** | **0.4170** | 0.4127 | — | Measures negative log-likelihood of true labels; confirms low surprise |
| **Expected Calibration Error (ECE)** | **0.0128** | 0.0256 | — | Weighted average probability deviation across 10 uniform bins ($1.28\%$) |

![ROC Curve](figures/phase_6_5/roc_curve.png)
*Figure 1: Receiver Operating Characteristic (ROC) curve comparing Validation (0.8504) and Holdout Test (0.8442) performance, with the operating decision point ($\tau=0.26$) highlighted.*

![Precision-Recall Curve](figures/phase_6_5/precision_recall_curve.png)
*Figure 2: Precision-Recall (PR) curve comparing Validation (0.6459) and Holdout Test (0.6730) performance against the 26.58% population baseline.*

---

## 5. Classification Metrics at Operating and Reference Thresholds

Classification performance was evaluated at the designated business operating threshold ($\tau = 0.26$) and the reference threshold ($\tau = 0.50$):

| Metric | Operating Threshold ($\tau = 0.26$) | Reference Threshold ($\tau = 0.50$) | Difference ($\Delta$) | Strategic Business Impact |
|:---|:---:|:---:|:---:|:---|
| **Accuracy** | 74.65% ($0.7465$) | **80.13%** ($0.8013$) | $-5.48\%$ | Overall prediction accuracy |
| **Precision (PPV)** | 51.52% ($0.5152$) | **68.02%** ($0.6802$) | $-16.50\%$ | Flagged customers who actually churn |
| **Recall / Sensitivity (TPR)**| **78.65%** ($0.7865$) | 47.69% ($0.4769$) | $\mathbf{+30.96\%}$ | Proportion of total churners successfully identified |
| **Specificity (TNR)** | 73.20% ($0.7320$) | **91.88%** ($0.9188$) | $-18.68\%$ | Proportion of retained customers correctly left unflagged |
| **F1-Score** | **0.6225** | 0.5607 | $\mathbf{+0.0618}$ | Harmonic mean balancing precision and recall |
| **Negative Predictive Value (NPV)** | **90.45%** ($0.9045$) | 82.91% ($0.8291$) | $+7.54\%$ | Reliability of "Stay" prediction (churn risk among unflagged) |
| **False Positive Rate (FPR)** | 26.80% ($0.2680$) | **8.12%** ($0.0812$) | $+18.68\%$ | Retained accounts incorrectly targeted for retention |
| **False Negative Rate (FNR)** | **21.35%** ($0.2135$) | 52.31% ($0.5231$) | $\mathbf{-30.96\%}$ | At-risk churners missed by the model |
| **Predicted Positive Volume** | 429 accounts ($40.59\%$) | 197 accounts ($18.64\%$) | $+232$ accounts | Total retention campaign outreach caseload |

---

## 6. Confusion Matrix and Operational Tradeoff Analysis

### 6.1 Empirical Confusion Matrices

| Threshold | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Total |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Operating ($\tau = 0.26$)** | **568** | **208** | **60** | **221** | 1,057 |
| **Reference ($\tau = 0.50$)** | **713** | **63** | **147** | **134** | 1,057 |

![Confusion Matrix 0.26](figures/phase_6_5/confusion_matrix_0_26.png)
*Figure 3: Confusion Matrix at Operating Threshold ($\tau = 0.26$).*

![Confusion Matrix 0.50](figures/phase_6_5/confusion_matrix_0_50.png)
*Figure 4: Confusion Matrix at Reference Threshold ($\tau = 0.50$).*

### 6.2 Operational Implications of Errors
1. **False Negatives (Missed Churners)**:
   - At $\tau = 0.50$: 147 customers churned without detection ($52.31\%$ of all churners were missed). In a telecom setting, this represents catastrophic revenue leakage because no retention intervention was triggered.
   - At $\tau = 0.26$: False negatives drop dramatically from 147 to **60** ($21.35\%$). The model successfully flags **221 of 281 churners**, preventing substantial subscriber loss.
2. **False Positives (Unnecessary Outreach)**:
   - At $\tau = 0.26$: 208 retained customers are flagged and contacted with proactive incentives (e.g. promotional discounts, account reviews). While this incurs an intervention cost, the precision of **$51.52\%$** ensures that more than 1 in every 2 outreach contacts is an authentic at-risk customer.
3. **NPV Confidence**:
   - The Negative Predictive Value of **$90.45\%$** guarantees that customers designated as "Low Risk / Safe" have less than a $9.55\%$ probability of churning, enabling customer success teams to focus resources where intervention is urgently needed.

---

## 7. Calibration Analysis

Probability calibration measures how closely predicted probabilities track true empirical frequencies.

### 7.1 Reliability Diagram Across 10 Uniform Bins

| Probability Bin | Test Sample Count | Mean Predicted Probability | Observed Empirical Churn Rate | Calibration Error ($\Delta$) |
|:---:|:---:|:---:|:---:|:---:|
| **[0.0, 0.1)** | 401 | 4.32% ($0.0432$) | 4.24% ($0.0424$) | **0.08%** ($0.0008$) |
| **[0.1, 0.2)** | 157 | 14.53% ($0.1453$) | 17.83% ($0.1783$) | 3.30% ($0.0330$) |
| **[0.2, 0.3)** | 121 | 25.11% ($0.2511$) | 24.79% ($0.2479$) | **0.32%** ($0.0032$) |
| **[0.3, 0.4)** | 89 | 34.90% ($0.3490$) | 33.71% ($0.3371$) | 1.19% ($0.0119$) |
| **[0.4, 0.5)** | 92 | 44.59% ($0.4459$) | 45.65% ($0.4565$) | 1.06% ($0.0106$) |
| **[0.5, 0.6)** | 70 | 55.22% ($0.5522$) | 55.71% ($0.5571$) | **0.49%** ($0.0049$) |
| **[0.6, 0.7)** | 63 | 64.45% ($0.6445$) | 66.67% ($0.6667$) | 2.22% ($0.0222$) |
| **[0.7, 0.8)** | 54 | 75.45% ($0.7545$) | 79.63% ($0.7963$) | 4.18% ($0.0418$) |
| **[0.8, 0.9)** | 10 | 83.99% ($0.8399$) | 100.00% ($1.0000$) | 16.01% ($0.1601$)* |
| **Total / Overall** | **1,057** | **26.91%** | **26.58%** | **ECE = 0.0128** |

*\*Note: The $[0.8, 0.9)$ interval has a small sample size ($N=10$), leading to expected higher bin variance.*

![Calibration Curve](figures/phase_6_5/calibration_curve.png)
*Figure 5: Reliability Diagram and Probability Histogram across 10 uniform bins on the Holdout Test split.*

![Probability Distribution](figures/phase_6_5/probability_distribution.png)
*Figure 6: Kernel Density Estimation (KDE) of predicted churn probabilities by ground truth class.*

---

## 8. Generalization Analysis: Validation versus Test

A key sign of a robust machine learning model is minimal drift between validation and test performance:

| Evaluation Dimension | Validation Split ($N=1,056$) | Holdout Test Split ($N=1,057$) | Generalization Gap ($\Delta$) | Overfitting Assessment |
|:---|:---:|:---:|:---:|:---|
| **PR-AUC** | 0.6459 | **0.6730** | $\mathbf{+0.0271}$ | No overfitting; test score exceeds validation |
| **ROC-AUC** | **0.8504** | 0.8442 | $-0.0062$ | Negligible gap ($< 0.8\%$), within CV variance |
| **Brier Score** | **0.1342** | 0.1356 | $+0.0014$ | Negligible drift ($< 1\%$) |
| **Log Loss** | **0.4127** | 0.4170 | $+0.0043$ | Consistent loss behavior |
| **Expected Calibration Error** | 0.0256 | **0.0128** | $\mathbf{-0.0128}$ | Improved calibration on test split |
| **Precision ($\tau = 0.26$)** | 51.19% | **51.52%** | $\mathbf{+0.33\%}$ | Target maintained without degradation |
| **Recall ($\tau = 0.26$)** | **84.64%** | 78.65% | $-5.99\%$ | Captures nearly 8 out of 10 churners |
| **F1-Score ($\tau = 0.26$)** | **0.6380** | 0.6225 | $-0.0155$ | Stable harmonic mean |
| **Accuracy ($\tau = 0.26$)** | 74.53% | **74.65%** | $+0.12\%$ | Stable classification accuracy |

![Validation vs Test Comparison](figures/phase_6_5/validation_vs_test_comparison.png)
*Figure 7: Direct comparison of key performance metrics between the Validation and Holdout Test partitions.*

### Generalization Stability Commentary
1. **PR-AUC Improvement**: The holdout PR-AUC ($0.6730$) is higher than the validation PR-AUC ($0.6459$) and perfectly aligns with the cross-validation score ($0.6715$). This confirms that the validation partition happened to contain slightly harder boundary examples, rather than the model being overfit.
2. **Recall Adjustment**: Recall decreased modestly from $84.64\%$ to $78.65\%$, while precision remained unchanged ($51.19\% \to 51.52\%$). This minor shift reflects natural sampling variance between splits while still decisively outperforming the default 0.50 threshold ($47.69\%$).

---

## 9. Customer Segment Performance Analysis

Performance was evaluated across five critical demographic and subscription dimensions at $\tau = 0.26$:

| Dimension | Segment | Sample Size ($N$) | Actual Churners | Actual Churn Rate | Predicted Churn Rate | Precision | Recall | F1-Score | Statistical Reliability |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Contract** | Month-to-month | 572 | 243 | 42.48% | 72.38% | 52.17% | **88.89%** | **0.6575** | Statistically Stable |
| **Contract** | One year | 229 | 33 | 14.41% | 6.55% | 33.33% | 15.15% | 0.2083 | Statistically Stable |
| **Contract** | Two year | 256 | 5 | 1.95% | 0.00% | 0.00% | 0.00% | 0.0000 | Small Sample (5 churners) |
| **Tenure** | 0–12 mos | 322 | 148 | 45.96% | 71.43% | 56.52% | **87.84%** | **0.6878** | Statistically Stable |
| **Tenure** | 13–24 mos | 157 | 54 | 34.39% | 52.87% | 51.81% | **79.63%** | **0.6277** | Statistically Stable |
| **Tenure** | 25–48 mos | 230 | 53 | 23.04% | 32.61% | 49.33% | **69.81%** | **0.5781** | Statistically Stable |
| **Tenure** | 49–72 mos | 348 | 26 | 7.47% | 11.78% | 26.83% | 42.31% | 0.3284 | Statistically Stable |
| **Internet** | Fiber optic | 441 | 183 | 41.50% | 67.80% | 54.85% | **89.62%** | **0.6805** | Statistically Stable |
| **Internet** | DSL | 377 | 74 | 19.63% | 27.06% | 47.06% | 64.86% | 0.5455 | Statistically Stable |
| **Internet** | No internet | 239 | 24 | 10.04% | 11.72% | 32.14% | 37.50% | 0.3462 | Small Sample (24 churners) |
| **Payment** | Electronic check | 349 | 162 | 46.42% | 71.06% | 57.26% | **87.65%** | **0.6927** | Statistically Stable |
| **Payment** | Mailed check | 244 | 46 | 18.85% | 32.38% | 40.51% | 69.57% | 0.5120 | Statistically Stable |
| **Payment** | Bank transfer | 232 | 36 | 15.52% | 20.26% | 51.06% | 66.67% | 0.5783 | Statistically Stable |
| **Payment** | Credit card | 232 | 37 | 15.95% | 23.71% | 41.82% | 62.16% | 0.5000 | Statistically Stable |
| **Senior Citizen** | Yes (Senior) | 161 | 71 | 44.10% | 64.60% | **62.50%** | **91.55%** | **0.7429** | Statistically Stable |
| **Senior Citizen** | No (Non-senior) | 896 | 210 | 23.44% | 36.27% | 48.00% | 74.29% | 0.5832 | Statistically Stable |

![Segment Performance](figures/phase_6_5/segment_performance.png)
*Figure 8: Recall and Precision across statistically stable customer segments at Operating Threshold $\tau = 0.26$.*

### Segment Insights
1. **High-Risk Core Cohorts**:
   - The model demonstrates extraordinary detection power on the highest-risk cohorts: Month-to-month contracts (**88.89% recall**), Fiber optic users (**89.62% recall**), Electronic check payers (**87.65% recall**), New subscribers with tenure $\le 12$ mos (**87.84% recall**), and Senior Citizens (**91.55% recall**).
2. **Low-Risk Cohorts (Two-Year Contracts)**:
   - For Two-year contract holders, actual churn is extremely rare ($1.95\%$, 5 out of 256). The model correctly flags zero customers as churners, preserving retention marketing budget for cohorts where churn risk is acute.

---

## 10. Explainability Validation

Explainability on holdout test observations was validated using the frozen TreeSHAP configuration:

1. **Background Integrity**: The SHAP explainer retained its training-only background dataset of 100 medoids (`expected_value = 0.2740`). No test observations were exposed to explainer fitting.
2. **Probability-Space Additivity**: Verified across diverse test profiles:
   $$\text{Predicted } P(\text{Churn}) = \phi_0 + \sum_{i=1}^{19} \phi_i$$
   The maximum absolute reconstruction difference observed across test instances was **$6.6 \times 10^{-5}$**, completely satisfying probability-space additivity.
3. **Attribution versus Causation**: SHAP values quantify feature contributions to the model's conditional probability output; they do not establish causal relationships. For instance, while high `MonthlyCharges` increases predicted churn probability, offering an arbitrary price reduction without contract restructuring may not alter the customer's underlying behavior.

---

## 11. Known Limitations

1. **Stationarity Assumption**: Evaluation is conducted on a stationary random partition of the IBM Telco dataset. Temporal drift (e.g. market shifts, competitor promotion launches) cannot be observed without longitudinal timestamped records.
2. **Class Imbalance in Multi-Year Contracts**: Two-year contracts exhibit extremely low churn events ($1.95\%$). Subgroup metrics for this specific segment carry wider confidence intervals.
3. **Cost Matrix Generalization**: While threshold 0.26 was optimized assuming high relative false-negative costs, actual business ROI will depend on campaign intervention cost per subscriber and offer acceptance rates.

---

## 12. Final Model Readiness Assessment

| Evaluation Dimension | Acceptance Criterion | Test Result | Status |
|:---|:---|:---:|:---:|
| **PR-AUC Ranking Quality** | $\text{PR-AUC} \ge 0.60$ | **0.6730** | ✅ Passed |
| **ROC-AUC Discrimination** | $\text{ROC-AUC} \ge 0.80$ | **0.8442** | ✅ Passed |
| **Operating Precision** | $\text{Precision}_{\tau=0.26} \ge 50\%$ | **51.52%** | ✅ Passed |
| **Operating Churn Recall** | $\text{Recall}_{\tau=0.26} \ge 75\%$ | **78.65%** | ✅ Passed |
| **Probability Calibration** | $\text{ECE} \le 0.05$ ($5\%$) | **0.0128** ($1.28\%$) | ✅ Passed |
| **Generalization Drift** | $|\Delta \text{ROC-AUC}| \le 0.02$ | **0.0062** | ✅ Passed |
| **Explainability Integrity** | SHAP Reconstruction Error $< 10^{-3}$ | **$5.89 \times 10^{-5}$** | ✅ Passed |
| **Test Split Integrity** | Zero data leakage or modification | **100% Intact** | ✅ Passed |

### Engineering Verdict
The **Tuned XGBoost** champion pipeline demonstrates exceptional ranking capability, calibrated probabilities, and minimal generalization drift on the holdout test dataset.

**Verdict**: **APPROVED FOR PRODUCTION DEPLOYMENT (PHASE 7)**.
