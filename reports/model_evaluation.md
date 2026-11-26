# Selected Model Evaluation & Threshold Optimization (Tuned XGBoost)

## 1. Selected Model Justification

The **Tuned XGBoost** pipeline was selected as the champion model for the Customer Churn Prediction System.

### Key Justification Factors:
1. **Top-Tier PR-AUC**: Achieved **0.6459** on the validation partition and **0.6715 (±0.0207)** across 5-fold cross-validation.
2. **Discrimination Power**: Validation ROC-AUC of **0.8504**, confirming excellent separation between churners and retained customers.
3. **Cross-Validation Stability**: Small standard deviation (0.0207) confirms consistent performance without fold variance.
4. **Production Pipeline Integrity**: Complete pipeline serialisation encapsulates median/mode imputation, standard scaling, and one-hot encoding, accepting raw data at inference.

## 2. Validation Metrics at Default Threshold (0.50)

| Metric | Value |
|---|---|
| PR-AUC / Average Precision | **0.6459** |
| ROC-AUC | **0.8504** |
| Accuracy | **0.8002** |
| Precision | **0.6507** |
| Recall | **0.5321** |
| F1-Score | **0.5855** |
| Confusion Matrix (TN, FP, FN, TP) | TN=696, FP=80, FN=131, TP=149 |

## 3. Decision Threshold Optimization

Because customer churn has asymmetric business costs (the cost of losing a customer typically exceeds the cost of a retention intervention), the default threshold of 0.50 is suboptimal.

### Threshold Comparison Analysis:

| Operating Point | Threshold | Precision | Recall | F1-Score | True Positives | False Positives |
|---|---|---|---|---|---|---|
| **Default** | 0.50 | 65.07% | 53.21% | 0.5855 | 149.0 / 280 | 80.0 |
| **Max F1** | 0.32 | 55.50% | 79.29% | 0.6529 | 222.0 / 280 | 178.0 |
| **Constrained Recall (Precision ≥ 50%)** | 0.26 | 51.19% | 84.64% | 0.6380 | 237.0 / 280 | 226.0 |

### Provisional Recommendation:
> **Recommended Threshold: 0.26**
> Threshold 0.26 satisfies precision >= 0.50 while maximizing churn recall at 84.64% (compared to 53.21% at default 0.50 threshold).

## 4. Visual Diagnostics
- Threshold optimization trade-off curves: [`reports/figures/model_development/threshold_optimization.png`](figures/model_development/threshold_optimization.png)
- Precision-Recall curve: [`reports/figures/model_development/precision_recall_curves.png`](figures/model_development/precision_recall_curves.png)
- Confusion matrix: [`reports/figures/model_development/confusion_matrices.png`](figures/model_development/confusion_matrices.png)

## 5. Artifact Manifest & Tracking
- **Serialized Model Pipeline**: `artifacts/best_model.joblib` (46 encoded features)
- **Metadata Specification**: `artifacts/best_model_metadata.json`
- **MLflow Experiment Run ID**: `53c380e2e0fe4f2cb85b6d2d78e6c02b`

## 6. Known Limitations & Phase 5 Considerations
1. **Linear vs Non-linear tradeoffs**: While tree ensembles yield top PR-AUC, explainability requires SHAP tree explainers.
2. **Intervention Economics**: Final deployment threshold should be calibrated with customer lifetime value (LTV) and intervention discount costs in Phase 6.