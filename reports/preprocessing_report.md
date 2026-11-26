# Preprocessing & Feature Engineering Report (Phase 3)

End-to-end data preparation for the Customer Churn Prediction project.
This report records the data cleaning steps, dataset split verification, preprocessor architecture,
feature engineering considerations, artifact manifest, and recommendations for Phase 4 (model development).

---

## 1. Raw Dataset & Schema Verification

| Metric / Attribute | Value |
|---|---|
| Raw data file | `data/raw/telco_customer_churn.csv` |
| File SHA-256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` (verified unmutated) |
| Total records | 7,043 rows |
| Total columns | 21 columns |
| Identifier | `customerID` (7,043 unique; removed from predictive features $X$) |
| Target column | `Churn` ("No" $\to 0$, "Yes" $\to 1$) |
| Overall churn rate | **26.54%** (1,869 churners, 5,174 non-churners) |

---

## 2. Data Cleaning Transformations

All cleaning operations are stateless, row-wise transformations implemented in [`src/churn/data/prepare_data.py`](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/src/churn/data/prepare_data.py). They are calculated without reference to cross-record aggregates, preventing any risk of data leakage.

1. **`TotalCharges` Conversion & Structural Missing Imputation**:
   - Stripped leading and trailing whitespace.
   - Identified exactly **11 rows** containing blank whitespace strings (`' '`).
   - Verified that all 11 records correspond strictly to customers with `tenure == 0` (newly acquired accounts not yet billed).
   - Replaced these 11 values with `0.0`.
   - Any unparseable non-numeric value or missing value with `tenure > 0` raises a `DataQualityError`.
2. **`SeniorCitizen` Representation**:
   - Converted integer values (`0`, `1`) to explicit categorical strings (`"No"`, `"Yes"`).
3. **Target Variable (`Churn`)**:
   - Mapped `"No"` to `0` and `"Yes"` to `1` as standard binary integer format.
4. **Categorical Category Preservation**:
   - Preserved `"No internet service"` and `"No phone service"` as distinct category levels initially, avoiding loss of nuance prior to model evaluation.
5. **Customer ID Segregation**:
   - Removed `customerID` from model features ($X$) while persisting parallel ID arrays (`ids_train.csv`, `ids_validation.csv`, `ids_test.csv`) for full auditable prediction tracing.

---

## 3. Feature Separation

Features are divided into **3 numerical** and **16 categorical** columns (19 predictive features total):

- **Numerical Features (3)**:
  - `tenure`
  - `MonthlyCharges`
  - `TotalCharges`
- **Categorical Features (16)**:
  - `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.

---

## 4. Stratified Dataset Splitting

Data was partitioned using a two-stage stratified split (`random_state=42`, stratifying on `y` at each stage):
- **70% Training**
- **15% Validation**
- **15% Testing**

### Split Dimensions and Target Distribution

| Split | Rows | Features ($X$) | Churn = 1 | Churn = 0 | Churn Rate (%) |
|---|---|---|---|---|---|
| **Train** | 4,930 | 19 | 1,308 | 3,622 | **26.53%** |
| **Validation** | 1,056 | 19 | 280 | 776 | **26.52%** |
| **Test** | 1,057 | 19 | 281 | 776 | **26.58%** |
| **Total** | 7,043 | 19 | 1,869 | 5,174 | **26.54%** |

- **Disjoint Check**: Customer ID sets between train, validation, and test exhibit zero intersection ($\text{IDs}_{\text{train}} \cap \text{IDs}_{\text{val}} = \emptyset$, $\text{IDs}_{\text{train}} \cap \text{IDs}_{\text{test}} = \emptyset$, $\text{IDs}_{\text{val}} \cap \text{IDs}_{\text{test}} = \emptyset$).
- **Stratification Integrity**: Max churn rate deviation across splits is $\le 0.04\%$.

---

## 5. Preprocessing Pipeline Architecture

Implemented via `scikit-learn` `ColumnTransformer` and `Pipeline` in [`src/churn/features/preprocessing.py`](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/src/churn/features/preprocessing.py):

```mermaid
flowchart LR
    A["Raw Customer Record"] --> B["Separate X, y, ID"]
    B --> C["Numerical Branch (3 features)"]
    B --> D["Categorical Branch (16 features)"]
    C --> E["SimpleImputer(strategy='median')"]
    E --> F["StandardScaler()"]
    D --> G["SimpleImputer(strategy='most_frequent')"]
    G --> H["OneHotEncoder(handle_unknown='ignore')"]
    F --> I["ColumnTransformer (46 Encoded Features)"]
    H --> I
```

### Preprocessing Invariants:
- **Strict Leakage Prevention**: The transformer is fit exclusively on `X_train`. Validation and test partitions are transformed using the frozen training statistics.
- **Robust Inference**: Unseen categories during inference are safely mapped to all-zeros via `handle_unknown="ignore"`. Missing values during inference are handled by the fitted median and most-frequent imputers.
- **Total Output Features**: **46 encoded numeric features** (3 scaled numerical + 43 one-hot columns).

---

## 6. Feature Engineering Diagnostics (Training Set Only)

Diagnostics were evaluated strictly on the 4,930 training records:

1. **`TotalCharges` vs `tenure` & `MonthlyCharges` Relationship**:
   - Pearson correlation between `tenure` and `TotalCharges`: **0.8305**
   - Pearson correlation between `MonthlyCharges` and `TotalCharges`: **0.6543**
   - Pearson correlation between $(\text{tenure} \times \text{MonthlyCharges})$ and `TotalCharges`: **0.9996**
   - Median ratio of $\frac{\text{TotalCharges}}{\text{tenure} \times \text{MonthlyCharges}}$: **1.0000**
   - *Observation*: `TotalCharges` is practically a deterministic function of cumulative monthly charges. Linear models will experience strong multicollinearity if both `TotalCharges` and `tenure` are included without regularisation.
2. **Skewness & Log Transformation of `TotalCharges`**:
   - Raw `TotalCharges` skewness: **+0.9504** (right-skewed)
   - Log1p `TotalCharges` skewness: **-0.8026** (left-shifted)
   - Point-biserial correlation with Churn: raw $r = -0.1902$, log1p $r = -0.2267$
   - *Observation*: Log transformation provides marginal correlation gain and shifts skewness rather than normalizing it. Recommendation: test as a model experiment in Phase 4 rather than applying globally.
3. **Non-linear Tenure Dynamics**:
   - Churn rate by tenure group:
     - 0–6 months: **52.23%**
     - 7–12 months: **38.46%**
     - 13–24 months: **27.30%**
     - 25–48 months: **19.95%**
     - 49–72 months: **10.14%**
   - *Observation*: Churn hazard drops steeply after the initial 6–12 month window. Non-linear models (tree ensembles) will naturally exploit split thresholds on continuous `tenure`, while linear models may benefit from piecewise tenure features or interaction terms.

---

## 7. Artifact Manifest

### Processed Datasets (`data/processed/`)
- `X_train.csv` (4,930 rows × 19 features)
- `X_validation.csv` (1,056 rows × 19 features)
- `X_test.csv` (1,057 rows × 19 features)
- `y_train.csv`, `y_validation.csv`, `y_test.csv` (target labels)
- `ids_train.csv`, `ids_validation.csv`, `ids_test.csv` (customer identifiers)
- `X_train_transformed.npz`, `X_validation_transformed.npz`, `X_test_transformed.npz` (transformed sparse matrices: 46 columns)

### Model & Configuration Artifacts (`artifacts/`)
- `preprocessor.joblib`: Serialised fitted scikit-learn pipeline
- `feature_names.json`: Full catalogue of input and 46 output feature names
- `split_metadata.json`: Complete execution metadata, checksums, and diagnostics

---

## 8. Test Execution Summary

Ran `pytest -v`: **29 passed in 5.46s** (100% pass rate).
- `tests/test_smoke.py`: 3 tests (imports, configuration loading, raw schema)
- `tests/test_data_split.py`: 8 tests (dimensions, stratification, customer overlap, index disjointness, determinism, validation failure triggers, summary consistency)
- `tests/test_preprocessing.py`: 18 tests (whitespace stripping, structural zero-imputation, error triggers, raw immutability, target encoding, categorical conversions, ID exclusions, train-only fitting, non-refitting on transform, unknown category robustness, inference imputation, numerical output validity, joblib persistence roundtrip)

---

## 9. Known Limitations
1. **Multicollinearity**: High correlation between `tenure` and `TotalCharges` ($r=0.83$) will affect unpenalized linear models.
2. **Redundant Categories**: `"No internet service"` across 6 service columns produces redundant one-hot indicators.
3. **Imbalance**: Churn rate is 26.54%. Models will require class weighting, threshold tuning, or PR-AUC optimization.

---

## 10. Recommendations for Phase 4 (Model Development)
1. Use `X_train_transformed.npz` directly or bundle `preprocessor.joblib` inside an end-to-end `imblearn` / `sklearn` pipeline.
2. Primary evaluation metrics: **PR-AUC**, **ROC-AUC**, and **F1-score / Recall at fixed precision** (given class imbalance).
3. Benchmark models: Logistic Regression (L1/L2 regularised), Random Forest, LightGBM, and XGBoost.
4. Experiment with tree models handling continuous features natively before deciding whether to drop `TotalCharges`.
