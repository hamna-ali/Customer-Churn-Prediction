# Dataset Documentation — IBM Telco Customer Churn

> All statistics below were **computed from the downloaded file** with pandas (`pd.read_csv`, default settings) on 2026-11-14. None are estimated. Re-run `scripts/download_data.py` and check the SHA-256 to confirm you have the same file.

## 1. Data Source

| Item | Value |
|---|---|
| Name | IBM Telco Customer Churn (sample dataset) |
| Publisher | IBM (sample data for Watson Analytics / Cognos) |
| Download URL | `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv` |
| Local path | `data/raw/telco_customer_churn.csv` (git-ignored) |
| SHA-256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |
| Shape | 7,043 rows × 21 columns |
| Granularity | One row per customer (`customerID` is unique, 0 duplicates) |
| Licence / nature | Public sample dataset for a fictional telecom company. Not real customer data. |

**Assumption:** this is a single snapshot. There is no date or time column, so time-based splits and temporal leakage checks can't be applied.

## 2. Target Variable

| Column | Type | Values | Meaning |
|---|---|---|---|
| `Churn` | string | `Yes` / `No` | Whether the customer left in the last month |

Class distribution (measured):

| Class | Count | Share |
|---|---|---|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The classes are **moderately imbalanced** (about 2.8 : 1). Plan: use stratified splits and report PR-AUC, recall and F1 rather than accuracy alone. `Churn` will be encoded as 1 = Yes, 0 = No.

## 3. Features

### Identifier
| Column | Raw dtype | Notes |
|---|---|---|
| `customerID` | object | Unique key. **Must be excluded from model features.** |

### Demographics
| Column | Raw dtype | Values |
|---|---|---|
| `gender` | object | Female, Male |
| `SeniorCitizen` | int64 | 0, 1 (already numeric; every other binary column is Yes/No text) |
| `Partner` | object | No, Yes |
| `Dependents` | object | No, Yes |

### Account Information
| Column | Raw dtype | Values / Range |
|---|---|---|
| `tenure` | int64 | Months with the company: min 0, median 29, mean 32.37, max 72 |
| `Contract` | object | Month-to-month, One year, Two year |
| `PaperlessBilling` | object | No, Yes |
| `PaymentMethod` | object | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check |
| `MonthlyCharges` | float64 | Min 18.25, median 70.35, mean 64.76, max 118.75 |
| `TotalCharges` | **object** | Numeric in meaning but stored as text. See the quality issues below. |

### Services
| Column | Raw dtype | Values |
|---|---|---|
| `PhoneService` | object | No, Yes |
| `MultipleLines` | object | No, No phone service, Yes |
| `InternetService` | object | DSL, Fiber optic, No |
| `OnlineSecurity` | object | No, No internet service, Yes |
| `OnlineBackup` | object | No, No internet service, Yes |
| `DeviceProtection` | object | No, No internet service, Yes |
| `TechSupport` | object | No, No internet service, Yes |
| `StreamingTV` | object | No, No internet service, Yes |
| `StreamingMovies` | object | No, No internet service, Yes |

**Summary of raw dtypes:** 18 object, 2 int64 (`SeniorCitizen`, `tenure`), 1 float64 (`MonthlyCharges`).

## 4. Data Quality Issues (verified)

| # | Issue | Evidence | Planned handling (Phase 3) |
|---|---|---|---|
| 1 | `TotalCharges` is stored as text | dtype `object` | Convert with `pd.to_numeric(errors="coerce")` |
| 2 | Blank `TotalCharges` values | 11 rows contain whitespace-only strings. pandas does **not** read them as NaN, so `isna()` reports 0 nulls in the whole file. | All 11 rows have `tenure == 0` (new customers who haven't been billed yet), so set them to 0. Decision to be confirmed in EDA. |
| 3 | `tenure == 0` customers | 11 rows, exactly the same rows as issue 2 | Keep; document as new customers |
| 4 | Redundant categories | "No phone service" / "No internet service" duplicate the information in `PhoneService` / `InternetService` | Evaluate collapsing them to "No" vs. keeping them, to avoid duplicated information |
| 5 | Inconsistent binary encoding | `SeniorCitizen` is 0/1 while the other binary columns are Yes/No | Standardise in the preprocessing pipeline |
| 6 | Class imbalance | 26.54% positive | Stratified CV, class weights, threshold tuning |
| 7 | Possible leakage / collinearity | `TotalCharges` ≈ `tenure × MonthlyCharges` (expected by definition; not yet measured) | Check the correlation in EDA |

**Checked and not present:** NaN values (0), duplicate rows (0), duplicate `customerID` (0).

## 5. Reproducing These Numbers

```powershell
python scripts/download_data.py
python -c "import pandas as pd; df=pd.read_csv('data/raw/telco_customer_churn.csv'); print(df.shape, df.Churn.value_counts(), (df.TotalCharges.str.strip()=='').sum())"
```
