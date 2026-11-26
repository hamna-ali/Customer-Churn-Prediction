# EDA Summary — IBM Telco Customer Churn (Phase 2)

Source notebook: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) (fully executed, no errors).
All figures are in [`reports/figures/`](figures/). Every number below comes from that notebook's outputs.

## 1. Dataset overview

| Item | Value |
|---|---|
| File | `data/raw/telco_customer_churn.csv` (SHA-256 matches Phase 1 checksum; unchanged after EDA) |
| Shape | 7,043 rows × 21 columns |
| Memory (deep) | 6.82 MB |
| Identifier | `customerID` (7,043 unique) |
| Target | `Churn` (Yes/No) |
| Numeric (3) | `tenure` (int), `MonthlyCharges` (float), `TotalCharges` (**object in raw file**) |
| Categorical (16) | gender, SeniorCitizen (0/1 int), Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod |

## 2. Data quality issues

| Check | Result |
|---|---|
| NaN values (as parsed) | 0 |
| Blank `TotalCharges` | **11** rows contain `' '` (single space); all have `tenure == 0` (the only 11 tenure-0 customers), all `Churn = No` → structurally missing (not yet billed) |
| Incorrect dtypes | `TotalCharges` stored as `object`; `SeniorCitizen` is a 0/1 integer but semantically categorical |
| Duplicate rows / IDs | 0 / 0 |
| Duplicates ignoring `customerID` | 22 (plausible identical service profiles; not treated as errors) |
| Case/whitespace label inconsistencies | None (only whitespace issue is the 11 blank `TotalCharges`) |
| Redundant labels | `"No internet service"` (1,526 rows, 6 columns) is perfectly aligned with `InternetService == "No"`; `"No phone service"` (682 rows) perfectly aligned with `PhoneService == "No"` |
| Invalid numeric values | None (no negative tenure, no non-positive charges) |
| Consistency | `TotalCharges / (tenure × MonthlyCharges)`: median 1.000, range 0.689–1.573 |
| Outliers (1.5×IQR) | None in any numeric column |

The raw file was never modified; `TotalCharges` was converted to numeric only on an in-memory working copy, with the 11 blanks left as `NaN`.

## 3. Descriptive statistics (numeric)

| Feature | Mean | Median | Std | Min | Q1 | Q3 | Max | Skew |
|---|---|---|---|---|---|---|---|---|
| tenure | 32.37 | 29.00 | 24.56 | 0 | 9 | 55 | 72 | 0.240 |
| MonthlyCharges | 64.76 | 70.35 | 30.09 | 18.25 | 35.50 | 89.85 | 118.75 | −0.221 |
| TotalCharges (n=7,032) | 2283.30 | 1397.48 | 2266.77 | 18.80 | 401.45 | 3794.74 | 8684.80 | 0.962 |

Tenure is bimodal (peaks at new and 72-month customers); MonthlyCharges has a spike near \$20 (no-internet plans); TotalCharges is right-skewed.
Key categorical distributions: Contract — Month-to-month 55.0%, Two year 24.1%, One year 20.9%; InternetService — Fiber 44.0%, DSL 34.4%, None 21.7%; PaymentMethod — Electronic check 33.6%, others ~22% each; SeniorCitizen 16.2%; gender 50.5% male / 49.5% female.

## 4. Class imbalance

- Stayed: 5,174 (73.46%) · Churned: 1,869 (26.54%) · ratio 2.77 : 1 → **moderately imbalanced**.
- An "always No" classifier would score 73.46% accuracy with zero churners detected, so **accuracy alone is misleading**.
- Recommended metrics: recall, precision, F1/F-β, **PR-AUC**, ROC-AUC, confusion matrix, and a cost-based metric. Use stratified splits/CV. No resampling was applied in EDA.

## 5. Correlation analysis

Pearson: `tenure`–`TotalCharges` **0.826**, `MonthlyCharges`–`TotalCharges` **0.651**, `tenure`–`MonthlyCharges` 0.248.
With churn (point-biserial): tenure −0.352, TotalCharges −0.199, MonthlyCharges +0.193, SeniorCitizen +0.151.
`TotalCharges` is largely a function of tenure × MonthlyCharges → multicollinearity risk for linear models.

**Limitations:** Pearson/Spearman are not meaningful for nominal categories (arbitrary integer codes); correlations between one-hot dummies depend on category frequencies; only linear/monotonic patterns are captured. Chi-square / Cramér's V were used for categorical associations (top: Contract 0.410, OnlineSecurity 0.347, TechSupport 0.343, InternetService 0.322, PaymentMethod 0.303; gender 0.009, PhoneService 0.012). These are exploratory only — **not** feature selection.

## 6. Business insights

All findings are observational associations; none establish causation. Many drivers are confounded (e.g. 78.2% of electronic-check payers and 68.7% of fiber customers are on month-to-month contracts).

1. **Contract type is the strongest churn signal.** Month-to-month 42.71% vs one-year 11.27% vs two-year 2.83%; month-to-month customers account for 88.55% of all churners. *Significance:* contract-conversion offers are a natural retention lever. *Causation caveat:* customers already intending to leave may avoid commitments (self-selection).
2. **Churn is concentrated early in the lifecycle.** 0–6 months: 52.94%; 7–12: 35.89%; 49–72: 9.51%. Median tenure 10 months (churned) vs 38 (stayed). *Significance:* onboarding in the first year is critical. *Caveat:* survivorship — long-tenure customers are, by definition, those who did not leave.
3. **The contract effect persists within tenure bands.** In 0–6 months, month-to-month churn is 55.2% vs 10.3% (one year) and 0.0% (two year); in 49–72 months it is 26.0% vs 12.9% vs 3.3%. *Significance:* contract is not merely a proxy for tenure. *Caveat:* other confounders (price, services) remain uncontrolled.
4. **Electronic-check payers churn most.** 45.29% vs 15.98% for automatic payments (bank 16.71%, card 15.24%) and 19.11% for mailed check. *Significance:* promoting auto-pay may be worth testing. *Caveat:* 78.2% of e-check users are month-to-month, so payment method may be a marker of low commitment, not a cause.
5. **Fiber-optic customers churn at more than double the DSL rate.** Fiber 41.89%, DSL 18.96%, no internet 7.40%. *Significance:* possible price/quality/competition issues in the fiber offering warrant investigation. *Caveat:* fiber correlates with higher charges and month-to-month contracts.
6. **Lack of support/security add-ons is associated with high churn.** No TechSupport 41.64% vs 15.17% with it; no OnlineSecurity 41.77% vs 14.61%. Among fiber customers: 49.37% without vs 22.63% with tech support. *Significance:* bundling support is a testable retention offer. *Caveat:* customers who buy add-ons may already be more engaged; an A/B test is needed.
7. **Higher monthly charges are associated with churn, but not monotonically.** Mean \$74.44 (churned) vs \$61.27 (stayed). By quartile: 11.24% (≤\$35.50), 24.58%, **37.51%** (\$70.35–\$89.85), 32.88% (>\$89.85). *Significance:* price sensitivity peaks in the mid-high band. *Caveat:* charges reflect service mix (fiber, streaming).
8. **Paperless billing customers churn more.** 33.57% vs 16.33%. *Significance:* likely a marker of digitally engaged, more switch-prone customers rather than a driver. *Caveat:* strong overlap with e-check and month-to-month.
9. **Senior citizens churn more; gender does not matter.** Seniors 41.68% vs 23.61%; female 26.92% vs male 26.16% (Cramér's V 0.009). *Significance:* senior-tailored support may help; gender-based targeting is unjustified.
10. **Customers without partners/dependents churn more.** No partner 32.96% vs 19.66%; no dependents 31.28% vs 15.45%. *Significance:* household/family plans may increase stickiness. *Caveat:* correlated with age and tenure.
11. **Revenue at stake.** Churned customers represent \$139,130.85 in monthly charges — 30.50% of total monthly charges, above their 26.54% share of customers.

## 7. Recommended preprocessing for Phase 3 (not applied)

1. Convert `TotalCharges` to numeric; handle the 11 tenure-0 blanks (0 is structurally justified, or impute in a training-only pipeline).
2. Drop `customerID` from features.
3. Encode `Churn` → 1/0; treat `SeniorCitizen` as binary categorical.
4. Binary-encode Yes/No and gender; one-hot encode Contract, PaymentMethod, InternetService, etc.
5. Decide on redundant `"No internet service"` / `"No phone service"` levels (collapse to "No" or keep) to avoid perfect collinearity.
6. Address `TotalCharges`–`tenure` multicollinearity for linear models; consider log transform of `TotalCharges`.
7. Scale numeric features for scale-sensitive models — fit on training data only.
8. Stratified train/validation/test split **before** any fitting; wrap transforms in a scikit-learn `Pipeline` to prevent leakage.
9. Handle imbalance via class weights or training-fold-only resampling; evaluate with PR-AUC, recall, F1.

## 8. Generated figures

Univariate: `univariate_tenure.png`, `univariate_monthlycharges.png`, `univariate_totalcharges.png`, `univariate_seniorcitizen.png`, `univariate_gender.png`, `univariate_contract.png`, `univariate_paymentmethod.png`, `univariate_internetservice.png`, `univariate_churn.png`
Bivariate: `bivariate_churn_vs_contract.png`, `bivariate_churn_vs_tenure.png`, `bivariate_churn_rate_by_tenure_group.png`, `bivariate_churn_vs_monthlycharges.png`, `bivariate_churn_vs_totalcharges.png`, `bivariate_churn_vs_paymentmethod.png`, `bivariate_churn_vs_internetservice.png`, `bivariate_churn_vs_techsupport.png`, `bivariate_churn_vs_onlinesecurity.png`, `bivariate_churn_vs_paperlessbilling.png`, `bivariate_cramers_v_summary.png`
Other: `correlation_heatmap.png`, `class_balance_churn.png`, `interaction_tenure_contract_churn.png`
