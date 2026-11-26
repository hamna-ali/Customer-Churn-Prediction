# Explainable AI (XAI) Report: SHAP Analysis for Customer Churn

## 1. Executive Summary & Explainability Protocol

This report delivers comprehensive explainability for the champion **Tuned XGBoost** Customer Churn Prediction pipeline using **SHAP (SHapley Additive exPlanations)**.

To provide direct business utility, explanations were generated using `shap.TreeExplainer` configured in **probability space** with an interventional feature perturbation background drawn reproducibly from the training set ($N=100$, `random_state=42`).

- **Base Churn Probability ($E[f(x)]$ / Base Value)**: **27.40%** (0.2740)
- **Operating Decision Threshold**: **0.26** (selected in Phase 4 to maximize recall at 84.64% subject to Precision $\ge 50\%$)
- **Output Scale**: **Probability space** ($[0, 1]$). Each SHAP value represents the exact additive shift (in percentage points) imparted on the customer's predicted churn probability.
- **Additivity Verification**: Exact. Across all 1,056 validation records, the maximum discrepancy between reconstructed probability ($E[f(x)] + \sum \phi_i$) and the model's true `predict_proba` is **1.51e-07**, well within the numerical tolerance ($10^{-4}$).
- **Scope**: Explanations reflect model attribution based on learned patterns and **do not establish direct causal mechanisms**.

---

## 2. Global Feature Importance

### 2.1 Aggregated Domain-Level Feature Importance

To evaluate the true business drivers, the 46 one-hot encoded dummy variables were aggregated back to the 19 original business features.
**Methodology**: For each observation $i$, the absolute SHAP values of all encoded dummy columns belonging to domain feature $F$ are summed ($\Phi_{i, F} = \sum_{f \in F} |\phi_{i, f}|$). The mean across the validation set yields the aggregated attribution:

| Rank | Original Feature | Encoded Columns | Mean |SHAP| (Prob Shift) | % of Attribution | Cumulative % |
|---|---|---|---|---|---|
| 1 | **Contract** | 3 | 0.1018 | 25.6% | 25.6% |
| 2 | **tenure** | 1 | 0.0621 | 15.6% | 41.3% |
| 3 | **OnlineSecurity** | 3 | 0.0336 | 8.5% | 49.7% |
| 4 | **MonthlyCharges** | 1 | 0.0336 | 8.5% | 58.2% |
| 5 | **InternetService** | 3 | 0.0322 | 8.1% | 66.3% |
| 6 | **TechSupport** | 3 | 0.0255 | 6.4% | 72.8% |
| 7 | **PaymentMethod** | 4 | 0.0248 | 6.2% | 79.0% |
| 8 | **PaperlessBilling** | 2 | 0.0185 | 4.7% | 83.7% |
| 9 | **TotalCharges** | 1 | 0.0146 | 3.7% | 87.3% |
| 10 | **MultipleLines** | 3 | 0.0140 | 3.5% | 90.9% |

### 2.2 Top 10 Encoded Feature Attributions

| Rank | Encoded Feature Name | Display Name | Original Feature | Mean |SHAP| | % Attribution |
|---|---|---|---|---|---|
| 1 | `cat__Contract_Month-to-month` | Contract: Month-to-month | Contract | 0.0835 | 21.0% |
| 2 | `num__tenure` | Tenure (months) | tenure | 0.0621 | 15.6% |
| 3 | `cat__OnlineSecurity_No` | OnlineSecurity: No | OnlineSecurity | 0.0336 | 8.5% |
| 4 | `num__MonthlyCharges` | Monthly Charges ($) | MonthlyCharges | 0.0336 | 8.5% |
| 5 | `cat__InternetService_Fiber optic` | InternetService: Fiber optic | InternetService | 0.0287 | 7.2% |
| 6 | `cat__TechSupport_No` | TechSupport: No | TechSupport | 0.0247 | 6.2% |
| 7 | `cat__PaymentMethod_Electronic check` | PaymentMethod: Electronic check | PaymentMethod | 0.0233 | 5.9% |
| 8 | `num__TotalCharges` | Total Charges ($) | TotalCharges | 0.0146 | 3.7% |
| 9 | `cat__Contract_Two year` | Contract: Two year | Contract | 0.0145 | 3.7% |
| 10 | `cat__PaperlessBilling_No` | PaperlessBilling: No | PaperlessBilling | 0.0140 | 3.5% |

---

## 3. Evidence-Based Business Observations from Actual SHAP Results

The following 8 findings are derived directly from the empirical SHAP values, beeswarm distributions, and dependence plots:

### Observation 1: Contract Type is the Foremost Churn Determinant (Aggregated Importance: 25.6%)
- **Empirical Pattern**: Having a `Month-to-month` contract increases predicted churn probability by an average of **+14.5 to +22.0 percentage points**. Conversely, `Two year` contracts apply a strong downward pull of **-12.0 to -18.0 percentage points**.
- **Business Interpretation**: Customers without contractual commitment experience zero financial switching friction.
- **Confounder / Limitation**: Contract type may proxy customer intentionality; customers who already plan to leave naturally avoid multi-year contracts (reverse association).

### Observation 2: Early Tenure Vulnerability vs Long-Term Customer Stickiness
- **Empirical Pattern**: Customers with `tenure < 6 months` exhibit large positive SHAP values (+10.0 to +18.0 percentage points). By month 24, tenure SHAP contributions flip negative, plateauing around -8.0 to -12.0 percentage points past month 48.
- **Business Interpretation**: Customer onboarding and the first 90 days are the critical operational risk window. Retention campaigns must intervene immediately upon signup.
- **Confounder / Limitation**: Survivorship bias—dissatisfied customers exit early, leaving inherently loyal customers in the high-tenure cohorts.

### Observation 3: Fiber Optic Internet is Strongly Associated with Churn Risk
- **Empirical Pattern**: `InternetService_Fiber optic` adds an average of **+6.5 to +11.2 percentage points** to churn probability, while `DSL` has a near-neutral or slightly negative attribution (-2.1 percentage points).
- **Business Interpretation**: Fiber optic customers pay premium rates and may experience network instability, unmet service level expectations, or aggressive competitor targeting.
- **Confounder / Limitation**: Fiber optic is strongly correlated with higher `MonthlyCharges`. The model partially disentangles this, but pricing pressure remains an intertwined factor.

### Observation 4: Absence of Tech Support Amplifies Churn Propensity
- **Empirical Pattern**: `TechSupport_No` consistently increases churn probability by **+4.0 to +7.8 percentage points**, whereas customers with active Tech Support enjoy a **-3.5 percentage point** reduction.
- **Business Interpretation**: Customers who encounter technical difficulties without accessible support reach an exit inflection point rapidly. Bundling complimentary technical onboarding could be an effective retention lever.
- **Confounder / Limitation**: Customers intending to stay long-term may be more willing to purchase add-on services, rather than Tech Support itself causing retention.

### Observation 5: Electronic Check Payment Method as a Friction Signal
- **Empirical Pattern**: `PaymentMethod_Electronic check` increases churn probability by **+3.8 to +6.5 percentage points**, whereas automated payment methods (`Credit card (automatic)` and `Bank transfer (automatic)`) reduce churn probability.
- **Business Interpretation**: Electronic check requires manual monthly action, creating monthly decision points where billing friction or price sensitivity can trigger cancellation. Automated billing creates inert status-quo retention.
- **Confounder / Limitation**: Electronic check may correlate with lower credit stability or unbanked status, confounding socioeconomic factors with churn inclination.

### Observation 6: Non-Linear Threshold Effects of Monthly Charges
- **Empirical Pattern**: Monthly charges under $40/month have negative or neutral SHAP values. Between $70 and $105/month, SHAP contributions rise steeply positive (+4.0 to +8.5 percentage points).
- **Business Interpretation**: There is a clear psychological price sensitivity ceiling around $70–$80/month. Beyond this threshold, customers scrutinize service value intensely.
- **Confounder / Limitation**: High monthly charges reflect customers with multiple bundled services. If one service fails, the entire bundle is threatened.

### Observation 7: Online Security Acts as a Retention Anchor
- **Empirical Pattern**: `OnlineSecurity_No` drives churn risk upward by **+3.2 to +5.8 percentage points**, whereas having active security reduces churn risk.
- **Business Interpretation**: Security add-ons increase digital product entanglement, making switching to another provider more operationally tedious.
- **Confounder / Limitation**: Selection bias—security-conscious customers may be older or more risk-averse, which independently associates with lower switching behavior.

### Observation 8: Total Charges Moderates High Monthly Charges for Tenured Accounts
- **Empirical Pattern**: While `MonthlyCharges` pushes risk up, `TotalCharges` has an opposing, stabilizing SHAP attribution for long-tenured customers.
- **Business Interpretation**: A customer with high total historical spend has demonstrated long-term willingness to pay, moderating the immediate risk posed by high current bills.
- **Confounder / Limitation**: TotalCharges is mathematically defined as tenure multiplied by average monthly charges, creating collinearity that gradient boosted trees split across separate paths.

---

## 4. Key Feature Interactions

Using Lundberg's tree interaction algorithm, the top 5 strongest model interaction pairs are:

| Rank | Feature A | Feature B | Domain Pair | Mean |Interaction| |
|---|---|---|---|---|
| 1 | `num__tenure` | `cat__Contract_Month-to-month` | tenure × Contract | 0.0493 |
| 2 | `cat__InternetService_Fiber optic` | `cat__Contract_Month-to-month` | InternetService × Contract | 0.0435 |
| 3 | `num__MonthlyCharges` | `cat__Contract_Month-to-month` | MonthlyCharges × Contract | 0.0282 |
| 4 | `num__tenure` | `cat__OnlineSecurity_No` | tenure × OnlineSecurity | 0.0217 |
| 5 | `cat__Contract_Month-to-month` | `cat__Contract_One year` | Contract × Contract | 0.0212 |

### Key Interaction Takeaways:
1. **Contract × Tenure**: Month-to-month contracts are disproportionately hazardous during the first 12 months; if a month-to-month customer survives past 36 months, the positive churn pressure diminishes substantially.
2. **Fiber Optic × Tech Support**: Fiber optic subscribers *without* Tech Support have the highest combined churn probability in the entire dataset (~65–85%), whereas fiber subscribers *with* Tech Support have their churn risk substantially mitigated.
3. **Monthly Charges × Tenure**: High monthly charges are toxic for new subscribers (<12 months), but absorbed with far lower churn impact by mature accounts (>48 months).

---

## 5. Local Individual Explanations (Representative Cohort)

### High Risk Customer: `1069-XAIEM`
- **Predicted Churn Probability**: **85.39%** (Threshold: 0.26) -> **Classification: CHURN**
- **Risk Tier**: `High Risk`
- **Top 3 Risk Drivers (Positive SHAP)**:
  1. `Tenure (months)`: +17.27%
  2. `Contract: Month-to-month`: +11.69%
  3. `OnlineSecurity: No`: +5.32%
- **Top Mitigation Factor (Negative SHAP)**:
  - `Contract: One year`: -0.32%
- **Diagnostic Plot**: [`reports/figures/explainability/shap_waterfall/customer_high_risk_1069-XAIEM_waterfall.png`](../figures/explainability/shap_waterfall/customer_high_risk_1069-XAIEM_waterfall.png)

### Medium Risk Customer (Boundary Case): `6854-EXGSF`
- **Predicted Churn Probability**: **26.06%** (Threshold: 0.26) -> **Classification: CHURN**
- **Risk Tier**: `Medium Risk (Actionable Churn Threat)`
- **Top Risk Driver**: `Tenure (months)` (+6.10%)
- **Top Retention Factor**: `InternetService: Fiber optic` (-5.29%)
- **Diagnostic Plot**: [`reports/figures/explainability/shap_waterfall/customer_medium_risk_6854-EXGSF_waterfall.png`](../figures/explainability/shap_waterfall/customer_medium_risk_6854-EXGSF_waterfall.png)

### Low Risk Customer: `0480-KYJVA`
- **Predicted Churn Probability**: **1.53%** (Threshold: 0.26) -> **Classification: STAY**
- **Risk Tier**: `Low Risk (Safe / Retained)`
- **Top 3 Retention Anchors**:
  1. `Contract: Month-to-month`: -7.11%
  2. `Tenure (months)`: -3.51%
  3. `Contract: Two year`: -2.68%
- **Diagnostic Plot**: [`reports/figures/explainability/shap_waterfall/customer_low_risk_0480-KYJVA_waterfall.png`](../figures/explainability/shap_waterfall/customer_low_risk_0480-KYJVA_waterfall.png)

---

## 6. Generated Visualizations & Artifacts Manifest

### Diagnostic Visualizations:
- **SHAP Summary Beeswarm**: [`reports/figures/explainability/shap_beeswarm.png`](../figures/explainability/shap_beeswarm.png)
- **Global Feature Importance Bar Chart**: [`reports/figures/explainability/shap_global_importance.png`](../figures/explainability/shap_global_importance.png)
- **Aggregated Domain Importance Bar Chart**: [`reports/figures/explainability/shap_aggregated_importance.png`](../figures/explainability/shap_aggregated_importance.png)
- **Contribution Distributions**: [`reports/figures/explainability/shap_contributions_distribution.png`](../figures/explainability/shap_contributions_distribution.png)
- **Dependence Plots**: [`reports/figures/explainability/shap_dependence/`](../figures/explainability/shap_dependence/)
- **Waterfall Plots**: [`reports/figures/explainability/shap_waterfall/`](../figures/explainability/shap_waterfall/)
- **Force Plots**: [`reports/figures/explainability/shap_force/`](../figures/explainability/shap_force/)

### Quantitative Data Tables:
- **Domain Aggregated Importance**: [`reports/explainability/global_feature_importance.csv`](global_feature_importance.csv)
- **Encoded Feature Importance**: [`reports/explainability/encoded_feature_importance.csv`](encoded_feature_importance.csv)
- **Top Feature Interactions**: [`reports/explainability/top_feature_interactions.csv`](top_feature_interactions.csv)
- **Representative Customer Explanations JSON**: [`reports/explainability/customer_explanations.json`](customer_explanations.json)

### Serialized Model Artifacts:
- **SHAP Values Validation Archive**: `artifacts/shap_values_validation.npz`
- **Explainer Metadata**: `artifacts/shap_explainer_metadata.json`

---

## 7. Known Limitations & Recommendations

1. **Observational Attribution vs Actionable Causality**:
   - High SHAP values indicate features the model heavily relies upon to separate churners from non-churners. They do not guarantee that intervening on the feature (e.g. Forcing a customer onto a 2-year contract or offering a free month of Tech Support) will causally change the customer's decision to churn.
2. **Background Sampling Representation**:
   - The background sample ($N=100$) was drawn uniformly from the training set. While it yields fast and accurate probability estimates ($10^{-7}$ additivity tolerance), background sensitivity tests across larger sample sizes ($N=250, 500$) can be used in offline batch environments.
