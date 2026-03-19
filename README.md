# Employee Attrition Prediction - HR Analytics Capstone Project

## Problem Statement

Employee attrition is a significant challenge for organizations, leading to increased recruitment costs, loss of institutional knowledge, and decreased productivity. This project aims to identify the key factors driving employee attrition and build a predictive model that can help HR teams proactively identify employees at risk of leaving.

**Research Question:** What factors contribute most to employee attrition, and can we build a machine learning model to predict which employees are likely to leave?

## Dataset

- **Source:** [IBM HR Analytics Employee Attrition & Performance](Kaggle)
- **Size:** 1,470 employees, 35 features
- **Target Variable:** Attrition (Yes/No) — binary classification
- **Class Distribution:** 83.9% Stayed, 16.1% Left (imbalanced)

## Methodology

### 1. Data Cleaning
- Removed 3 constant-value columns (`EmployeeCount`, `StandardHours`, `Over18`) — zero variance, no predictive power
- Removed identifier column (`EmployeeNumber`) — unique per row, not a feature
- Verified **zero missing values** and **zero duplicate records**
- Detected outliers via IQR method across all numerical features — retained as genuine data points (e.g., senior executives with high income)

### 2. Exploratory Data Analysis (EDA)
- **Univariate Analysis:** Histograms with mean/median markers for all numerical features; count plots for categoricals
- **Bivariate Analysis:** Boxplots, stacked bar charts, overlapping KDE histograms, and scatter plots comparing each feature against attrition
- **Correlation Analysis:** Full Pearson correlation heatmap; ranked feature-target correlations; identified multicollinear pairs (|r| > 0.7)
- **13 publication-quality visualizations** saved as PNG files

### 3. Feature Engineering
Created 8 domain-driven features to capture latent attrition signals:

| Feature | Description | Rationale |
|---|---|---|
| `IncomePerYear` | Monthly income / (total working years + 1) | Flags underpaid employees relative to experience |
| `YearsAtCompanyRatio` | Years at company / (total working years + 1) | Proxy for company loyalty |
| `PromotionStagnation` | Years at company - years since last promotion | Captures career stagnation |
| `AvgSatisfaction` | Mean of environment, job, and relationship satisfaction | Composite engagement score |
| `JobHopper` | Binary: >0.3 companies per year of experience | Identifies frequent job changers |
| `AgeGroup` | Binned age (18-25, 26-35, 36-45, 46-55, 56-65) | For group-level analysis |
| `IncomeGroup` | Binned income (Low / Medium / High / Very High) | For group-level analysis |
| `OvertimeFlag` | Binary encoding of OverTime (Yes=1, No=0) | Numeric version for modeling |

### 4. Data Preprocessing
- One-hot encoding for categorical variables (`drop_first=True` to avoid the dummy-variable trap)
- StandardScaler normalization — fit on training data only to prevent data leakage
- SMOTE oversampling to balance classes (applied to training set only; test set untouched)
- 80/20 stratified train-test split (preserves original class ratio in both sets)

### 5. Baseline Model
- **Algorithm:** Logistic Regression (C=1.0, solver='lbfgs', max_iter=1000)
- **Validation:** 5-Fold Stratified Cross-Validation with F1 scoring

## Results

### Key EDA Findings

1. **Overtime** is the strongest predictor — employees working overtime have ~30% attrition rate vs ~10% for those who don't
2. **Monthly Income** — lower-income employees are significantly more likely to leave
3. **Age** — youngest employees (18-25) show the highest attrition rates
4. **Job Role** — Sales Representatives and Laboratory Technicians have the highest attrition
5. **Marital Status** — single employees leave more frequently
6. **Tenure** — employees with < 5 years at the company have elevated attrition
7. **Job Level** — entry-level (Level 1) employees show the highest attrition
8. **Distance from Home** — employees living farther from the office are slightly more likely to leave
9. **Multicollinearity** — TotalWorkingYears & JobLevel, YearsAtCompany & YearsWithCurrManager are highly correlated pairs

### Baseline Model Performance (Logistic Regression + SMOTE)

| Metric | Value |
|---|---|
| Accuracy | 0.7755 |
| F1 Score (Left class) | 0.4677 |
| ROC AUC | 0.7902 |
| Precision (Left) | 0.38 |
| Recall (Left) | 0.62 |

**Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Stayed | 0.92 | 0.81 | 0.86 | 247 |
| Left | 0.38 | 0.62 | 0.47 | 47 |
| **Weighted Avg** | **0.83** | **0.78** | **0.80** | **294** |

The model achieves reasonable recall (62%) for identifying employees who will leave, meaning it catches roughly 6 out of 10 at-risk employees. However, precision is low (38%), indicating many false alarms — a trade-off that may be acceptable if the cost of losing an employee exceeds the cost of a retention intervention.

### Top Predictive Features (by logistic regression coefficient magnitude)

| Rank | Feature | Coefficient | Effect |
|---|---|---|---|
| 1 | BusinessTravel_Travel_Frequently | +0.8414 | Increases attrition |
| 2 | JobRole_Laboratory Technician | +0.8088 | Increases attrition |
| 3 | EducationField_Life Sciences | -0.7171 | Decreases attrition |
| 4 | BusinessTravel_Travel_Rarely | +0.6146 | Increases attrition |
| 5 | EducationField_Other | -0.6100 | Decreases attrition |
| 6 | EducationField_Medical | -0.5843 | Decreases attrition |
| 7 | JobRole_Research Director | -0.5756 | Decreases attrition |
| 8 | Department_Sales | +0.5744 | Increases attrition |
| 9 | Department_R&D | +0.5714 | Increases attrition |
| 10 | JobHopper (engineered) | +0.5688 | Increases attrition |

**Key insight:** Business travel frequency and specific job roles dominate the model's predictions, with the engineered `JobHopper` feature ranking in the top 10 — validating the feature engineering approach.

## Next Steps

1. **Advanced Models:** Random Forest, XGBoost, Gradient Boosting for non-linear pattern capture
2. **Hyperparameter Tuning:** GridSearchCV / RandomizedSearchCV to optimize model parameters
3. **Feature Selection:** Recursive Feature Elimination (RFE) to reduce dimensionality
4. **Threshold Optimization:** Tune the classification threshold to balance precision vs recall for business needs
5. **Ensemble Methods:** Voting/stacking classifier combining the best individual models
6. **Cost-Sensitive Analysis:** Quantify the business cost of false negatives (missed attrition) vs false positives (unnecessary interventions)
7. **SHAP Analysis:** Model-agnostic feature importance for interpretable explanations

## Project Structure

```
hr_attrition_capstone/
├── HR_Attrition_EDA_Capstone.ipynb     # Main analysis notebook (50 cells)
├── README.md                            # Project documentation (this file)
├── requirements.txt                     # Python dependencies
├── 01_attrition_distribution.png        # Target variable bar + pie chart
├── 02_numerical_distributions.png       # Histograms for all numerical features
├── 03_categorical_distributions.png     # Count plots for categorical features
├── 04_outlier_boxplots.png              # Boxplots for outlier detection
├── 05_numerical_vs_attrition.png        # Numerical features split by attrition
├── 06_categorical_vs_attrition.png      # Stacked attrition rate by category
├── 07_key_distributions_by_attrition.png # KDE overlays for Age, Income, Tenure
├── 08_scatter_plots.png                 # Age/Experience vs Income scatter
├── 09_correlation_heatmap.png           # Full Pearson correlation matrix
├── 10_attrition_correlations.png        # Feature-target correlation ranking
├── 11_engineered_features.png           # Engineered features vs attrition
├── 12_model_evaluation.png              # Confusion matrix, ROC, PR curves
└── 13_feature_importance.png            # Top 20 logistic regression coefficients
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook HR_Attrition_EDA_Capstone.ipynb
```

The notebook automatically downloads the dataset from Kaggle using `kagglehub`. Ensure you have a Kaggle account configured (or the dataset will be fetched from the local cache if previously downloaded).

**Python version note:** Requires Python 3.9. Use `pandas<2.1` and `numpy<2.0` for compatibility.

## Technologies Used

- **Python 3.9**
- **pandas 2.0.3** — data manipulation and analysis
- **NumPy 1.26.4** — numerical computing
- **Matplotlib 3.9.4 & Seaborn 0.13.2** — statistical data visualization
- **scikit-learn 1.6.1** — machine learning pipeline (train/test split, scaling, logistic regression, evaluation metrics)
- **imbalanced-learn** — SMOTE for synthetic minority oversampling
- **kagglehub** — automated dataset download from Kaggle
