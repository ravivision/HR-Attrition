# Employee Attrition Prediction - HR Analytics Capstone Project

## Problem Statement

Employee attrition is a significant challenge for organizations, leading to increased recruitment costs, loss of institutional knowledge, and decreased productivity. This project aims to identify the key factors driving employee attrition and build a predictive model that can help HR teams proactively identify employees at risk of leaving.

**Research Question:** What factors contribute most to employee attrition, and can we build a machine learning model to predict which employees are likely to leave?

## Dataset

- **Source:** IBM HR Analytics Employee Attrition & Performance (Kaggle)
- **Size:** 1,470 employees, 35 features
- **Target Variable:** Attrition (Yes/No) — binary classification
- **Class Distribution:** ~84% Stayed, ~16% Left (imbalanced)

## Methodology

### Data Cleaning
- Removed constant-value columns (`EmployeeCount`, `StandardHours`, `Over18`) that provide no predictive power
- Removed identifier column (`EmployeeNumber`)
- Verified no missing values or duplicate records
- Detected and documented outliers using IQR method (retained as genuine data points)

### Exploratory Data Analysis (EDA)
- **Univariate Analysis:** Examined distributions of all numerical and categorical features
- **Bivariate Analysis:** Analyzed relationships between each feature and attrition
- **Correlation Analysis:** Full correlation heatmap, identified multicollinear feature pairs
- **15+ visualizations** generated across all analysis phases

### Feature Engineering
Created 8 new features to capture additional signal:
| Feature | Description |
|---|---|
| `IncomePerYear` | Monthly income normalized by years of experience |
| `YearsAtCompanyRatio` | Proportion of career spent at current company |
| `PromotionStagnation` | Years at company minus years since last promotion |
| `AvgSatisfaction` | Average of environment, job, and relationship satisfaction |
| `JobHopper` | Flag for employees who change companies frequently |
| `AgeGroup` | Binned age into categorical groups |
| `IncomeGroup` | Binned monthly income into Low/Medium/High/Very High |
| `OvertimeFlag` | Binary encoding of overtime status |

### Data Preprocessing
- One-hot encoding for categorical variables (drop_first to avoid multicollinearity)
- StandardScaler for feature normalization
- SMOTE oversampling to address class imbalance (training data only)
- 80/20 stratified train-test split

### Baseline Model
- **Algorithm:** Logistic Regression (C=1.0, solver='lbfgs')
- **Validation:** 5-Fold Stratified Cross-Validation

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

### Baseline Model Performance (Logistic Regression + SMOTE)

| Metric | Value |
|---|---|
| Accuracy | ~0.83 |
| F1 Score (Attrition=Yes) | ~0.52 |
| ROC AUC | ~0.83 |
| Cross-Val Mean F1 | ~0.82 |

> **Note:** Exact values depend on the random seed and SMOTE resampling. Run the notebook for precise metrics.

### Top Predictive Features (by model coefficient magnitude)
1. OverTime (strongest positive predictor of attrition)
2. JobSatisfaction (negative — higher satisfaction reduces attrition)
3. EnvironmentSatisfaction (negative)
4. YearsAtCompany (negative)
5. TotalWorkingYears (negative)
6. MonthlyIncome (negative)
7. NumCompaniesWorked (positive)
8. DistanceFromHome (positive)
9. WorkLifeBalance (negative)
10. JobInvolvement (negative)

## Next Steps

1. **Additional Models:** Random Forest, XGBoost, Gradient Boosting, SVM
2. **Hyperparameter Tuning:** GridSearchCV / RandomizedSearchCV
3. **Feature Selection:** Recursive Feature Elimination (RFE)
4. **Threshold Optimization:** Tune classification threshold for business objectives
5. **Ensemble Methods:** Voting classifier combining best models
6. **Cost-Sensitive Analysis:** Quantify business cost of false negatives vs false positives
7. **SHAP Analysis:** Model-agnostic feature importance explanations

## Project Structure

```
hr_attrition_capstone/
├── HR_Attrition_EDA_Capstone.ipynb    # Main analysis notebook
├── README.md                           # Project documentation (this file)
└── requirements.txt                    # Python dependencies
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook HR_Attrition_EDA_Capstone.ipynb
```

The notebook will automatically download the dataset from Kaggle using `kagglehub`.

## Technologies Used

- **Python 3.9+**
- **pandas** — data manipulation
- **NumPy** — numerical operations
- **Matplotlib & Seaborn** — data visualization
- **scikit-learn** — machine learning models and evaluation
- **imbalanced-learn** — SMOTE for class imbalance
- **kagglehub** — dataset download
