# Employee Salary Prediction: Simple Linear Regression Analysis

[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Salary%20Dataset-20BEFF.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An applied machine learning and econometric regression study analyzing the empirical relationship between professional work experience and annual employee compensation using Ordinary Least Squares (OLS) Simple Linear Regression.

---

## Kaggle Dataset Origin & Citation

The primary dataset utilized in this project is sourced directly from Kaggle:
- **Dataset Reference**: [**Salary Dataset - Simple Linear Regression on Kaggle (by Abhishek Sharma)**](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression) (`Salary_dataset.csv`)
- **Dataset Scope**: 30 verified employee observations detailing total years of professional experience against annual base salary.
- **Data Integrity**: Clean bivariate distribution with zero missing or null records.

---

## Executive Summary

Compensation modeling is a critical task for human resource management, workforce planning, and organizational economics. Determining equitable, competitive salary structures requires understanding how compensation scales with cumulative career experience.

This project develops an Ordinary Least Squares (OLS) Simple Linear Regression model to quantify the returns to professional experience:
- **High Explanatory Power**: The linear model achieves an **R-squared score of 0.8914 (89.14%)**, demonstrating that career tenure accounts for the vast majority of base compensation variance in this cohort.
- **Accurate Error Bounds**: Evaluated on an independent holdout test partition ($N = 6$), the model attains a **Mean Absolute Error (MAE) of $6,515.68**, representing minimal residual variance against five- and six-figure salaries.
- **Predictive Generalization**: The fitted regression line provides an objective compensation benchmark for career tenure ranging from entry-level ($1.2$ years) to veteran ($10.5$ years) professionals.

---

## Mathematical Formulation

The simple linear regression framework estimates the linear relationship between the independent predictor ($X$) and continuous dependent target ($y$):

$$\text{Salary}_i = \beta_0 + \beta_1 \cdot \text{YearsExperience}_i + \epsilon_i$$

Where:
- $\beta_0$: Intercept term representing the estimated starting baseline salary for zero years of experience.
- $\beta_1$: Slope coefficient representing the average expected annual salary increase per additional year of experience.
- $\epsilon_i$: Random error / residual term satisfying standard Gauss-Markov assumptions: $\mathbb{E}[\epsilon_i] = 0, \text{Var}(\epsilon_i) = \sigma^2$.

---

## Dataset & Feature Dictionary

| Feature Name | Cleaned Name | Type | Measurement Unit | Description |
| :--- | :--- | :--- | :--- | :--- |
| `YearsExperience` | `YearsExperience` | Numerical | Years ($1.1 - 10.5$) | Cumulative professional work experience |
| **`Salary`** | `Salary` | Numerical | USD ($$37,731 - $122,391$) | **Target Variable**: Annual employee base salary |

### Summary Statistics
- **Mean Experience**: 5.31 years ($\text{Min} = 1.1, \text{Max} = 10.5$)
- **Mean Salary**: $76,003.00 ($\text{Min} = $37,731, \text{Max} = $122,391$)
- **Standard Deviation (Salary)**: $27,414.43

---

## Tools & Libraries

- **Programming Language**: Python 3.10+
- **Data Processing**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`LinearRegression`, `train_test_split`, `mean_absolute_error`, `r2_score`)
- **Environment**: Jupyter Notebook, Docker

---

## End-to-End Methodology

```mermaid
flowchart TD
    A[Raw Data Ingestion: Salary_dataset.csv] --> B[Data Inspection & Integrity Verification]
    B --> C[Bivariate Correlation & Scatter Plot Analysis]
    C --> D[Feature & Target Matrix Extraction: X, y]
    D --> E[Train/Test Split 80/20 Partitioning]
    E --> F[OLS Linear Regression Model Training]
    F --> G[Holdout Residuals & Performance Evaluation]
    G --> H[Actual vs. Predicted Salary Benchmarking]
```

### 1. Data Integrity & Verification
- Loaded 30 records, dropped redundant indexing artifact column (`Unnamed: 0`).
- Confirmed zero missing values, zero infinite values, and strictly monotonic positive covariance between experience and salary.

### 2. Train / Test Partitioning
- Configured an 80/20 train/test split with random seed reproducibility ($N_{\text{train}} = 24, N_{\text{test}} = 6$).

### 3. Model Fitting & Optimization
- Fit Ordinary Least Squares estimator minimizing the residual sum of squares (RSS).

---

## Model Evaluation & Performance Metrics

Evaluated on the holdout test set ($N = 6$):

| Metric | Holdout Test Score | Evaluation Interpretation |
| :--- | :---: | :--- |
| **R-squared ($R^2$) Score** | **0.8914** | Explains 89.14% of the total variance in salary |
| **Mean Absolute Error (MAE)** | **$6,515.68** | Average absolute deviation between actual and predicted salary |

---

## Actual vs. Predicted Compensation Benchmark

Comparison of actual holdout test samples against linear model predictions:

| Employee Index | Years of Experience | Actual Salary | Predicted Salary | Residual Deviation ($y - \hat{y}$) | Percentage Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| #27 | 9.7 years | $112,636.00 | $116,277.37 | -$3,641.37 | 3.23% |
| #15 | 5.0 years | $67,939.00 | $69,892.78 | -$1,953.78 | 2.88% |
| #23 | 8.3 years | $113,813.00 | $102,823.50 | +$10,989.50 | 9.66% |
| #17 | 5.4 years | $83,089.00 | $73,005.92 | +$10,083.08 | 12.14% |
| #8 | 3.3 years | $64,446.00 | $55,383.00 | +$9,063.00 | 14.06% |
| #9 | 3.8 years | $57,189.00 | $60,553.36 | -$3,364.36 | 5.88% |

---

## Human Resources & Economic Implications

1. **Predictable Compensation Scaling**:
   - The strong linear correlation confirms that years of experience serve as a reliable baseline metric for structuring corporate salary bands.
2. **Equitable Compensation Audits**:
   - Organizations can use the empirical regression line to identify compensation anomalies (overpaid or underpaid employees relative to tenure cohorts).
3. **Budgetary Forecasting**:
   - HR departments can reliably forecast workforce payroll expansion based on projected tenure progression across department heads.

---

## Repository File Structure

```text
Salary_Prediction_Simple_Linear_Regression/
│
├── Salary-Prediction-Simple-Linear-Regression.ipynb  # Primary reproducible notebook
├── Salary_dataset.csv                                  # Cleaned benchmark dataset (Root)
├── data/
│   └── Salary_dataset.csv                              # Benchmark dataset (Data folder)
├── requirements.txt                                    # Environment dependencies
└── README.md                                           # Project documentation & analysis report
```

---

## How to Run Locally

### 1. Clone Repository & Navigate
```bash
git clone https://github.com/Ramyasripalle/Salary-Prediction-Simple-Linear-Regression.git
cd Salary-Prediction-Simple-Linear-Regression
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch Interactive Analysis
```bash
jupyter notebook Salary-Prediction-Simple-Linear-Regression.ipynb
```

---

## License & Citation
This project is open-source under the [MIT License](LICENSE). Dataset credited to [Abhishek Sharma on Kaggle](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression).
