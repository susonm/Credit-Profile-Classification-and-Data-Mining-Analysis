# Credit Profile Classification and Data Mining Analysis

This project analyzes the `users_data.csv` dataset and builds classification models to categorize users as **Good** or **Bad** credit risks based on credit score. The notebook also covers data cleaning, missing-value handling, feature engineering, recursive feature elimination, anomaly detection, model training, tuning, and evaluation.

**Notebook:** `ITS61504_202505_Assignment1_DM_0369827_Suson_Maharjan.ipynb`

**Student:** Suson Maharjan (0369827)

## Dataset

The source dataset contains 2,000 records and 14 columns:

- `id`
- `current_age`
- `retirement_age`
- `birth_year`
- `birth_month`
- `gender`
- `address`
- `latitude`
- `longitude`
- `per_capita_income`
- `yearly_income`
- `total_debt`
- `credit_score`
- `num_credit_cards`

The financial fields were stored as strings with currency symbols and were converted to numeric values.

## Analysis Performed

1. Loaded and inspected the dataset.
2. Checked duplicates, missing values, data types, and summary statistics.
3. Artificially introduced 100 missing values in `yearly_income` and 50 in `credit_score`.
4. Imputed `yearly_income` with its median and `credit_score` with its mean.
5. Converted income, debt, and credit-score fields to numeric formats.
6. Created categorical features for income, debt, credit-score band, and credit-card count.
7. Created the binary target variable:
   - `Good`: credit score greater than or equal to 700
   - `Bad`: credit score below 700
8. Applied one-hot encoding to gender and categorical features.
9. Used Recursive Feature Elimination with Cross-Validation (RFECV) for feature selection.
10. Used Isolation Forest for anomaly detection.
11. Trained and evaluated Logistic Regression, Random Forest, and Decision Tree models.
12. Tuned model hyperparameters and compared test-set results.

## Feature Engineering

### Income Level

`yearly_income` was divided into three quantile-based bands:

- Low Income
- Medium Income
- High Income

### Debt Level

`total_debt` was divided into three quantile-based bands:

- Low Debt
- Medium Debt
- High Debt

### Credit Score Band

| Credit score | Band |
|---|---|
| 0-580 | Very Poor |
| 581-670 | Fair |
| 671-740 | Good |
| 741-850 | Excellent |

### Credit Card Count

| Number of cards | Band |
|---|---|
| 1-2 | Few |
| 3-5 | Moderate |
| 6-10 | Many |

## Models and Results

The dataset was split into 70% training and 30% testing data with a fixed random state.

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 75.0% |
| Random Forest | 79.33% |
| Decision Tree | 75.0% |

Hyperparameter tuning produced the following test accuracies:

| Tuned Model | Test Accuracy | Best Parameters |
|---|---:|---|
| Logistic Regression | 77.0% | `C=0.01`, `penalty=l1`, `solver=liblinear` |
| Random Forest | 79.33% | `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `bootstrap=True` |
| Decision Tree | 79.83% | `criterion=gini`, `max_depth=5`, `min_samples_split=2`, `min_samples_leaf=1` |

The tuned Decision Tree achieved the highest test accuracy in the reported results. Random Forest performed strongly and provided feature-importance information.

## Recursive Feature Elimination

RFECV identified **11 optimal features**. The notebook used a synthetic 15-feature classification dataset for this feature-selection demonstration.

## Anomaly Detection

Isolation Forest was used with a contamination rate of `0.1` to identify approximately 10% of observations as potential anomalies. The results were plotted against yearly income and total debt.

## Visualizations

The notebook includes:

- Credit-score category distribution
- Confusion matrices
- Classification reports
- Feature importance for Random Forest
- Correlation heatmap
- Isolation Forest anomaly visualization
- Model comparison charts

## Requirements

- Python 3
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- Jupyter Notebook or JupyterLab

Install the dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Run

1. Open a terminal in this directory.
2. Start Jupyter:

   ```bash
   jupyter notebook
   ```

3. Open `ITS61504_202505_Assignment1_DM_0369827_Suson_Maharjan.ipynb`.
4. Run all cells in order.

The notebook reads `users_data.csv` from the current directory, so keep the notebook and CSV in the same folder.
