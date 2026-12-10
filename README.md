# Credit Card Fraud Detection | Machine Learning & Risk Analytics

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/Model-XGBoost-276DC3) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

**A comparative machine learning study of 786,363 synthetic financial transactions, focused on transaction anomaly analysis, imbalanced classification and fraud-risk modelling.**

[Explore the notebook](Credit_Card_Fraud_Detection.ipynb) · [Original data challenge](https://github.com/CapitalOneRecruiting/DS)

## Executive summary

Credit card fraud detection is a challenging classification problem: fraud is rare, transaction behaviour varies across customers and merchants, and missed fraud and false alerts carry different business costs.

This project investigates the problem using the publicly available **Capital One Data Science Challenge**. It covers data acquisition, exploratory analysis, transaction-level data quality, feature preprocessing, class imbalance, model selection and comparative evaluation.

| Transactions analysed | Unique accounts | Original fields | Best test F1 (fraud class) |
| :---: | :---: | :---: | :---: |
| **786,363** | **5,000** | **29** | **70.59%** |

*Model metrics are from a held-out, approximately balanced test set, not the original transaction distribution.*

## Dataset provenance

The dataset was published by Capital One for its Data Scientist recruitment challenge. I selected this publicly available challenge to explore a practical financial services problem using synthetic transaction data.

- **Source:** [CapitalOneRecruiting/DS](https://github.com/CapitalOneRecruiting/DS)
- **Format:** ZIP archive containing newline-delimited JSON (`transactions.txt`)
- **Target:** `isFraud` — binary classification
- **Data:** Synthetic financial transactions, not actual confidential customer records.

The notebook retrieves the archive directly from the source repository and reads it in memory. This independent portfolio project is not affiliated with or endorsed by Capital One. The raw dataset is not included in this repository.

## Technical workflow

```mermaid
flowchart TD
    A[Capital One transaction archive] --> B[In-memory ZIP and JSON ingestion]
    B --> C[EDA and data quality analysis]
    C --> D[Reversal and multi-swipe investigation]
    D --> E[Cleaning and feature engineering]
    E --> F[Random undersampling]
    F --> G[80:20 train-test split]
    G --> H[ColumnTransformer preprocessing]
    H --> I[5-fold GridSearchCV]
    I --> J[Logistic Regression]
    I --> K[Random Forest]
    I --> L[XGBoost]
    J --> M[Comparative holdout evaluation]
    K --> M
    L --> M
```

## Transaction intelligence and data quality

Exploratory analysis examines transaction amounts, credit limits, available balances, merchant geography, point-of-sale attributes and fraud rates. The notebook investigates duplicate-like behaviour using a rule that flags repeated transactions for the same account, merchant and amount within five minutes.

| Transaction pattern | Records identified | Gross transaction amount |
|---|---:|---:|
| Reversals | 20,303 | $2,821,792.50 |
| Potential multi-swipes | 13,386 | $1,931,880.14 |

These categories can overlap; amounts are not confirmed fraud losses or savings. Removing their union leaves **758,395** records. Reversal and multi-swipe rules are exploratory heuristics, not verified fraud labels.

## Feature engineering and preprocessing

| Component | Implementation |
|---|---|
| Numeric features | Available money, transaction amount and current balance; `StandardScaler` |
| Nominal features | Country, POS codes, merchant category and transaction type; most-frequent imputation and one-hot encoding |
| Ordinal feature | Credit limit; most-frequent imputation and ordinal encoding |
| Feature investigation | CVV match, card presence, expiration-date match and numeric correlations |
| Class imbalance | `RandomUnderSampler` |

The CVV-match and other binary indicators were explored but are not passed through the final `ColumnTransformer`. Raw account identifiers and card verification values are excluded from modelling.

After cleaning, fraud accounts for **11,951 of 758,395 transactions (1.58%)**. Random undersampling produces 23,902 records, with equal fraud and non-fraud counts, before the 80:20 split.

## Model benchmarking

Three supervised classifiers were tuned using `GridSearchCV` with five-fold cross-validation on the training partition.

| Model | CV accuracy | Test accuracy | Fraud precision | Fraud recall | Fraud F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 68.29% | 68.67% | 67.51% | **72.14%** | 69.75% |
| Random Forest | 67.84% | 69.59% | 69.47% | 70.05% | 69.76% |
| **XGBoost** | **70.27%** | **70.86%** | **71.36%** | 69.84% | **70.59%** |

Metrics calculated from the notebook's saved confusion matrices; the original reports round to two decimal places. CV accuracy is the saved grid-search score.

### XGBoost — selected model

Best parameters: `max_depth=7`, `learning_rate=0.1`, `n_estimators=100`.

| Actual / Predicted | Non-fraud | Fraud |
|---|---:|---:|
| Non-fraud | 1,716 (TN) | 671 (FP) |
| Fraud | 722 (FN) | 1,672 (TP) |

XGBoost delivers the strongest accuracy and fraud-class F1 in this experiment, with fewer false positives than either alternative. Logistic Regression achieves the highest fraud recall. This trade-off matters: a fraud model should be selected using operational costs, alert capacity and recall targets, not accuracy alone.

## Engineering considerations and next steps

This is a research prototype, not a production-ready fraud engine. The current experiment undersamples before splitting, so its test precision does not represent live fraud prevalence. Preprocessing is also fitted before cross-validation, and the random split can mix transactions from the same account across partitions.

- [ ] Preserve the natural fraud prevalence in a chronological or account-aware holdout; apply resampling inside training folds only.
- [ ] Combine preprocessing, resampling and model training into a leakage-resistant `imblearn` pipeline; fix all random seeds.
- [ ] Compare class weighting and threshold selection using PR-AUC, ROC-AUC, calibration and expected fraud/alert costs.
- [ ] Build transaction-velocity features using only information available at prediction time, and add SHAP-based explanations.
- [ ] Package inference with FastAPI, Docker, tests, experiment tracking and drift monitoring.

## Reproduce the experiment

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost notebook
python -m notebook
```

Open `Credit_Card_Fraud_Detection.ipynb` and select **Run All**. Internet access is required to retrieve the source archive. Package versions are not pinned, and undersampling and Random Forest seeds are not fixed, so repeated runs may produce different results.

## Technology stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · Imbalanced-learn · Matplotlib · Seaborn · Jupyter Notebook

## Acknowledgements

Capital One for publishing the [original Data Science Challenge](https://github.com/CapitalOneRecruiting/DS). This repository documents an independent machine learning study for educational and portfolio purposes.
