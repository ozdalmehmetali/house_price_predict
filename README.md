# house_price_predict# House Prices - Advanced Regression Techniques

An end-to-end machine learning pipeline for the [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition, achieving a **0.11994 RMSLE** score on the Kaggle leaderboard using a single tuned **CatBoost** model.

---

## Project Overview

Predicting residential home prices requires capturing complex interactions between structural quality, living area, neighborhood characteristics, and property age. This project follows a systematic workflow—from domain-driven data cleaning and feature engineering to leakage-free cross-validation, target transformation, and hyperparameter optimization.

### Key Highlights
* **Domain-Driven Imputation:** Distinguished between true missing values and structural absences (e.g., `NA` in `PoolQC` or `GarageType` mapped to `"None"` and numerical counterparts to `0`; `LotFrontage` imputed via neighborhood-level median).
* **Hierarchical Encoding Strategy:** Applied manual **Ordinal Encoding** for ranked quality/condition features, **Rare Encoding** (`< 1%`) for high-cardinality nominal categories, **Binary Encoding** for 2-class variables, and **One-Hot Encoding** for remaining categorical features.
* **Feature Engineering:** Created 18 domain-specific features capturing total living space (`NEW_TotalSF`), quality-area interactions (`NEW_Qual_x_TotalSF`), property age/remodeling metrics, space ratios, and binary amenity flags.
* **Leakage-Free Scaling & Target Transformation:** Wrapped linear models with `RobustScaler` inside scikit-learn `Pipeline`s and handled the right-skewed `SalePrice` distribution using `TransformedTargetRegressor` (`np.log1p` / `np.expm1`).

---

## Model Benchmarking Results (5-Fold CV)

All models were evaluated using 5-Fold Cross-Validation with **RMSE** (in original USD scale) across three progressive stages:

| Model | Raw Base RMSE ($) | + RobustScaler RMSE ($) | + Log Target RMSE ($) | Tuned CV RMSE ($) |
| :--- | :---: | :---: | :---: | :---: |
| **CatBoost** | 25,325.10 | — | **24,857.84** | **24,973.86*** |
| **GBM** | 26,465.73 | — | 25,380.70 | — |
| **LightGBM** | 28,614.62 | — | 27,600.33 | **26,009.55** |
| **Random Forest** | 29,272.04 | — | 29,362.14 | — |
| **XGBoost** | 29,526.37 | — | 30,395.99 | — |
| **Ridge** | 57,547.69 | 30,572.16 | 30,761.77 | — |
| **Lasso** | 34,336.83 | 30,366.58 | 31,544.65 | — |
| **Linear Regression** | 58,172.31 | 58,188.14 | 35,023.21 | — |
| **CART** | 39,917.37 | — | 40,266.05 | — |

*\*Note: Base CV scores represent the mean of fold RMSEs, whereas `RandomizedSearchCV` reports the square root of mean MSE across folds.*

### Key Takeaways from Experiments
* **Scaling Impact:** Adding `RobustScaler` inside a CV `Pipeline` reduced Ridge RMSE by nearly **$27,000** (`57,547` $\rightarrow$ `30,572`).
* **Log Transformation Impact:** Applying `log1p`/`expm1` to `SalePrice` improved almost every model, lowering CatBoost to **$24,857**, GBM to **$25,380**, and Linear Regression by over **$23,000**.
* **Final Kaggle Submission:** The tuned CatBoost model (`iterations=1500`, `learning_rate=0.05`, `depth=6`, `l2_leaf_reg=1`) achieved **0.11994 RMSLE** on the public leaderboard.

---

## Feature Importance

![CatBoost Top 20 Feature Importance](feature_importance.png)

---

## Tech Stack

* **Language:** Python 3.12
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Modeling & Tuning:** `scikit-learn`, `catboost`, `lightgbm`, `xgboost`

---

## How to Run

1. Clone the repository and place Kaggle's `train.csv` and `test.csv` inside a `datasets/` folder.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn catboost lightgbm xgboost
