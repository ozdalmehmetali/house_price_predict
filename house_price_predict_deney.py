import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.tree import DecisionTreeRegressor

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 500)


# ==============================================================================
# 1. DATA LOADING & INITIAL INSPECTION (EDA)
# ==============================================================================

train = pd.read_csv("datasets/train.csv")
test = pd.read_csv("datasets/test.csv")

# Combine train and test sets for consistent preprocessing and encoding
df = pd.concat([train, test], ignore_index=True)


def check_df(dataframe, head=5):
    print("Shape:", dataframe.shape)
    print("#" * 100)
    dataframe.info()
    print("#" * 100)
    print("First 5 rows:\n", dataframe.head(head))
    print("#" * 100)
    print("Last 5 rows:\n", dataframe.tail(head))
    print("#" * 100)
    print("Missing values:\n", dataframe.isnull().sum())
    print("#" * 100)
    print("Duplicate rows:", dataframe.duplicated().sum())
    print("#" * 100)
    print("Descriptive statistics:\n", dataframe.describe([0.01, 0.05, 0.1, 0.25, 0.50, 0.75, 0.95, 0.99]).T)
    print("#" * 100)


# Fix data types before variable classification (numeric codes representing categories)
df["MSSubClass"] = df["MSSubClass"].astype(str)
df["MoSold"] = df["MoSold"].astype(str)


def grab_col_names(dataframe, cat_th=10, car_th=20):
    """Classify columns into categorical, numerical, and high-cardinality categorical."""
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes in ["object", "category", "bool"]]
    num_but_cat = [
        col for col in dataframe.columns
        if dataframe[col].nunique() < cat_th and dataframe[col].dtypes not in ["object", "category", "bool"]
    ]
    cat_but_car = [
        col for col in dataframe.columns
        if dataframe[col].nunique() > car_th and dataframe[col].dtypes in ["object", "category", "bool"]
    ]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes in ["int", "float"]]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f"cat_cols: {len(cat_cols)}")
    print(f"num_cols: {len(num_cols)}")
    print(f"cat_but_car: {len(cat_but_car)}")
    print(f"num_but_cat: {len(num_but_cat)}")

    return cat_cols, num_cols, cat_but_car


cat_cols, num_cols, cat_but_car = grab_col_names(df)


def cat_summary(dataframe, col_name, plot=False):
    counts = dataframe[col_name].value_counts()
    print(pd.DataFrame({col_name: counts, "Ratio (%)": 100 * counts / len(dataframe)}))
    print("#" * 50)
    if plot:
        plt.figure(figsize=(8, 4))
        ax = sns.countplot(
            x=col_name, hue=col_name, data=dataframe,
            order=counts.index, palette="viridis", legend=False
        )
        total = len(dataframe)
        for p in ax.patches:
            count = int(p.get_height())
            pct = 100 * count / total
            ax.annotate(
                f"{count}\n({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2, count),
                ha="center", va="bottom", fontsize=9
            )
        plt.title(f"{col_name} Distribution", fontsize=12, fontweight="bold")
        plt.ylabel("Count")
        plt.xlabel(col_name)
        plt.ylim(0, counts.max() * 1.15)
        plt.tight_layout()
        plt.show()


def num_summary(dataframe, col_name, plot=False, bins=30):
    quantiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    print(dataframe[col_name].describe(quantiles))
    print("#" * 50)
    if plot:
        plt.figure(figsize=(8, 5))
        sns.histplot(dataframe[col_name].dropna(), bins=bins, kde=True)
        plt.title(f"{col_name} Distribution")
        plt.tight_layout()
        plt.show()


def target_summary_with_cat(dataframe, target, col_name, plot=False):
    temp_df = dataframe[dataframe[target].notnull()]
    summary = temp_df.groupby(col_name, observed=False)[target].agg(["mean", "median", "count"]).sort_values(
        "mean", ascending=False
    )
    print(f"--- {col_name} ---")
    print(summary)
    print("#" * 50)
    if plot:
        plt.figure(figsize=(10, 4))
        sns.barplot(x=summary.index, y=summary["mean"], hue=summary.index, palette="viridis", legend=False)
        plt.title(f"{col_name} vs {target} (Mean)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


# Exclude target variable from numerical preprocessing list
num_cols = [col for col in num_cols if col != "SalePrice"]


# ==============================================================================
# 2. OUTLIER & MISSING VALUE HANDLING
# ==============================================================================

def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    iqr = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * iqr
    low_limit = quartile1 - 1.5 * iqr
    return low_limit, up_limit


def check_outlier(dataframe, col_name, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, col_name, q1, q3)
    mask = (dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)
    return bool(mask.any())


def replace_with_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, col_name, q1, q3)
    dataframe[col_name] = dataframe[col_name].clip(lower=low_limit, upper=up_limit)


def missing_values_table(dataframe):
    na_cols = [c for c in dataframe.columns if dataframe[c].isnull().sum() > 0]
    if not na_cols:
        print("No missing values.")
        return []
    n_miss = dataframe[na_cols].isnull().sum().sort_values(ascending=False)
    ratio = (100 * n_miss / len(dataframe)).round(2)
    print(pd.concat([n_miss, ratio], axis=1, keys=["n_miss", "ratio_%"]))
    return na_cols


# Inspect missing values before imputation
missing_values_table(df)

# Cap extreme numerical outliers using 5%-95% IQR thresholds
for col in num_cols:
    if check_outlier(df, col):
        replace_with_thresholds(df, col)

# Domain-based imputation: NA indicates absence of the feature
none_cols = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "MasVnrType", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"
]
for col in none_cols:
    df[col] = df[col].fillna("None")

# Domain-based imputation: numerical counterparts of absent features
zero_cols = [
    "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"
]
for col in zero_cols:
    df[col] = df[col].fillna(0)

# Impute LotFrontage with neighborhood-level median
df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))

# Impute remaining low-missingness categorical columns with mode
mode_cols = [
    "MSZoning", "Electrical", "KitchenQual",
    "Exterior1st", "Exterior2nd", "SaleType",
    "Functional", "Utilities"
]
for col in mode_cols:
    df[col] = df[col].fillna(df[col].mode()[0])


# ==============================================================================
# 3. ORDINAL ENCODING, RARE ENCODING & FEATURE ENGINEERING
# ==============================================================================

# Ordinal mapping for quality and condition features
qual_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
qual_cols = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond",
    "HeatingQC", "KitchenQual", "FireplaceQu",
    "GarageQual", "GarageCond", "PoolQC"
]
for col in qual_cols:
    df[col] = df[col].map(qual_map)

df["GarageFinish"] = df["GarageFinish"].map({"None": 0, "Unf": 1, "RFn": 2, "Fin": 3})
df["BsmtExposure"] = df["BsmtExposure"].map({"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4})
df["LotShape"] = df["LotShape"].map({"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0})


def rare_encoder(dataframe, rare_perc=0.01):
    """Group rare categories (< rare_perc) into a single 'Rare' label."""
    temp_df = dataframe.copy()
    rare_columns = [
        col for col in temp_df.columns
        if temp_df[col].dtypes == "O"
        and (temp_df[col].value_counts() / len(temp_df) < rare_perc).any(axis=None)
    ]
    for var in rare_columns:
        tmp = temp_df[var].value_counts() / len(temp_df)
        rare_labels = tmp[tmp < rare_perc].index
        temp_df[var] = np.where(temp_df[var].isin(rare_labels), "Rare", temp_df[var])
    return temp_df


# Apply Rare Encoding to nominal categorical variables
df = rare_encoder(df, rare_perc=0.01)

# --- Feature Engineering ---
# Area & Space features
df["NEW_TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
df["NEW_TotalPorchSF"] = (
    df["OpenPorchSF"] + df["3SsnPorch"] + df["EnclosedPorch"] + df["ScreenPorch"] + df["WoodDeckSF"]
)
df["NEW_LivLotRatio"] = df["GrLivArea"] / (df["LotArea"] + 1)
df["NEW_GarageRatio"] = df["GarageArea"] / (df["NEW_TotalSF"] + 1)
df["NEW_TotalBath"] = (
    df["FullBath"] + (0.5 * df["HalfBath"]) + df["BsmtFullBath"] + (0.5 * df["BsmtHalfBath"])
)
df["NEW_AvgRoomSize"] = df["GrLivArea"] / (df["TotRmsAbvGrd"] + 1)

# Age & Remodeling features
df["NEW_HouseAge"] = df["YrSold"] - df["YearBuilt"]
df["NEW_RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
df["NEW_IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
df["NEW_IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)

# Quality & Area interactions
df["NEW_OverallGrade"] = df["OverallQual"] * df["OverallCond"]
df["NEW_Qual_x_TotalSF"] = df["OverallQual"] * df["NEW_TotalSF"]
df["NEW_Qual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]

# Binary presence flags
df["NEW_HasPool"] = (df["PoolArea"] > 0).astype(int)
df["NEW_Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
df["NEW_HasGarage"] = (df["GarageArea"] > 0).astype(int)
df["NEW_HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
df["NEW_HasFireplace"] = (df["Fireplaces"] > 0).astype(int)

# Binary Encoding (2-class categorical features)
binary_cols = [col for col in df.columns if df[col].dtypes == "O" and df[col].nunique() == 2]
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])

# One-Hot Encoding (multi-class nominal features)
ohe_cols = [col for col in df.columns if df[col].dtypes == "O" and df[col].nunique() > 2]
df = pd.get_dummies(df, columns=ohe_cols, drop_first=True, dtype=int)
print("Final dataset shape after encoding:", df.shape)


# ==============================================================================
# 4. TRAIN / TEST SPLIT
# ==============================================================================

train_df = df[df["SalePrice"].notnull()].copy()
test_df = df[df["SalePrice"].isnull()].drop("SalePrice", axis=1).copy()

y = train_df["SalePrice"]
X = train_df.drop(["Id", "SalePrice"], axis=1)

test_ids = test_df["Id"]
X_test = test_df.drop("Id", axis=1)


# ==============================================================================
# 5. BASE MODEL BENCHMARKING (5-FOLD CV, RMSE)
# ==============================================================================

# 5.1 Raw Base Models (Unscaled, Raw Target)
raw_models = [
    ("LR", LinearRegression()),
    ("Ridge", Ridge()),
    ("Lasso", Lasso(max_iter=10000)),
    ("CART", DecisionTreeRegressor(random_state=42)),
    ("RF", RandomForestRegressor(random_state=42)),
    ("GBM", GradientBoostingRegressor(random_state=42)),
    ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=42)),
    ("LightGBM", LGBMRegressor(verbose=-1, random_state=42)),
    ("CatBoost", CatBoostRegressor(verbose=False, random_state=42))
]

print("\n--- Raw Base Models (5-Fold CV RMSE) ---")
for name, regressor in raw_models:
    rmse = np.mean(np.sqrt(-cross_val_score(regressor, X, y, cv=5, scoring="neg_mean_squared_error")))
    print(f"RMSE: {rmse:.2f} ({name})")

# 5.2 Scaled Linear Models (RobustScaler inside Pipeline to prevent data leakage)
scaled_linear_models = [
    ("LR + RobustScaler", make_pipeline(RobustScaler(), LinearRegression())),
    ("Ridge + RobustScaler", make_pipeline(RobustScaler(), Ridge(alpha=10))),
    ("Lasso + RobustScaler", make_pipeline(RobustScaler(), Lasso(alpha=100, max_iter=10000)))
]

print("\n--- Scaled Linear Models (5-Fold CV RMSE) ---")
for name, regressor in scaled_linear_models:
    rmse = np.mean(np.sqrt(-cross_val_score(regressor, X, y, cv=5, scoring="neg_mean_squared_error")))
    print(f"RMSE: {rmse:.2f} ({name})")

# 5.3 Log-Transformed Target Models (log1p / expm1 via TransformedTargetRegressor)
log_models = [
    ("LR", make_pipeline(RobustScaler(), LinearRegression())),
    ("Ridge", make_pipeline(RobustScaler(), Ridge(alpha=10))),
    ("Lasso", make_pipeline(RobustScaler(), Lasso(alpha=0.001, max_iter=10000))),
    ("CART", DecisionTreeRegressor(random_state=42)),
    ("RF", RandomForestRegressor(random_state=42)),
    ("GBM", GradientBoostingRegressor(random_state=42)),
    ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=42)),
    ("LightGBM", LGBMRegressor(verbose=-1, random_state=42)),
    ("CatBoost", CatBoostRegressor(verbose=False, random_state=42))
]

print("\n--- Log-Transformed Target Models (5-Fold CV RMSE in Original Scale) ---")
for name, regressor in log_models:
    log_model = TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1
    )
    rmse = np.mean(np.sqrt(-cross_val_score(log_model, X, y, cv=5, scoring="neg_mean_squared_error")))
    print(f"RMSE (Log Target): {rmse:.2f} ({name})")


# ==============================================================================
# 6. HYPERPARAMETER OPTIMIZATION (CATBOOST & LIGHTGBM)
# ==============================================================================

# 6.1 CatBoost Tuning
cat_log = TransformedTargetRegressor(
    regressor=CatBoostRegressor(verbose=False, random_state=42),
    func=np.log1p,
    inverse_func=np.expm1
)

cat_params = {
    "regressor__iterations": [500, 1000, 1500],
    "regressor__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "regressor__depth": [4, 6, 8],
    "regressor__l2_leaf_reg": [1, 3, 5, 7]
}

cat_search = RandomizedSearchCV(
    cat_log,
    param_distributions=cat_params,
    n_iter=15,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    random_state=42
)
cat_search.fit(X, y)

cat_best_rmse = np.sqrt(-cat_search.best_score_)
print(f"\nCatBoost Best CV RMSE: {cat_best_rmse:.2f}")
print("CatBoost Best Params:", cat_search.best_params_)

# 6.2 LightGBM Tuning (n_jobs=1 to avoid nested OpenMP thread contention)
lgbm_log = TransformedTargetRegressor(
    regressor=LGBMRegressor(verbose=-1, n_jobs=1, random_state=42),
    func=np.log1p,
    inverse_func=np.expm1
)

lgbm_params = {
    "regressor__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "regressor__n_estimators": [300, 500, 1000],
    "regressor__max_depth": [3, 5, 7, -1],
    "regressor__num_leaves": [15, 31, 50],
    "regressor__colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "regressor__subsample": [0.7, 0.8, 1.0]
}

lgbm_search = RandomizedSearchCV(
    lgbm_log,
    param_distributions=lgbm_params,
    n_iter=20,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=1,
    random_state=42
)
lgbm_search.fit(X, y)

lgbm_best_rmse = np.sqrt(-lgbm_search.best_score_)
print(f"\nLightGBM Best CV RMSE: {lgbm_best_rmse:.2f}")
print("LightGBM Best Params:", lgbm_search.best_params_)


# ==============================================================================
# 7. FEATURE IMPORTANCE & VISUALIZATION (FINAL MODEL: CATBOOST)
# ==============================================================================

best_cat_model = cat_search.best_estimator_.regressor_

feature_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_cat_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(
    x="Importance", y="Feature", data=feature_imp.head(20),
    palette="viridis", hue="Feature", legend=False
)
plt.title("CatBoost - Top 20 Most Important Features", fontsize=13, fontweight="bold")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
plt.show()


