"""
GP7 - The Conversion Catalysts
Online Shoppers Purchasing Intention: end-to-end machine-learning pipeline.

Steps (each one is its own function):
    1. load_data()          - download the UCI dataset
    2. clean_data()         - duplicates, missing values, data types
    3. engineer_features()  - new session-level features
    4. split_data()         - stratified 80/20 train/test split
    5. build_preprocessor() - scaling + one-hot encoding (ColumnTransformer)
    6. tune_models()        - 3 models, GridSearchCV with stratified 5-fold CV
    7. evaluate_models()    - test-set metrics for every tuned model
    8. save_figures()       - ROC curves, confusion matrices, metric comparison,
                              feature importance

Usage:
    python gp7_model_pipeline.py            # full run (about 2-4 minutes)
    python gp7_model_pipeline.py --quick    # smaller grids for a fast check

All outputs are written to the results/ folder.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # save figures to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = ("https://archive.ics.uci.edu/static/public/468/"
            "online+shoppers+purchasing+intention+dataset.zip")
RANDOM_STATE = 42
RESULTS_DIR = "results"
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Columns stored as integers that are really category codes (e.g. Region 1-9).
# Treating them as numbers would imply Region 9 > Region 1, so we one-hot them.
CODED_CATEGORICALS = ["OperatingSystems", "Browser", "Region", "TrafficType"]


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------
def load_data(url=DATA_URL):
    """Download the Online Shoppers dataset from UCI and return a DataFrame."""
    df = pd.read_csv(url, compression="zip")
    print(f"Loaded data: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# --------------------------------------------------------------------------
# 2. Data cleaning
# --------------------------------------------------------------------------
def clean_data(df):
    """Clean the raw data.

    - Report and fill missing values (the UCI file has none, but the pipeline
      also imputes inside the model so new data with gaps would still work).
    - Drop exact duplicate rows (125 in the raw file) so the same session
      cannot appear in both the train and test sets.
    - Fix the 'June' label so every month uses a 3-letter name.
    - Convert Boolean columns to 0/1 integers and code columns to strings.
    """
    df = df.copy()

    missing = int(df.isna().sum().sum())
    print(f"Missing values: {missing}")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows -> {len(df):,} rows remain")

    # 'June' is the only month written in full; standardize it.
    df["Month"] = df["Month"].replace({"June": "Jun"})

    # Booleans -> integers (Revenue is the target: 1 = purchase).
    df["Revenue"] = df["Revenue"].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)

    # Integer codes -> categorical strings.
    for col in CODED_CATEGORICALS:
        df[col] = df[col].astype(str)

    return df


# --------------------------------------------------------------------------
# 3. Feature engineering
# --------------------------------------------------------------------------
def engineer_features(df):
    """Add session-level features that summarize browsing behavior.

    TotalPages        - total pages viewed in the session
    TotalDuration     - total seconds spent across all page types
    AvgProductTime    - seconds per product page (engagement depth)
    ProductPageShare  - fraction of pages that were product pages
    HasPageValue      - 1 if the session reached a page with PageValue > 0
    MonthNum          - month as a number (1-12) for seasonality
    """
    df = df.copy()
    df["TotalPages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    df["TotalDuration"] = (df["Administrative_Duration"]
                           + df["Informational_Duration"]
                           + df["ProductRelated_Duration"])
    # Use np.where to avoid dividing by zero for sessions with no product pages.
    df["AvgProductTime"] = np.where(df["ProductRelated"] > 0,
                                    df["ProductRelated_Duration"] / df["ProductRelated"], 0)
    df["ProductPageShare"] = np.where(df["TotalPages"] > 0,
                                      df["ProductRelated"] / df["TotalPages"], 0)
    df["HasPageValue"] = (df["PageValues"] > 0).astype(int)
    df["MonthNum"] = df["Month"].map({m: i + 1 for i, m in enumerate(MONTH_ORDER)})
    return df


# --------------------------------------------------------------------------
# 4. Train/test split
# --------------------------------------------------------------------------
def split_data(df, target="Revenue", test_size=0.20):
    """Split into stratified train/test sets.

    Stratifying keeps the ~15.5% purchase rate the same in both sets, which
    matters because the positive class is rare. The test set is held out and
    only used once, after tuning, for the final comparison.
    """
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train):,} rows ({y_train.mean():.1%} purchases) | "
          f"Test: {len(X_test):,} rows ({y_test.mean():.1%} purchases)")
    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------------------
# 5. Preprocessing
# --------------------------------------------------------------------------
def build_preprocessor(X):
    """Build a ColumnTransformer: impute + scale numeric, impute + one-hot categorical."""
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])


# --------------------------------------------------------------------------
# 6. Model training with hyperparameter tuning + cross-validation
# --------------------------------------------------------------------------
def get_model_grids(quick=False):
    """Return {name: (estimator, param_grid)} for the three models.

    - Logistic regression: interpretable linear baseline.
    - Random forest: handles non-linear effects and feature interactions.
    - Gradient boosting: builds trees sequentially to correct earlier errors;
      often the strongest model on tabular data.
    class_weight='balanced' compensates for the rare purchase class.
    """
    grids = {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000, class_weight="balanced",
                               random_state=RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample",
                                   random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [200, 400],
             "model__max_depth": [None, 10, 20],
             "model__min_samples_leaf": [1, 3, 5]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"model__n_estimators": [100, 200],
             "model__learning_rate": [0.05, 0.1],
             "model__max_depth": [2, 3]},
        ),
    }
    if quick:  # one setting per model for a fast smoke test
        for name, (est, grid) in grids.items():
            grids[name] = (est, {k: v[:1] for k, v in grid.items()})
    return grids


def tune_models(X_train, y_train, quick=False):
    """Tune each model with GridSearchCV on stratified 5-fold cross-validation.

    The preprocessor sits inside the Pipeline, so scaling/encoding is re-fit on
    each training fold only (no information leaks from the validation fold).
    Models are scored by F1 because accuracy is misleading on imbalanced data.
    Returns the fitted searches and a table of cross-validation results.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches, cv_rows = {}, []
    for name, (estimator, grid) in get_model_grids(quick).items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)),
                         ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search
        best = search.cv_results_["std_test_score"][search.best_index_]
        cv_rows.append({"Model": name,
                        "CV F1 (mean)": round(search.best_score_, 3),
                        "CV F1 (std)": round(best, 3),
                        "Best parameters": {k.replace("model__", ""): v
                                            for k, v in search.best_params_.items()}})
        print(f"{name}: CV F1 = {search.best_score_:.3f}  best = {search.best_params_}")
    return searches, pd.DataFrame(cv_rows)


# --------------------------------------------------------------------------
# 7. Evaluation
# --------------------------------------------------------------------------
def evaluate_models(searches, X_test, y_test):
    """Score each tuned model on the held-out test set and return a metrics table."""
    rows = []
    for name, search in searches.items():
        preds = search.predict(X_test)
        probs = search.predict_proba(X_test)[:, 1]
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_test, preds),
                     "Precision": precision_score(y_test, preds, zero_division=0),
                     "Recall": recall_score(y_test, preds, zero_division=0),
                     "F1": f1_score(y_test, preds, zero_division=0),
                     "ROC-AUC": roc_auc_score(y_test, probs)})
    metrics = pd.DataFrame(rows).round(3).sort_values("F1", ascending=False)
    return metrics.reset_index(drop=True)


# --------------------------------------------------------------------------
# 8. Figures
# --------------------------------------------------------------------------
def save_figures(df, searches, metrics, X_test, y_test, out_dir=RESULTS_DIR):
    """Save the figures used in the presentation to out_dir."""
    sns.set_theme(style="whitegrid")
    colors = {"Logistic Regression": "#4C72B0", "Random Forest": "#55A868",
              "Gradient Boosting": "#DD8452"}

    # Class balance: the EDA plot that drove stratification + F1 scoring.
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Revenue"].map({0: "No purchase", 1: "Purchase"}).value_counts()
    ax.bar(counts.index, counts.values, color=["#9AA5B1", "#DD8452"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 100, f"{v:,} ({v / counts.sum():.1%})", ha="center")
    ax.set_title("Target is imbalanced: only ~15% of sessions purchase")
    ax.set_ylabel("Sessions")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/class_balance.png", dpi=200)
    plt.close(fig)

    # EDA panel: the three plots that shaped our preprocessing/model choices.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    shares = df["Revenue"].value_counts(normalize=True).sort_index()
    axes[0].bar(["No purchase", "Purchase"], shares.values, color=["#9AA5B1", "#DD8452"])
    axes[0].set_title("1. Imbalanced target")
    axes[0].set_ylabel("Share of sessions")
    pv = df.groupby("HasPageValue")["Revenue"].mean()
    axes[1].bar(["PageValues = 0", "PageValues > 0"], pv.values, color=["#9AA5B1", "#55A868"])
    axes[1].set_title("2. Purchase rate jumps when PageValues > 0")
    axes[1].set_ylabel("Purchase rate")
    traffic = (df.groupby("TrafficType")["Revenue"].agg(["mean", "size"])
               .query("size >= 50").sort_values("mean", ascending=False))
    axes[2].bar(traffic.index, traffic["mean"], color="#4C72B0")
    axes[2].set_title("3. Coded categories have no numeric order")
    axes[2].set_xlabel("TrafficType code (>= 50 sessions)")
    axes[2].set_ylabel("Purchase rate")
    for ax in axes[:2]:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)  # headroom for value labels
        for v in ax.patches:
            ax.text(v.get_x() + v.get_width() / 2, v.get_height() + 0.01,
                    f"{v.get_height():.1%}", ha="center")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/eda_decisions.png", dpi=200)
    plt.close(fig)

    # Metric comparison bar chart for all models.
    long = metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=long, x="Metric", y="Score", hue="Model",
                palette=colors, ax=ax)
    ax.set_ylim(0, 1.12)
    ax.set_title("Test-set performance of the three tuned models")
    ax.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/model_comparison.png", dpi=200)
    plt.close(fig)

    # ROC curves for all models on one plot.
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, search in searches.items():
        fpr, tpr, _ = roc_curve(y_test, search.predict_proba(X_test)[:, 1])
        auc = metrics.loc[metrics["Model"] == name, "ROC-AUC"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors[name])
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/roc_curves.png", dpi=200)
    plt.close(fig)

    # Confusion matrices side by side.
    fig, axes = plt.subplots(1, len(searches), figsize=(14, 4))
    for ax, (name, search) in zip(axes, searches.items()):
        ConfusionMatrixDisplay.from_estimator(
            search, X_test, y_test, display_labels=["No", "Yes"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
        ax.grid(False)
    fig.suptitle("Confusion matrices (test set)")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/confusion_matrices.png", dpi=200)
    plt.close(fig)

    # Feature importance from the best tree model.
    tree_name = max(["Random Forest", "Gradient Boosting"],
                    key=lambda n: metrics.loc[metrics["Model"] == n, "F1"].iloc[0])
    best = searches[tree_name].best_estimator_
    names = best.named_steps["preprocessor"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    importance = (pd.Series(best.named_steps["model"].feature_importances_, index=names)
                  .sort_values(ascending=False).head(10))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance[::-1].plot.barh(ax=ax, color=colors[tree_name])
    ax.set_title(f"Top 10 features - {tree_name}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/feature_importance.png", dpi=200)
    plt.close(fig)
    importance.round(4).to_csv(f"{out_dir}/feature_importance.csv", header=["Importance"])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(quick=False):
    """Run the full pipeline and write metrics and figures to results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = engineer_features(clean_data(load_data()))
    X_train, X_test, y_train, y_test = split_data(df)

    searches, cv_table = tune_models(X_train, y_train, quick=quick)
    metrics = evaluate_models(searches, X_test, y_test)

    cv_table.to_csv(f"{RESULTS_DIR}/cv_results.csv", index=False)
    metrics.to_csv(f"{RESULTS_DIR}/test_metrics.csv", index=False)
    save_figures(df, searches, metrics, X_test, y_test)

    print("\nCross-validation results (training set):")
    print(cv_table.to_string(index=False))
    print("\nTest-set results:")
    print(metrics.to_string(index=False))
    print(f"\nBest model by test F1: {metrics.iloc[0]['Model']}")
    print(f"Figures and tables saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GP7 online shoppers ML pipeline")
    parser.add_argument("--quick", action="store_true",
                        help="use one hyperparameter setting per model (fast check)")
    main(quick=parser.parse_args().quick)
