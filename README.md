# GP7 — The Conversion Catalysts

## Online Shoppers Purchasing Intention

**Question:** What browsing behavior signals that an online-shopping session will end in a purchase, and can we predict it?

Team: Vishal Kumar, Nishanth Nagesh, Htoo Aung Kha, Yadanar Linn, Karan Raval

Dataset: [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), 12,330 sessions × 18 columns. Target: `Revenue` (True = purchase, ~15.5% of sessions).

## Repository contents

| Path | What it is |
|---|---|
| `gp7_model_pipeline.py` | **Main ML script**: cleaning, feature engineering, stratified split, 3 tuned models with cross-validation, evaluation, figures |
| `requirements.txt` | Python dependencies |
| `results/` | Output of the script: metrics tables (`test_metrics.csv`, `cv_results.csv`, `feature_importance.csv`) and figures used in the slides |
| `practice_notebooks/P1_initial_exploration.ipynb` | Initial exploration: missing values, data types, relplot/catplot |
| `practice_notebooks/P2_EDA_questions.ipynb` | EDA questions: filtering, scatter, distribution, monthly trend |
| `practice_notebooks/P3_interactive.ipynb` | Interactive Plotly + Panel dashboard |
| `GP7_Online_Shoppers_Final.pptx` / `.pdf` | Final presentation (PowerPoint and PDF) |
| `GP7_Final_Report.pdf` / `.docx` | Final written project report |

## How to run

Requires Python 3.9+. The dataset is downloaded automatically from UCI, so no separate download is needed (internet connection required).

```bash
git clone https://github.com/Vishal-kumar1506/gp7-online-shoppers.git
cd gp7-online-shoppers
python -m pip install -r requirements.txt

# Full ML pipeline (about 2-4 minutes); writes results/
python gp7_model_pipeline.py

# Fast smoke test (one hyperparameter setting per model)
python gp7_model_pipeline.py --quick

# Notebooks
jupyter notebook
```

To use Google Colab instead, open a notebook and replace `https://github.com/` in its URL with `https://colab.research.google.com/github/`, for example:
`https://colab.research.google.com/github/Vishal-kumar1506/gp7-online-shoppers/blob/main/practice_notebooks/P3_interactive.ipynb`

## Pipeline overview (`gp7_model_pipeline.py`)

1. **Load** the CSV from UCI.
2. **Clean**: check missing values (none), drop 125 exact duplicate rows, standardize the `June` month label, convert Booleans to 0/1, and treat coded columns (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) as categories rather than numbers.
3. **Engineer features**: `TotalPages`, `TotalDuration`, `AvgProductTime`, `ProductPageShare`, `HasPageValue`, `MonthNum`.
4. **Split**: stratified 80/20 `train_test_split` (`random_state=42`) so both sets keep the ~15.6% purchase rate.
5. **Preprocess** inside a scikit-learn `Pipeline` with a `ColumnTransformer`: median imputation + `StandardScaler` for numeric columns, mode imputation + `OneHotEncoder` for categorical columns.
6. **Tune** three models with `GridSearchCV` on stratified 5-fold cross-validation, scored by F1 (accuracy is misleading with an imbalanced target):
   - Logistic Regression (`C`)
   - Random Forest (`n_estimators`, `max_depth`, `min_samples_leaf`)
   - Gradient Boosting (`n_estimators`, `learning_rate`, `max_depth`)
7. **Evaluate** each tuned model once on the held-out test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and ROC curve.

## Results

| Model | CV F1 (5-fold) | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.688** | 0.891 | 0.633 | 0.730 | **0.678** | 0.933 |
| Gradient Boosting | 0.656 | 0.902 | 0.712 | 0.634 | 0.670 | 0.936 |
| Logistic Regression | 0.660 | 0.871 | 0.559 | 0.827 | 0.667 | 0.928 |

Random Forest had the best F1 in both cross-validation and the test set, so it is the selected model. Gradient Boosting is the most precise model, and Logistic Regression catches the most buyers (highest recall). `PageValues` is by far the most important feature.

**Limitations:** the data covers one retailer over one year; the target is imbalanced; feature importance shows association, not causation; and `PageValues` should be checked for real-time availability before deployment.
