"""Tree-based model comparison for classification and regression."""
import math
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MAX_CLASSES = 20
NOTES = (
    "Single holdout evaluation; missing feature values are imputed inside the training pipeline "
    "(median for numeric, most frequent for categorical). Hyperparameters are sensible baselines, "
    "not exhaustive tuning. Tree models use class weighting for classification; XGBoost/CatBoost do not. "
    "For imbalanced credit/fraud data, inspect class-wise recall, precision, PR-AUC, calibration and "
    "decision costs before choosing a threshold. Feature importance is permutation importance on the holdout set."
)


def _optional_boosters(task, seed):
    """XGBoost / CatBoost, only when the packages are importable."""
    models = {}
    try:
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if task == "classification" else XGBRegressor
        models["XGBoost"] = cls(n_estimators=300, max_depth=4, learning_rate=.05, subsample=.85,
                                colsample_bytree=.85, n_jobs=-1, random_state=seed)
    except Exception:
        pass
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostClassifier if task == "classification" else CatBoostRegressor
        models["CatBoost"] = cls(iterations=300, depth=5, learning_rate=.05, verbose=False,
                                 random_seed=seed, allow_writing_files=False)
    except Exception:
        pass
    return models


def _models(task, seed):
    if task == "classification":
        models = {
            "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
            "Extra Trees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, l2_regularization=1, random_state=seed),
        }
    else:
        models = {
            "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=seed),
            "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            "Extra Trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=.08, l2_regularization=1, random_state=seed),
        }
    models.update(_optional_boosters(task, seed))
    return models


def _prepare_features(X):
    X = X.copy()
    nums = X.select_dtypes(include="number").columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    if nums:
        X[nums] = X[nums].replace([np.inf, -np.inf], np.nan)
    for c in cats:  # mixed-type columns would break the encoders; normalise to str, keep NaN
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v)).astype(object)
    return X, nums, cats


def _preprocessor(nums, cats):
    parts = []
    if nums:
        parts.append(("num", SimpleImputer(strategy="median"), nums))
    if cats:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            # dense output: HistGradientBoosting cannot consume sparse matrices
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False)),
        ]), cats))
    return ColumnTransformer(parts, sparse_threshold=0)


def run_tree_models(df, target, features, task="classification", test_size=.25, seed=42):
    features = list(features)
    if not features:
        raise ValueError("Select at least one feature.")
    if target in features:
        raise ValueError("The target column cannot also be used as a feature.")
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    data = df[features + [target]].dropna(subset=[target])
    X, y = data[features], data[target]
    labels, strat = None, None

    if task == "classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))
        labels = [str(c) for c in encoder.classes_]
        k = len(labels)
        if k < 2:
            raise ValueError("Classification target must contain at least two classes.")
        if k > MAX_CLASSES:
            raise ValueError(f"The target has {k} distinct values, which looks continuous. Choose Regression or a different target.")
        if np.bincount(y).min() >= 2 and math.ceil(len(y) * test_size) >= k:
            strat = y
    else:
        y = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
        keep = y.notna()
        X, y = X.loc[keep], y.loc[keep]

    if len(y) < 30:
        raise ValueError("At least 30 labelled rows are recommended for a meaningful holdout evaluation.")

    X, nums, cats = _prepare_features(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    prep = _preprocessor(nums, cats)

    rows, fitted = [], {}
    for name, model in _models(task, seed).items():
        pipe = Pipeline([("prep", clone(prep)), ("model", model)])
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        elapsed = time.time() - t0
        pred = pipe.predict(Xte)
        if task == "classification":
            auc = np.nan
            try:
                proba = pipe.predict_proba(Xte)
                auc = (roc_auc_score(yte, proba[:, 1]) if len(labels) == 2
                       else roc_auc_score(yte, proba, multi_class="ovr", average="weighted", labels=list(range(len(labels)))))
            except Exception:
                pass
            rows.append({
                "Model": name, "Accuracy": accuracy_score(yte, pred),
                "Precision weighted": precision_score(yte, pred, average="weighted", zero_division=0),
                "Recall weighted": recall_score(yte, pred, average="weighted", zero_division=0),
                "F1 weighted": f1_score(yte, pred, average="weighted", zero_division=0),
                "ROC-AUC": auc, "Fit seconds": elapsed,
            })
        else:
            rows.append({
                "Model": name, "MAE": mean_absolute_error(yte, pred),
                "RMSE": mean_squared_error(yte, pred) ** .5, "R²": r2_score(yte, pred), "Fit seconds": elapsed,
            })
        fitted[name] = (pipe, pred)

    metrics = pd.DataFrame(rows)
    if task == "classification":
        primary = "ROC-AUC" if metrics["ROC-AUC"].notna().all() else "F1 weighted"
        best = metrics.sort_values(primary, ascending=False).iloc[0]["Model"]
    else:
        primary = "RMSE"
        best = metrics.sort_values(primary).iloc[0]["Model"]
    pipe, pred = fitted[best]

    confusion = None
    if task == "classification":
        confusion = pd.DataFrame(
            confusion_matrix(yte, pred, labels=list(range(len(labels)))),
            index=[f"Actual {c}" for c in labels], columns=[f"Predicted {c}" for c in labels])

    importance = None
    try:
        scoring = "f1_weighted" if task == "classification" else "neg_root_mean_squared_error"
        pi = permutation_importance(pipe, Xte, yte, n_repeats=5, random_state=seed, scoring=scoring, n_jobs=1)
        importance = (pd.DataFrame({"Feature": features, "Importance": pi.importances_mean, "Std": pi.importances_std})
                      .sort_values("Importance", ascending=False).head(30).reset_index(drop=True))
    except Exception:
        pass

    return {"metrics": metrics, "best_model": best, "primary_metric": primary, "importance": importance,
            "confusion": confusion, "notes": NOTES, "task": task, "n_train": len(ytr), "n_test": len(yte)}
