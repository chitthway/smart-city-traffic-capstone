import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASE_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_rush_hour",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main_code",
    "is_severe_weather",
    "is_low_visibility",
    "is_risky_weather",
]


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    weather_ohe_cols = sorted(
        [c for c in df.columns if c.startswith("weather_") and c != "weather_main_code"]
    )
    candidate_cols = [c for c in BASE_FEATURES if c in df.columns] + weather_ohe_cols
    missing_base = [c for c in BASE_FEATURES if c not in df.columns]
    if missing_base:
        logger.warning(f"Missing expected base features: {missing_base}")

    raw_X = df[candidate_cols].copy()

    # Convert string/object/category columns safely so StandardScaler never receives text
    non_numeric_cols = [
        c
        for c in raw_X.columns
        if not pd.api.types.is_numeric_dtype(raw_X[c])
    ]
    if non_numeric_cols:
        logger.warning(
            f"Encoding non-numeric columns in feature set: {non_numeric_cols}"
        )
        encoded_parts = []
        for col in raw_X.columns:
            if col in non_numeric_cols:
                as_str = raw_X[col].fillna("missing").astype(str)
                dummies = pd.get_dummies(as_str, prefix=col, drop_first=True, dtype=float)
                encoded_parts.append(dummies)
            else:
                encoded_parts.append(
                    pd.to_numeric(raw_X[col], errors="coerce").to_frame(name=col)
                )
        X = pd.concat(encoded_parts, axis=1)
    else:
        X = raw_X.apply(pd.to_numeric, errors="coerce")

    X = X.fillna(0.0)
    feature_cols = list(X.columns)
    return X, feature_cols


def evaluate_classification(
    y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        logger.warning("Only one class present in y_true; ROC AUC set to None.")
        metrics["roc_auc"] = None
    return metrics


def evaluate_regression(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_save_models(data_path: Path, models_dir: Path, outputs_dir: Path) -> dict:
    logger.info(f"Loading prepared traffic dataset from: {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset with shape {df.shape}.")

    X, feature_cols = build_feature_matrix(df)
    logger.info(f"Using {len(feature_cols)} numeric common engineered features.")

    y_cls = pd.to_numeric(df["high_risk"], errors="coerce").fillna(0).astype(int)
    y_reg = pd.to_numeric(df["traffic_volume"], errors="coerce").fillna(0.0).astype(float)

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=0.2,
        shuffle=False,
    )
    logger.info(
        f"Split data into train ({len(X_train)} rows) and test ({len(X_test)} rows)."
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "feature_columns": feature_cols,
        "classification": {},
        "regression": {},
    }

    # Classification 1: Baseline Logistic Regression
    logger.info("Training Classification baseline: Logistic Regression...")
    logreg_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )
    logreg_clf.fit(X_train, y_cls_train)
    cls_lr_pred = logreg_clf.predict(X_test)
    cls_lr_prob = logreg_clf.predict_proba(X_test)[:, 1]
    results["classification"]["logistic_regression"] = evaluate_classification(
        y_cls_test, cls_lr_pred, cls_lr_prob
    )
    lr_clf_path = models_dir / "clf_logistic_regression.joblib"
    joblib.dump(logreg_clf, lr_clf_path)
    logger.info(f"Saved Logistic Regression classifier immediately to: {lr_clf_path}")

    # Classification 2: Tree-Based Ensemble Random Forest Classifier
    logger.info("Training Classification ensemble: Random Forest Classifier...")
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=5,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=42,
    )
    rf_clf.fit(X_train, y_cls_train)
    cls_rf_pred = rf_clf.predict(X_test)
    cls_rf_prob = rf_clf.predict_proba(X_test)[:, 1]
    results["classification"]["random_forest_classifier"] = evaluate_classification(
        y_cls_test, cls_rf_pred, cls_rf_prob
    )
    rf_clf_path = models_dir / "clf_random_forest.joblib"
    joblib.dump(rf_clf, rf_clf_path)
    logger.info(f"Saved Random Forest classifier immediately to: {rf_clf_path}")

    # Regression 1: Baseline Ridge Regression
    logger.info("Training Regression baseline: Ridge Regression...")
    ridge_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]
    )
    ridge_reg.fit(X_train, y_reg_train)
    reg_ridge_pred = ridge_reg.predict(X_test)
    results["regression"]["ridge_regression"] = evaluate_regression(
        y_reg_test, reg_ridge_pred
    )
    ridge_reg_path = models_dir / "reg_ridge.joblib"
    joblib.dump(ridge_reg, ridge_reg_path)
    logger.info(f"Saved Ridge regressor immediately to: {ridge_reg_path}")

    # Regression 2: Tree-Based Ensemble Random Forest Regressor
    logger.info("Training Regression ensemble: Random Forest Regressor...")
    rf_reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    rf_reg.fit(X_train, y_reg_train)
    reg_rf_pred = rf_reg.predict(X_test)
    results["regression"]["random_forest_regressor"] = evaluate_regression(
        y_reg_test, reg_rf_pred
    )
    rf_reg_path = models_dir / "reg_random_forest.joblib"
    joblib.dump(rf_reg, rf_reg_path)
    logger.info(f"Saved Random Forest regressor immediately to: {rf_reg_path}")

    # Save feature columns and metrics immediately
    features_path = models_dir / "feature_columns.json"
    features_path.write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    logger.info(f"Saved feature columns immediately to: {features_path}")

    metrics_path = outputs_dir / "task1_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"Saved Task 1 metrics immediately to: {metrics_path}")

    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    train_and_save_models(
        data_path=root / "data" / "processed" / "prepared_traffic_data.csv",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
    )
