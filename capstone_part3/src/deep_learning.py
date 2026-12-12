import json
import logging
import os
from pathlib import Path

# Reduce verbose TensorFlow C++ logs while keeping Python logging clear
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

FEATURE_CANDIDATES = [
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
    "traffic_volume",
]


def build_sequences(
    X_scaled: np.ndarray, y_scaled: np.ndarray, seq_len: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(seq_len, len(X_scaled)):
        xs.append(X_scaled[i - seq_len : i])
        ys.append(y_scaled[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_task3_deep_learning(
    data_path: Path,
    models_dir: Path,
    outputs_dir: Path,
    mlflow_dir: Path,
    seq_len: int = 12,
    epochs: int = 8,
    batch_size: int = 128,
) -> dict:
    tf.keras.utils.set_random_seed(42)
    np.random.seed(42)

    logger.info(f"Loading dataset for Task 3 from: {data_path}")
    df = pd.read_csv(data_path)
    initial_rows = len(df)

    if "traffic_volume" not in df.columns:
        raise ValueError("Target column 'traffic_volume' not found in dataset.")

    available_cols = [c for c in FEATURE_CANDIDATES if c in df.columns]
    if "traffic_volume" not in available_cols:
        available_cols.append("traffic_volume")

    work_df = df[available_cols].apply(pd.to_numeric, errors="coerce")
    null_rows = int(work_df.isna().any(axis=1).sum())
    if null_rows > 0:
        logger.warning(
            f"Dropping {null_rows} rows containing missing/non-numeric values out of {initial_rows}."
        )
        work_df = work_df.dropna().reset_index(drop=True)
    else:
        work_df = work_df.reset_index(drop=True)

    # Cap extreme traffic_volume outliers at 99.9th percentile if present
    q999 = float(work_df["traffic_volume"].quantile(0.999))
    capped_count = int((work_df["traffic_volume"] > q999).sum())
    if capped_count > 0:
        logger.warning(
            f"Capping {capped_count} extreme traffic_volume rows above 99.9th percentile ({q999:.1f})."
        )
        work_df["traffic_volume"] = work_df["traffic_volume"].clip(upper=q999)

    feature_cols = [c for c in available_cols if c != "traffic_volume"]
    X_raw = work_df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = work_df["traffic_volume"].to_numpy(dtype=np.float32)

    # Chronological 80/20 split to prevent data leakage
    split_idx = int(len(work_df) * 0.8)
    if split_idx <= seq_len + 10:
        raise ValueError("Dataset too short for chronological split and sequence window.")

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_scaled = x_scaler.fit_transform(X_raw[:split_idx])
    X_test_scaled = x_scaler.transform(X_raw[split_idx:])

    y_train_scaled = y_scaler.fit_transform(y_raw[:split_idx].reshape(-1, 1)).ravel()
    y_test_scaled = y_scaler.transform(y_raw[split_idx:].reshape(-1, 1)).ravel()

    X_train_seq, y_train_seq = build_sequences(X_train_scaled, y_train_scaled, seq_len=seq_len)
    X_test_seq, y_test_seq = build_sequences(X_test_scaled, y_test_scaled, seq_len=seq_len)

    logger.info(
        f"Built LSTM sequences (seq_len={seq_len}): X_train_seq={X_train_seq.shape}, X_test_seq={X_test_seq.shape}"
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    mlflow_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(mlflow_dir.as_uri())
    mlflow.set_experiment("capstone_part3_traffic_dl")

    with mlflow.start_run(run_name="lstm_traffic_demand_shap"):
        model = keras.Sequential(
            [
                layers.Input(shape=(seq_len, len(feature_cols))),
                layers.LSTM(64, return_sequences=False),
                layers.Dropout(0.2),
                layers.Dense(32, activation="relu"),
                layers.Dense(1),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="mse",
            metrics=["mae"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ]

        logger.info(
            f"Training LSTM model for up to {epochs} epochs (batch_size={batch_size})..."
        )
        history = model.fit(
            X_train_seq,
            y_train_seq,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        y_pred_scaled = model.predict(X_test_seq, verbose=0).ravel()
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_true = y_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).ravel()

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))

        logger.info(
            f"LSTM Test Metrics -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}"
        )

        # SHAP explainability on flattened sequence features (last step & lagged steps aggregated by feature)
        logger.info("Computing SHAP feature importance for LSTM predictions...")
        rng = np.random.default_rng(42)
        bg_count = min(60, len(X_train_seq))
        exp_count = min(120, len(X_test_seq))

        bg_idx = rng.choice(len(X_train_seq), size=bg_count, replace=False)
        exp_idx = rng.choice(len(X_test_seq), size=exp_count, replace=False)

        X_bg_flat = X_train_seq[bg_idx].reshape(bg_count, -1)
        X_exp_flat = X_test_seq[exp_idx].reshape(exp_count, -1)

        def predict_from_flat(flat_arr: np.ndarray) -> np.ndarray:
            seq_arr = flat_arr.reshape(-1, seq_len, len(feature_cols)).astype(np.float32)
            pred_s = model.predict(seq_arr, verbose=0).ravel()
            return y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()

        explainer = shap.KernelExplainer(predict_from_flat, X_bg_flat)
        shap_vals_flat = explainer.shap_values(X_exp_flat, nsamples=100, silent=True)
        shap_vals_arr = np.asarray(shap_vals_flat)
        if shap_vals_arr.ndim == 3:
            shap_vals_arr = shap_vals_arr[0]

        # Reshape back to (n_samples, seq_len, n_features) and average |SHAP| across time steps & samples
        shap_3d = np.abs(shap_vals_arr.reshape(exp_count, seq_len, len(feature_cols)))
        mean_abs_shap_by_feature = shap_3d.mean(axis=(0, 1))

        shap_df = pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": np.round(mean_abs_shap_by_feature.astype(float), 4),
            }
        ).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        shap_csv_path = outputs_dir / "task3_shap_importance.csv"
        shap_df.to_csv(shap_csv_path, index=False)
        logger.info(f"Saved SHAP feature importance CSV immediately to: {shap_csv_path}")

        model_path = models_dir / "lstm_traffic_model.keras"
        model.save(model_path)
        logger.info(f"Saved LSTM model immediately to: {model_path}")

        scaler_bundle_path = models_dir / "lstm_scalers.joblib"
        import joblib

        joblib.dump(
            {
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
                "feature_cols": feature_cols,
                "seq_len": seq_len,
            },
            scaler_bundle_path,
        )
        logger.info(f"Saved LSTM scalers bundle immediately to: {scaler_bundle_path}")

        metrics_summary = {
            "model_type": "LSTM",
            "seq_len": int(seq_len),
            "epochs_completed": int(len(history.history["loss"])),
            "test_mae": round(mae, 4),
            "test_rmse": round(rmse, 4),
            "test_r2": round(r2, 4),
            "top_shap_features": shap_df.head(10).to_dict(orient="records"),
        }

        mlflow.log_params(
            {
                "model_type": "LSTM",
                "seq_len": seq_len,
                "epochs_requested": epochs,
                "epochs_completed": len(history.history["loss"]),
                "batch_size": batch_size,
                "num_features": len(feature_cols),
            }
        )
        mlflow.log_metrics(
            {
                "test_mae": mae,
                "test_rmse": rmse,
                "test_r2": r2,
            }
        )
        mlflow.log_artifact(str(shap_csv_path))

        summary_path = outputs_dir / "task3_deep_learning.json"
        summary_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
        logger.info(f"Saved Task 3 summary JSON immediately to: {summary_path}")

        return metrics_summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_task3_deep_learning(
        data_path=root / "data" / "processed" / "prepared_traffic_data.csv",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
        mlflow_dir=root / "mlflow",
    )
