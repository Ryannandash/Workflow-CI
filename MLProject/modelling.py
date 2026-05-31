"""
modelling.py
============
Script training model untuk MLflow Project.
Dijalankan otomatis oleh GitHub Actions CI workflow.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import json
import os
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# PARAMETER (bisa dioverride via MLflow Project)
# ─────────────────────────────────────────────
N_ESTIMATORS      = int(sys.argv[1])   if len(sys.argv) > 1 else 200
MAX_DEPTH         = int(sys.argv[2])   if len(sys.argv) > 2 else 10
MIN_SAMPLES_SPLIT = int(sys.argv[3])   if len(sys.argv) > 3 else 2

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "dataset_preprocessing.csv")
df = pd.read_csv(DATA_PATH)

TARGET   = "Price (in USD)"
FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"[DATA] Train: {X_train.shape}, Test: {X_test.shape}")

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
with mlflow.start_run():

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # ── Metrik ──
    mae   = mean_absolute_error(y_test, y_pred)
    mse   = mean_squared_error(y_test, y_pred)
    rmse  = np.sqrt(mse)
    r2    = r2_score(y_test, y_pred)
    mape  = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-9))) * 100
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

    print(f"[METRICS] MAE={mae:.2f} | RMSE={rmse:.2f} | R²={r2:.4f} | MAPE={mape:.2f}%")

    # ── Log Parameter ──
    mlflow.log_param("n_estimators",      N_ESTIMATORS)
    mlflow.log_param("max_depth",         MAX_DEPTH)
    mlflow.log_param("min_samples_split", MIN_SAMPLES_SPLIT)
    mlflow.log_param("test_size",         0.2)
    mlflow.log_param("random_state",      42)

    # ── Log Metrik ──
    mlflow.log_metric("mae",        mae)
    mlflow.log_metric("mse",        mse)
    mlflow.log_metric("rmse",       rmse)
    mlflow.log_metric("r2_score",   r2)
    mlflow.log_metric("mape",       mape)
    mlflow.log_metric("cv_r2_mean", float(cv_scores.mean()))
    mlflow.log_metric("cv_r2_std",  float(cv_scores.std()))

    # ── Artefak: Feature Importance ──
    os.makedirs("artifacts", exist_ok=True)
    importances = model.feature_importances_
    feat_df = pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values("importance", ascending=True)
    plt.figure(figsize=(10, 6))
    plt.barh(feat_df["feature"], feat_df["importance"], color="steelblue")
    plt.title("Feature Importance")
    plt.tight_layout()
    fi_path = "artifacts/feature_importance.png"
    plt.savefig(fi_path, dpi=150)
    plt.close()
    mlflow.log_artifact(fi_path)

    # ── Artefak: Actual vs Predicted ──
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color="coral", edgecolors="k", linewidths=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--", lw=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    avp_path = "artifacts/actual_vs_predicted.png"
    plt.savefig(avp_path, dpi=150)
    plt.close()
    mlflow.log_artifact(avp_path)

    # ── Artefak: metric_info.json ──
    metric_info = {
        "mae": round(mae, 4), "mse": round(mse, 4),
        "rmse": round(rmse, 4), "r2": round(r2, 4),
        "mape": round(mape, 4),
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std":  round(float(cv_scores.std()), 4),
    }
    mi_path = "artifacts/metric_info.json"
    with open(mi_path, "w") as f:
        json.dump(metric_info, f, indent=4)
    mlflow.log_artifact(mi_path)

    # ── Log Model ──
    mlflow.sklearn.log_model(model, artifact_path="model")

    print(f"[MLFLOW] Run selesai. Run ID: {mlflow.active_run().info.run_id}")
    print("[DONE] Training dan logging berhasil!")
