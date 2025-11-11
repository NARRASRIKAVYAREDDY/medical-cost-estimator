import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score

from .utils import (
    load_data,
    clean_data,
    split_features_target,
    build_preprocessor,
    train_val_split,
)

RAW_PATH = "data/raw/medical_costs.csv"
PROCESSED_PATH = "data/processed/medical_costs_clean.csv"
MODEL_PATH = "models/medical_cost_model.joblib"
METRICS_PATH = "reports/metrics.json"
FEAT_IMP_PATH = "reports/feature_importance.csv"

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"{RAW_PATH} not found. Add your dataset first.")

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = load_data(RAW_PATH)
    df = clean_data(df)
    df.to_csv(PROCESSED_PATH, index=False)

    X, y = split_features_target(df)
    preprocessor = build_preprocessor(X)

    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", rf),
        ]
    )

    # Cross-validation for robustness
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

    print(f"CV R^2: mean={cv_scores.mean():.4f}, std={cv_scores.std():.4f}")

    # Train/validation split for hold-out evaluation
    X_train, X_val, y_train, y_val = train_val_split(X, y)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    mae = mean_absolute_error(y_val, y_pred)
    rmse = mean_squared_error(y_val, y_pred, squared=False)
    r2 = r2_score(y_val, y_pred)

    print(f"Hold-out MAE:  {mae:.4f}")
    print(f"Hold-out RMSE: {rmse:.4f}")
    print(f"Hold-out R^2:  {r2:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"✅ Saved model to {MODEL_PATH}")

    # Feature importances (best-effort mapping)
    pre = model.named_steps["preprocessor"]
    reg = model.named_steps["regressor"]

    num_features = pre.transformers_[0][2]
    cat_features = pre.transformers_[1][2]
    ohe = pre.transformers_[1][1].named_steps["onehot"]
    cat_feature_names = ohe.get_feature_names_out(cat_features) if len(cat_features) > 0 else []
    all_features = list(num_features) + list(cat_feature_names)

    importances = getattr(reg, "feature_importances_", None)
    if importances is not None and len(importances) == len(all_features):
        fi_df = pd.DataFrame({"feature": all_features, "importance": importances}).sort_values(
            "importance", ascending=False
        )
        fi_df.to_csv(FEAT_IMP_PATH, index=False)
        print(f"✅ Saved feature importances to {FEAT_IMP_PATH}")
    else:
        print("⚠️ Skipped feature importance export (shape mismatch).")

    metrics = {
        "cv_r2_mean": float(cv_scores.mean()),
        "cv_r2_std": float(cv_scores.std()),
        "holdout_mae": float(mae),
        "holdout_rmse": float(rmse),
        "holdout_r2": float(r2),
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✅ Saved metrics to {METRICS_PATH}")

if __name__ == "__main__":
    main()
