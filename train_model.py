"""
train_model.py — Stroke Prediction
------------------------------------
Trains and compares three classifiers (Random Forest, XGBoost, SVM) on the
stroke dataset, then saves the best-performing one (by ROC-AUC) as a single
deployable scikit-learn Pipeline (preprocessing + model bundled together).

Run:  python train_model.py
Outputs:
  model.pkl            -> the best pipeline, ready for the Streamlit app
  comparison.json      -> metrics for all three models (used by the dashboard)
"""

import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not installed — run `pip install xgboost` to include it. "
          "Continuing with Random Forest and SVM only.")

RANDOM_STATE = 42
DATA_PATH = "stroke_data.xlsx"   # rename your uploaded file to this, or edit the path
MODEL_PATH = "model.pkl"
COMPARISON_PATH = "comparison.json"

NUMERIC_FEATURES = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CATEGORICAL_FEATURES = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
TARGET = "stroke"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    df = df.drop_duplicates()
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    return df


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    return metrics, cm


def main():
    df = load_and_clean(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    results = {}
    fitted_pipelines = {}

    # ---------------- Random Forest ----------------
    rf_pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
    ])
    rf_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5],
    }
    rf_search = GridSearchCV(rf_pipeline, rf_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    rf_search.fit(X_train, y_train)
    fitted_pipelines["Random Forest"] = rf_search.best_estimator_
    results["Random Forest"], cm_rf = evaluate("Random Forest", rf_search.best_estimator_, X_test, y_test)

    # ---------------- XGBoost ----------------
    if HAS_XGB:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb_pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", XGBClassifier(
                random_state=RANDOM_STATE, eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
            )),
        ])
        xgb_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1],
        }
        xgb_search = GridSearchCV(xgb_pipeline, xgb_grid, cv=5, scoring="roc_auc", n_jobs=-1)
        xgb_search.fit(X_train, y_train)
        fitted_pipelines["XGBoost"] = xgb_search.best_estimator_
        results["XGBoost"], cm_xgb = evaluate("XGBoost", xgb_search.best_estimator_, X_test, y_test)

    # ---------------- SVM (RBF) ----------------
    svm_pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    svm_grid = {
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", "auto"],
    }
    svm_search = GridSearchCV(svm_pipeline, svm_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    svm_search.fit(X_train, y_train)
    fitted_pipelines["SVM"] = svm_search.best_estimator_
    results["SVM"], cm_svm = evaluate("SVM", svm_search.best_estimator_, X_test, y_test)

    # ---------------- Pick the best model by ROC-AUC ----------------
    best_name = max(results, key=lambda k: results[k]["ROC_AUC"])
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC = {results[best_name]['ROC_AUC']:.4f})")

    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved best pipeline to {MODEL_PATH}")

    # Model-agnostic feature importance (works for RF, XGBoost, and SVM alike)
    print("\nComputing permutation importance for the best model...")
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=10,
        random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
    )
    feature_importance = sorted(
        zip(X_test.columns, perm.importances_mean),
        key=lambda pair: -pair[1]
    )[:10]

    with open(COMPARISON_PATH, "w") as f:
        json.dump({
            "results": results,
            "best_model": best_name,
            "n_samples": len(df),
            "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
            "feature_importance": [[name, float(score)] for name, score in feature_importance],
        }, f, indent=2)
    print(f"Saved comparison metrics to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
