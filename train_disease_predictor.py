import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"

SYMPTOMS = [
    "fever",
    "cough",
    "chest_pain",
    "shortness_of_breath",
    "headache",
    "nausea",
    "fatigue",
    "dizziness",
    "sore_throat",
    "joint_pain",
]


def generate_dataset(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    data = {
        "age": rng.integers(18, 85, size=n_samples),
        "blood_pressure": rng.integers(90, 180, size=n_samples),
        "sugar_level": rng.integers(70, 260, size=n_samples),
        "test_report": rng.integers(0, 100, size=n_samples),
        "medical_history": rng.integers(0, 2, size=n_samples),
        "family_history": rng.integers(0, 2, size=n_samples),
    }

    for symptom in SYMPTOMS:
        data[symptom] = rng.integers(0, 2, size=n_samples)

    disease = []
    for i in range(n_samples):
        score = 0
        if data["age"][i] > 60:
            score += 1
        if data["blood_pressure"][i] > 145:
            score += 2
        if data["sugar_level"][i] > 180:
            score += 2
        if data["test_report"][i] > 70:
            score += 1
        if data["medical_history"][i] == 1:
            score += 2
        if data["family_history"][i] == 1:
            score += 1

        if data["chest_pain"][i] == 1 and data["shortness_of_breath"][i] == 1:
            score += 3
        if data["sugar_level"][i] > 140 and data["fatigue"][i] == 1:
            score += 2
        if data["cough"][i] == 1 and data["fatigue"][i] == 1 and data["sore_throat"][i] == 1:
            score += 1
        if data["joint_pain"][i] == 1 and data["fever"][i] == 1 and data["dizziness"][i] == 1:
            score += 1

        if score >= 8:
            disease.append("Heart Disease")
        elif score >= 6:
            disease.append("Diabetes")
        elif score >= 4:
            disease.append("Breast Cancer")
        else:
            disease.append("Healthy")

    data["disease"] = disease
    return pd.DataFrame(data)


def build_model(name: str):
    if name == "SVM":
        return Pipeline([
            ("preprocess", ColumnTransformer([
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), ["age", "blood_pressure", "sugar_level", "test_report", "medical_history", "family_history"]),
                ("symptom", OneHotEncoder(handle_unknown="ignore"), SYMPTOMS),
            ])),
            ("clf", SVC(kernel="rbf", class_weight="balanced", C=2.0, gamma="scale")),
        ])

    if name == "Logistic Regression":
        return Pipeline([
            ("preprocess", ColumnTransformer([
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age", "blood_pressure", "sugar_level", "test_report", "medical_history", "family_history"]),
                ("symptom", OneHotEncoder(handle_unknown="ignore"), SYMPTOMS),
            ])),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ])

    if name == "Random Forest":
        return Pipeline([
            ("preprocess", ColumnTransformer([
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), ["age", "blood_pressure", "sugar_level", "test_report", "medical_history", "family_history"]),
                ("symptom", OneHotEncoder(handle_unknown="ignore"), SYMPTOMS),
            ])),
            ("clf", RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced_subsample")),
        ])

    raise ValueError(f"Unsupported model: {name}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset()
    dataset_path = DATA_DIR / "medical_dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    X = dataset.drop(columns=["disease"])
    y = dataset["disease"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.22, random_state=42, stratify=y)

    models = ["SVM", "Logistic Regression", "Random Forest"]
    results = {}
    best_score = -1.0
    best_model_name = ""
    best_model = None

    for model_name in models:
        pipe = build_model(model_name)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "report": classification_report(y_test, pred, zero_division=0),
        }

        results[model_name] = metrics
        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_model_name = model_name
            best_model = pipe

    if best_model is None:
        raise RuntimeError("No valid model was trained.")

    joblib.dump(best_model, MODEL_DIR / "best_disease_model.joblib")
    with (REPORT_DIR / "model_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    summary = {
        "best_model": best_model_name,
        "best_f1": round(best_score, 4),
        "dataset_path": str(dataset_path),
        "model_path": str(MODEL_DIR / "best_disease_model.joblib"),
        "results": results,
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
