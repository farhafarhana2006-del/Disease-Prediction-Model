import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_disease_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict disease from patient medical features.")
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--blood-pressure", type=int, required=True)
    parser.add_argument("--sugar-level", type=int, required=True)
    parser.add_argument("--test-report", type=int, required=True)
    parser.add_argument("--medical-history", type=int, choices=[0, 1], required=True)
    parser.add_argument("--family-history", type=int, choices=[0, 1], required=True)
    parser.add_argument("--fever", type=int, choices=[0, 1], required=True)
    parser.add_argument("--cough", type=int, choices=[0, 1], required=True)
    parser.add_argument("--chest-pain", type=int, choices=[0, 1], required=True)
    parser.add_argument("--shortness-of-breath", type=int, choices=[0, 1], required=True)
    parser.add_argument("--headache", type=int, choices=[0, 1], required=True)
    parser.add_argument("--nausea", type=int, choices=[0, 1], required=True)
    parser.add_argument("--fatigue", type=int, choices=[0, 1], required=True)
    parser.add_argument("--dizziness", type=int, choices=[0, 1], required=True)
    parser.add_argument("--sore-throat", type=int, choices=[0, 1], required=True)
    parser.add_argument("--joint-pain", type=int, choices=[0, 1], required=True)

    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    input_frame = pd.DataFrame([
        {
            "age": args.age,
            "blood_pressure": args.blood_pressure,
            "sugar_level": args.sugar_level,
            "test_report": args.test_report,
            "medical_history": args.medical_history,
            "family_history": args.family_history,
            "fever": args.fever,
            "cough": args.cough,
            "chest_pain": args.chest_pain,
            "shortness_of_breath": args.shortness_of_breath,
            "headache": args.headache,
            "nausea": args.nausea,
            "fatigue": args.fatigue,
            "dizziness": args.dizziness,
            "sore_throat": args.sore_throat,
            "joint_pain": args.joint_pain,
        }
    ])

    pred = model.predict(input_frame)[0]
    print(json.dumps({"predicted_disease": pred}, indent=2))


if __name__ == "__main__":
    main()
