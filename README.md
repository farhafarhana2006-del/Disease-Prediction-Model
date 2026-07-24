# Disease Prediction from Medical Data

This project demonstrates a machine learning workflow for disease prediction using patient symptoms and clinical indicators.

## Objective

Train and compare multiple classification models to predict likely disease categories from structured medical records.

## Included models

- Support Vector Machine (SVM)
- Logistic Regression
- Random Forest

## Project structure

- `src/train_disease_predictor.py` — generates a synthetic medical dataset, trains the models, and saves the best classifier.
- `src/predict_disease.py` — command-line prediction entry point for a single patient record.
- `data/medical_dataset.csv` — generated dataset used for training.
- `models/best_disease_model.joblib` — exported trained model.
- `reports/model_results.json` — evaluation metrics for the compared classifiers.

## Run the training pipeline

```bash
python src/train_disease_predictor.py
```

## Run a prediction

```bash
python src/predict_disease.py --age 57 --blood-pressure 150 --sugar-level 190 --test-report 72 --medical-history 1 --family-history 1 --fever 1 --cough 0 --chest-pain 1 --shortness-of-breath 1 --headache 0 --nausea 0 --fatigue 1 --dizziness 0 --sore-throat 0 --joint-pain 0
```

## Notes

The dataset is synthetic so the project remains fully runnable in offline environments without additional downloads. The workflow reflects the real medical ML pipeline: data generation, preprocessing, model comparison, and prediction.
