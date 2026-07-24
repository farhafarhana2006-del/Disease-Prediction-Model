# Project Report: Disease Prediction from Medical Data

## 1. Problem Statement

Healthcare institutions need early, reliable disease detection using patient records and symptoms. A machine learning-based decision system can support faster triage and screening.

## 2. Project Goal

Create a machine learning solution that predicts disease categories based on:

- symptoms
- age
- blood pressure
- sugar level
- medical history
- test report score

## 3. Methodology

1. Prepare a structured medical dataset with representative patient features.
2. Divide the data into training and testing sets.
3. Train three classifiers:
   - SVM
   - Logistic Regression
   - Random Forest
4. Compare metrics such as accuracy, precision, recall, and F1 score.
5. Save the best-performing model for reuse.

## 4. Results

The training script compares the models automatically and stores the outcome in `reports/model_results.json`.

## 5. Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- joblib

## 6. Conclusion

The project provides an end-to-end disease-prediction pipeline suitable for educational and demo purposes. It showcases how medical data can be transformed into a practical classification workflow.
