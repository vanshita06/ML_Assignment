
# ML Assignment 2 – Student Productivity Classification & Streamlit App

## a. Problem Statement

This project implements a machine learning workflow for classification of student productivity using the **ultimate_student_productivity_dataset_5000.csv** dataset. Six classification models are trained and evaluated, and a Streamlit app allows users to upload test data, select a model, and view evaluation metrics.

---


## b. Dataset Description

- **Source:** Kaggle (ultimate_student_productivity_dataset_5000.csv)
-- **Task:** Classification — predicting part_time_job (binary classification: 0 = No, 1 = Yes).
- **Features:** 21 input columns:
	- **Numeric:** age, study_hours, self_study_hours, online_classes_hours, social_media_hours, gaming_hours, sleep_hours, screen_time_hours, exercise_minutes, caffeine_intake_mg, mental_health_score, focus_index, burnout_level, productivity_score, exam_score
	- **Categorical:** gender, part_time_job, upcoming_deadline, internet_quality
- **Target:** part_time_job
- **Instances:** 5,000 samples
- **Preprocessing:** Train–test split, scaling numeric features, encoding categorical features as needed.

---

## c. Models Used & Metrics

Comparison table of evaluation metrics for all 6 models (on the same dataset):

| ML Model Name        | Accuracy |   AUC   | Precision | Recall  |   F1   |   MCC   |
|----------------------|---------|--------|-----------|--------|--------|--------|
| Logistic Regression  | 0.4710  | 0.4665 | 0.4710    | 0.4710 | 0.4695 | -0.0577 |
| Decision Tree        | 0.4810  | 0.4812 | 0.4811    | 0.4810 | 0.4807 | -0.0377 |
| kNN                  | 0.5060  | 0.5075 | 0.5062    | 0.5060 | 0.5057 |  0.0123 |
| Naive Bayes          | 0.4790  | 0.4806 | 0.4790    | 0.4790 | 0.4769 | -0.0416 |
| Random Forest        | 0.4750  | 0.4667 | 0.4751    | 0.4750 | 0.4745 | -0.0497 |
| XGBoost              | 0.4920  | 0.4926 | 0.4920    | 0.4920 | 0.4920 | -0.0161 |

---

### Observations on Model Performance

| ML Model Name        | Observation about model performance |
|----------------------|-------------------------------------|
| Logistic Regression  | Lowest performance, negative MCC, limited predictive power |
| Decision Tree        | Best accuracy and MCC, but still low overall performance |
| kNN                  | Moderate performance, slightly better precision than recall |
| Naive Bayes          | Similar to kNN, balanced precision and recall, low MCC |
| Random Forest        | Comparable to Naive Bayes, no significant improvement |
| XGBoost              | Similar to Random Forest, marginally lowest MCC |

---

## Repository Structure

```
ML Dataset/
├── ultimate_student_productivity_dataset_5000.csv   # Dataset
├── app.py                                          # Streamlit app
├── requirements.txt
├── README.md
└── model/
	 ├── model_metrics.csv                           # Metrics for all models
     preprocessors
```

---

## How to Run

1. **Place ultimate_student_productivity_dataset_5000.csv** in the project root (same folder as `app.py`).
2. **Install dependencies:**  
	`pip install -r requirements.txt`
3. **Run the Streamlit app:**  
	`streamlit run app.py`
4. **Use the app:**  
	Upload a test CSV with the same feature columns as the training dataset. Select a model from the dropdown to see metrics, confusion matrix, and classification report.

---

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (include dataset if allowed, or ensure `model_metrics.csv` and any saved models are committed).
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud), sign in with GitHub.
3. New App → select this repository, branch `main`, main file `app.py` → Deploy.
4. The deployed app needs the metrics and saved models to run.
