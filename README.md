# 🔍 Crime Cast: Crime Category Prediction

> A machine learning solution for predicting crime categories from LAPD incident data, developed for the **Crime Cast – Forecasting Crime Categories** Kaggle competition (May–Aug 2024).


## Overview

This project tackles the challenge of predicting crime categories from real-world LAPD (Los Angeles Police Department) crime incident records. By analyzing spatial, temporal, and demographic features of each incident, a machine learning classifier is trained to forecast the type of crime that occurred.

The solution was developed as part of a Kaggle competition evaluated on **accuracy score**.

---

## Problem Statement

Given information about a crime incident — including its location, time, victim demographics, weapon used, and other contextual factors — predict the **crime category** it belongs to.

This is a **multi-class classification** problem where each incident must be assigned to one of several predefined crime categories.

---

## Dataset Description

The dataset contains crime incident records from the LAPD. Three files are provided:

| File | Description |
|---|---|
| `train.csv` | Training data with all features and the target variable `Crime_Category` |
| `test.csv` | Test data with the same features but without the target variable |
| `sample_submission.csv` | Sample submission file in the required format |

### Column Reference

| Column | Description |
|---|---|
| `Location` | Street address of the crime incident |
| `Cross_Street` | Cross street of the rounded address |
| `Latitude` | Latitude coordinate of the incident |
| `Longitude` | Longitude coordinate of the incident |
| `Date_Reported` | Date the incident was reported |
| `Date_Occurred` | Date the incident occurred |
| `Time_Occurred` | Time of the incident (24-hour military format) |
| `Area_ID` | LAPD Geographic Area number |
| `Area_Name` | Name of the LAPD Geographic Area |
| `Reporting_District_no` | Reporting district number |
| `Part 1-2` | Crime classification (Part 1 = serious crimes, Part 2 = less serious) |
| `Modus_Operandi` | Activities associated with the suspect |
| `Victim_Age` | Age of the victim |
| `Victim_Sex` | Gender of the victim |
| `Victim_Descent` | Descent/ethnicity code of the victim |
| `Premise_Code` | Numeric code for the location type |
| `Premise_Description` | Description of the premise code |
| `Weapon_Used_Code` | Numeric code for the weapon used |
| `Weapon_Description` | Description of the weapon |
| `Status` | Case status code |
| `Status_Description` | Description of the status code |
| `Crime_Category` | **Target variable** — the category of the crime |

---

## Project Structure

```
.
├── notebook.ipynb               # Main analysis and modeling notebook
└── README.md
```

---

## Methodology

### Data Preprocessing

Several columns were dropped due to high cardinality, redundancy, or irrelevance to the model:

`Location`, `Cross_Street`, `Reporting_District_no`, `Date_Reported`, `Date_Occurred`, `Time_Occurred`, `Area_Name`, `Victim_Descent`, `Premise_Description`, `Weapon_Description`, `Status`, `Status_Description`

**Missing value handling:**

- **Latitude / Longitude:** Rows with a `(0, 0)` coordinate (indicating missing/erroneous GPS data) were replaced with the column mean computed from valid non-zero records.
- **Modus_Operandi:** Null values filled with the mode. Values were then tokenized (split into lists) for encoding.
- **Victim_Age:** Zero and negative values treated as missing and replaced with the column mean.
- **Victim_Sex:** Nulls filled with the mode. Rare/ambiguous codes (`X`, `H`) were grouped into an `Others` category.
- **Weapon_Used_Code:** Nulls filled with the mode.

Duplicate rows were removed and the index was reset after deduplication.

### Feature Engineering

- **Modus_Operandi** was tokenized and encoded via a multi-label binarizer or similar column transformer to capture the multiple activities listed per incident.
- **Victim_Sex** was label-encoded after grouping rare values.
- **Remaining categorical columns** were encoded using a `ColumnTransformer` pipeline to prepare all features for tree-based and distance-based models.
- **Target variable** (`Crime_Category`) was label-encoded using `LabelEncoder`.

### Modeling

A train/validation split was used throughout to evaluate model generalization before final test predictions. The following classifiers were trained and compared:

| Model | Notes |
|---|---|
| Decision Tree | Baseline tree model |
| Support Vector Machine (SVM) | Linear kernel |
| K-Nearest Neighbors (KNN) | Distance-based |
| MLP Classifier | Multi-layer perceptron neural network |
| Random Forest | Ensemble of decision trees |
| **XGBoost (XGBClassifier)** | **Final chosen model** |

**Final XGBoost hyperparameters:**
```python
XGBClassifier(
    colsample_bylevel=0.5,
    colsample_bytree=0.5,
    gamma=0.3,
    learning_rate=0.1,
    max_depth=0,
    n_estimators=500
)
```

Hyperparameter tuning was explored via `GridSearchCV` (commented out in the notebook for efficiency), and the best parameters were applied to the final model.

**Class imbalance** was investigated using SMOTE and Random Oversampling, though the standard XGBoost model without resampling yielded the best generalization.

---

## Model Evaluation Summary

| Model | Train Accuracy | Validation Accuracy | Selected? |
|---|---|---|---|
| Decision Tree | 100.00% | 92.52% | ❌ Overfits |
| SVM | 96.33% | 94.88% | ❌ Lower accuracy |
| KNN | 92.89% | 90.47% | ❌ Lower accuracy |
| MLP Classifier | 99.39% | 94.32% | ❌ Potential overfitting |
| Random Forest | 100.00% | 95.36% | ❌ Slightly lower generalization |
| **XGBoost** | **99.38%** | **96.01%** | ✅ **Best model** |

**XGBoost was selected** for its highest validation accuracy, controlled overfitting, and efficient handling of this dataset's complexity.

---

## Results

| Dataset | Accuracy |
|---|---|
| Training | 99.38% |
| Validation | 96.01% |
| Test (Kaggle submission) | **95.50%** |


*Competition period: May 16, 2024 – August 10, 2024 | Evaluation metric: Accuracy Score*
