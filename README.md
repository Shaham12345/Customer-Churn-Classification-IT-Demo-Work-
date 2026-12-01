# Customer Churn Classification

## 1. Project Overview

This project implements a simple machine learning classification model to predict whether a customer is likely to leave a service.

The project uses synthetic CSV data and Logistic Regression.

## 2. Project Objectives

- Generate and use synthetic customer data.
- Perform basic data preprocessing.
- Train a classification model.
- Evaluate model performance.
- Predict customer churn using new input data.

## 3. Dataset Description

The dataset contains 500 artificially generated customer records.

| Feature | Description |
|---|---|
| age | Customer age |
| monthly_spend | Monthly customer spending |
| support_calls | Number of support calls |
| tenure_months | Customer subscription duration |
| churn | Target variable (0 = No, 1 = Yes) |

## 4. Folder Structure

```text
Customer-Churn-Classification/
├── data/
│   └── customers.csv
├── models/
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Git and GitHub
- Visual Studio Code

## 6. Machine Learning Algorithm

Logistic Regression is used to perform binary classification.

The target variable is:

- 0 – Customer is not likely to churn.
- 1 – Customer is likely to churn.

## 7. Model Evaluation

The model achieved the following results on the test dataset:

- Accuracy: 79%
- Precision (Class 0): 71%
- Precision (Class 1): 85%
- Recall (Class 0): 80%
- Recall (Class 1): 78%

## 8. Installation and Execution

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python src/train.py
```

### Make predictions

```bash
python src/predict.py
```

## 9. Conclusion

This project demonstrates a basic end-to-end machine learning classification workflow using synthetic customer data. It covers data preparation, model training, evaluation, model saving, and prediction.

## 10. Reproducibility

The project uses a fixed random state (42) to make the
train-test split reproducible.

The dataset is divided into:
- 80% training data
- 20% testing data