# Simple Customer Churn Classification

A beginner-friendly binary classification project using synthetic CSV data.

## Goal
Predict whether a customer will leave a service (`churn`):
- `0` = No
- `1` = Yes

## Folder structure
```text
simple_classification_project/
├── data/
│   └── customers.csv
├── models/
│   └── classification_model.joblib   # created after training
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## 1. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

## 2. Install libraries
```powershell
pip install -r requirements.txt
```

## 3. Train the model
Run from the project root folder:
```powershell
python src/train.py
```
The script splits the CSV into training and testing sets, scales the features,
trains Logistic Regression, prints evaluation metrics, and saves the model.

## 4. Make a prediction
```powershell
python src/predict.py
```

## Dataset columns
| Column | Meaning |
|---|---|
| age | Customer age |
| monthly_spend | Monthly amount spent |
| support_calls | Number of support calls |
| tenure_months | How long the customer has been with the service |
| churn | Target class: 0 or 1 |

The dataset is synthetic (artificially generated for practice), not real customer data.
