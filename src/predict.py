from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "classification_model.joblib"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")

    model = joblib.load(MODEL_PATH)
    # Example customer: age, monthly_spend, support_calls, tenure_months
    customer = pd.DataFrame([{
        "age": 30,
        "monthly_spend": 180,
        "support_calls": 4,
        "tenure_months": 8
    }])

    prediction = int(model.predict(customer)[0])
    probability = float(model.predict_proba(customer)[0][1])
    label = "Likely to churn" if prediction == 1 else "Not likely to churn"
    print(f"Prediction: {label}")
    print(f"Churn probability: {probability:.1%}")

if __name__ == "__main__":
    main()
