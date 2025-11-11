import os
import joblib
import pandas as pd

MODEL_PATH = "models/medical_cost_model.joblib"

# Example patient profile (edit for demos)
sample_patient = {
    "age": 29,
    "sex": "female",
    "bmi": 26.5,
    "children": 1,
    "smoker": "no",
    "region": "southwest",
}

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first with `python -m src.train_model`."
        )

    model = joblib.load(MODEL_PATH)

    df = pd.DataFrame([sample_patient])
    pred = model.predict(df)[0]

    print("Sample patient input:")
    print(df.to_string(index=False))
    print(f"\nEstimated annual medical cost: ${pred:,.2f}")

if __name__ == "__main__":
    main()
