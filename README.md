# Medical Cost Estimator (Random Forest + EDA)

This project predicts **annual medical insurance costs** using a **RandomForestRegressor**.

It demonstrates:
- Data cleaning & preprocessing
- Exploratory Data Analysis (EDA) with clear visualizations
- Feature engineering for insurance pricing
- Model training & evaluation with MAE, RMSE, R²
- Saving artifacts (model + metrics) for reuse


## Expected Dataset

Place a CSV file at:

`data/raw/medical_costs.csv`

Suggested columns:
- `age` (numeric)
- `sex` (categorical)
- `bmi` (numeric)
- `children` (numeric)
- `smoker` (categorical: yes/no)
- `region` (categorical)
- `charges` (numeric target)

## Project Structure

```text
medical-cost-estimator-ml/
├─ data/
│  ├─ raw/                    # medical_costs.csv goes here
│  ├─ processed/
│  │  ├─ plots/               # EDA charts saved here
│  │  └─ .gitkeep
├─ models/
│  └─ medical_cost_model.joblib
├─ reports/
│  └─ metrics.json
├─ src/
│  ├─ utils.py
│  ├─ eda.py
│  ├─ train_model.py
│  └─ predict_single.py
├─ requirements.txt
└─ README.md
```

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Add your dataset:

```text
data/raw/medical_costs.csv
```

3. Run EDA:

```bash
python -m src.eda
```

4. Train the model:

```bash
python -m src.train_model
```

5. Run a sample prediction:

```bash
python -m src.predict_single
```

Artifacts generated:
- `data/processed/medical_costs_clean.csv`
- `data/processed/plots/*.png`
- `models/medical_cost_model.joblib`
- `reports/metrics.json`
