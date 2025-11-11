import os
import pandas as pd
import matplotlib.pyplot as plt
from .utils import load_data

RAW_PATH = "data/raw/medical_costs.csv"
PLOTS_DIR = "data/processed/plots"

def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)

def plot_charges_distribution(df: pd.DataFrame):
    ensure_plots_dir()
    plt.figure()
    plt.hist(df["charges"], bins=30)
    plt.title("Distribution of Medical Charges")
    plt.xlabel("Charges")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "charges_distribution.png"))
    plt.close()

def plot_avg_charges_by_smoker(df: pd.DataFrame):
    if "smoker" not in df.columns:
        return
    ensure_plots_dir()
    grouped = df.groupby("smoker")["charges"].mean()
    plt.figure()
    plt.bar(grouped.index.astype(str), grouped.values)
    plt.title("Average Charges by Smoker Status")
    plt.xlabel("Smoker")
    plt.ylabel("Average Charges")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "avg_charges_by_smoker.png"))
    plt.close()

def plot_avg_charges_by_region(df: pd.DataFrame):
    if "region" not in df.columns:
        return
    ensure_plots_dir()
    grouped = df.groupby("region")["charges"].mean()
    plt.figure()
    plt.bar(grouped.index.astype(str), grouped.values)
    plt.title("Average Charges by Region")
    plt.xlabel("Region")
    plt.ylabel("Average Charges")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "avg_charges_by_region.png"))
    plt.close()

def plot_age_vs_charges(df: pd.DataFrame):
    ensure_plots_dir()
    plt.figure()
    plt.scatter(df["age"], df["charges"], s=10)
    plt.title("Age vs Charges")
    plt.xlabel("Age")
    plt.ylabel("Charges")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "age_vs_charges.png"))
    plt.close()

def plot_bmi_vs_charges_by_smoker(df: pd.DataFrame):
    if "smoker" not in df.columns:
        return
    ensure_plots_dir()
    smokers = df[df["smoker"] == "yes"]
    non_smokers = df[df["smoker"] == "no"]

    plt.figure()
    if not smokers.empty:
        plt.scatter(smokers["bmi"], smokers["charges"], s=10, label="Smoker")
    if not non_smokers.empty:
        plt.scatter(non_smokers["bmi"], non_smokers["charges"], s=10, label="Non-smoker")
    plt.title("BMI vs Charges by Smoker Status")
    plt.xlabel("BMI")
    plt.ylabel("Charges")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "bmi_vs_charges_by_smoker.png"))
    plt.close()

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"{RAW_PATH} not found. Add your dataset first.")

    df = load_data(RAW_PATH)

    print("Dataset shape:", df.shape)
    print("\nCharges summary:")
    if "charges" in df.columns:
        print(df["charges"].describe())

    plot_charges_distribution(df)
    plot_avg_charges_by_smoker(df)
    plot_avg_charges_by_region(df)
    plot_age_vs_charges(df)
    plot_bmi_vs_charges_by_smoker(df)

    print(f"✅ EDA plots saved to {PLOTS_DIR}")

if __name__ == "__main__":
    main()
