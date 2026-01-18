from src.preprocessing import load_data, preprocess
from src.eda import fraud_distribution
from src.model import train_model
import os

def main():
    print("=== Credit Card Fraud Detection Started ===")

    # Ensure visuals folder exists
    os.makedirs("visuals", exist_ok=True)

    print("Loading dataset...")
    df = load_data("data/transactions.csv")

    print("Preprocessing data...")
    df = preprocess(df)

    print("Performing EDA...")
    fraud_distribution(df)

    print("Training model...")
    train_model(df)

    print("=== Execution Completed Successfully ===")

if __name__ == "__main__":
    main()
