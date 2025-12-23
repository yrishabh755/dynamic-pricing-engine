import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    return df

if __name__ == "__main__":
    df = load_data("data/raw/trips.csv")
    df.to_csv("data/processed/cleaned.csv", index=False)
