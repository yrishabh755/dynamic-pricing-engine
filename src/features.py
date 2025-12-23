import pandas as pd

def create_features(df):
    df["hour"] = df["pickup_datetime"].dt.hour
    df["day_of_week"] = df["pickup_datetime"].dt.dayofweek

    df["is_peak"] = df["hour"].apply(
        lambda x: 1 if (7 <= x <= 10) or (17 <= x <= 20) else 0
    )

    df["congestion_index"] = df["trip_count"] / df["avg_speed_kmph"]

    df["demand_score"] = (
        0.5 * df["trip_count"] +
        0.3 * df["is_peak"] +
        0.2 * df["weather_severity"]
    )

    return df

if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned.csv", parse_dates=["pickup_datetime"])
    df = create_features(df)

    df["price_multiplier"] = 1 + (df["demand_score"] / df["demand_score"].max())

    df.to_csv("data/processed/features.csv", index=False)
