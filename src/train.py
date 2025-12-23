import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

df = pd.read_csv("data/processed/features.csv")

X = df[[
    "trip_count", "avg_speed_kmph", "weather_severity",
    "hour", "day_of_week", "is_peak", "congestion_index"
]]
y = df["price_multiplier"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    objective="reg:squarederror"
)

model.fit(X_train, y_train)

rmse = mean_squared_error(y_test, model.predict(X_test), squared=False)
print(f"RMSE: {rmse:.4f}")

joblib.dump(model, "models/xgboost_model.pkl")
