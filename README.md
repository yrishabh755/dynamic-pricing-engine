# Dynamic Pricing Engine for Ride-Sharing Services

This project implements a machine learning-based dynamic pricing engine that predicts ride fare multipliers based on real-time demand, traffic congestion, time-of-day patterns, and weather conditions.

## Features
- Feature engineering using temporal and congestion signals
- XGBoost regression model for price prediction
- REST API using Flask for real-time inference

## Tech Stack
- Python, Pandas, NumPy
- XGBoost, scikit-learn
- Flask

## How to Run
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/features.py
python src/train.py
python api/app.py
```

## Sample API Request
```json
{
  "trip_count": 150,
  "avg_speed_kmph": 15,
  "weather_severity": 3,
  "hour": 18,
  "day_of_week": 2,
  "is_peak": 1,
  "congestion_index": 10
}
```

## Output
```json
{
  "price_multiplier": 1.78
}
```
