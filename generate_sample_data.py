"""
generate_sample_data.py
------------------------
Why this exists: your real Week 1 CSV only has 4 rows (one snapshot in time).
A machine learning model needs many examples across different hours, days,
and roads to learn what "High/Medium/Low congestion" actually looks like.

This script creates a realistic *synthetic* dataset with the exact same
columns as your real data, so you can build and test the whole Week 2-4
pipeline right now. Once your real collected data grows (see
collect_more_data.py), swap the file name in train_model.py and retrain.

Run:
    pip install pandas numpy
    python generate_sample_data.py

Output: sample_traffic_data.csv
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# Each road has a "free flow speed" — the speed you'd drive at with zero traffic.
LOCATIONS = {
    "Mumbai_Andheri": 45,
    "Mumbai_Dadar": 40,
    "Mumbai_BKC": 50,
    "Pune_Shivajinagar": 40,
    "Pune_Hinjewadi": 55,
    "Pune_Kothrud": 35,
}


def congestion_factor(hour, weekday):
    """Returns 0-1: how much traffic slows things down at this hour.
    0 = free flowing, 1 = total gridlock. Mimics real rush-hour patterns."""
    if weekday < 5:  # Monday-Friday
        if 8 <= hour <= 11 or 17 <= hour <= 21:
            return 0.65  # rush hour
        elif 12 <= hour <= 16:
            return 0.35  # midday
        elif hour >= 22 or hour <= 5:
            return 0.05  # late night
        else:
            return 0.20
    else:  # weekend - generally lighter
        if 11 <= hour <= 20:
            return 0.30
        else:
            return 0.10


def label_congestion(current_speed, free_flow_speed):
    """Classifies congestion by how much current speed has dropped from
    free-flow speed (a ratio), rather than a fixed speed number — this way
    it works fairly across both fast highways and slow city roads."""
    ratio = current_speed / free_flow_speed
    if ratio < 0.5:
        return "High"
    elif ratio < 0.8:
        return "Medium"
    else:
        return "Low"


rows = []
start = datetime(2026, 5, 1)
for day in range(30):           # 30 days of history
    for hour in range(24):      # every hour of the day
        timestamp = start + timedelta(days=day, hours=hour)
        weekday = timestamp.weekday()
        for loc, free_flow in LOCATIONS.items():
            factor = congestion_factor(hour, weekday)
            noise = np.random.normal(0, 0.08)  # real-world randomness
            slowdown = max(0, min(1, factor + noise))
            current_speed = round(free_flow * (1 - slowdown), 1)
            current_speed = max(current_speed, 3)  # never literally zero
            confidence = random.choice([0.7, 0.8, 0.9, 1])
            congestion = label_congestion(current_speed, free_flow)
            rows.append([
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                loc, current_speed, free_flow, confidence, congestion
            ])

df = pd.DataFrame(rows, columns=[
    "timestamp", "location", "current_speed",
    "free_flow_speed", "confidence", "congestion"
])
df.to_csv("sample_traffic_data.csv", index=False)

print(f"Created sample_traffic_data.csv with {len(df)} rows\n")
print("Congestion label balance:")
print(df["congestion"].value_counts())
