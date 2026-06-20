import requests
import csv
from datetime import datetime

API_KEY = "0U9TMdrNMfmcPBFpWw5bf7GS1Lwq91DC"

# Locations in Mumbai & Pune (latitude, longitude)
locations = [
    {"name": "Mumbai_Andheri", "lat": 19.1136, "lon": 72.8697},
    {"name": "Mumbai_Dadar",   "lat": 19.0178, "lon": 72.8478},
    {"name": "Pune_Shivajinagar", "lat": 18.5308, "lon": 73.8475},
    {"name": "Pune_Hinjewadi", "lat": 18.5912, "lon": 73.7380},
]

results = []

for loc in locations:
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    params = {
        "point": f"{loc['lat']},{loc['lon']}",
        "key": API_KEY
    }
    response = requests.get(url, params=params)
    data = response.json()

    flow = data.get("flowSegmentData", {})
    current_speed = flow.get("currentSpeed", 0)
    free_flow_speed = flow.get("freeFlowSpeed", 1)
    confidence = flow.get("confidence", 0)

    # Label congestion
    ratio = current_speed / free_flow_speed
    if ratio < 0.4:
        congestion = "High"
    elif ratio < 0.7:
        congestion = "Medium"
    else:
        congestion = "Low"

    results.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "location": loc["name"],
        "current_speed": current_speed,
        "free_flow_speed": free_flow_speed,
        "confidence": confidence,
        "congestion": congestion
    })
    print(f"{loc['name']}: {current_speed} km/h → {congestion} congestion")

# Save to CSV
with open("traffic_data.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nData saved to traffic_data.csv!")