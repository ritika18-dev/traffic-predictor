"""
app.py
-------
Week 3: Backend API  +  Week 4: data for the map page

Covers the Week 3 roadmap tasks:
  3a. Install Flask (done via pip - see instructions)
  3b. Build a /predict endpoint
  3c. Load saved ML model inside Flask
  3d. (You'll test this with Postman)
  3e. Add a /health check endpoint

Also adds a /locations endpoint for Week 4 (4b): the map page calls this
ONE endpoint and gets back every road's current congestion in one go,
instead of calling /predict separately for each road.

Run:
    pip install -r requirements.txt
    python app.py

Then it runs at: http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import random
from datetime import datetime

app = Flask(__name__)

# CORS lets a webpage (your Week 4 map, opened from a file or a different
# server) make requests to this API. Without this, browsers block the
# request for security reasons (the "CORS error" you'd otherwise see in
# the browser console).
CORS(app)

# ---------------------------------------------------------------
# 3c. Load the saved ML model + location encoder ONCE at startup.
# Loading them here (not inside the route) means every request is fast -
# we don't want to reload the model from disk on every single API call.
# ---------------------------------------------------------------
model = joblib.load("traffic_model.joblib")
location_encoder = joblib.load("location_encoder.joblib")

FEATURES = ["current_speed", "free_flow_speed", "hour", "weekday", "location_encoded"]


# ---------------------------------------------------------------
# 3e. Health check - lets you (or a hosting service like Render) quickly
# verify the server is alive without doing a real prediction.
# ---------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------
# 3b. The main prediction endpoint.
#
# Expects a POST request with JSON body like:
#   {
#     "location": "Mumbai_Andheri",
#     "current_speed": 18,
#     "free_flow_speed": 45
#   }
# Optional: "timestamp": "2026-06-19 18:30:00" (defaults to right now)
#
# Returns:
#   { "location": "Mumbai_Andheri", "congestion": "High" }
# ---------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Basic validation - if something required is missing, say so clearly
    # instead of crashing with a confusing error.
    required = ["location", "current_speed", "free_flow_speed"]
    missing = [field for field in required if field not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    if data["location"] not in location_encoder.classes_:
        return jsonify({
            "error": f"Unknown location '{data['location']}'. "
                     f"Known locations: {list(location_encoder.classes_)}"
        }), 400

    # Use provided timestamp, or default to right now
    if "timestamp" in data:
        ts = pd.to_datetime(data["timestamp"])
    else:
        ts = datetime.now()

    row = pd.DataFrame([{
        "current_speed": data["current_speed"],
        "free_flow_speed": data["free_flow_speed"],
        "hour": ts.hour,
        "weekday": ts.weekday(),
        "location_encoded": location_encoder.transform([data["location"]])[0],
    }])[FEATURES]

    prediction = model.predict(row)[0]

    return jsonify({
        "location": data["location"],
        "congestion": prediction
    })


# ---------------------------------------------------------------
# 4b. Powers the map page: one call returns every road's congestion,
# so the frontend doesn't have to call /predict separately per road.
#
# Each road has known coordinates + a free-flow speed. Since this demo
# isn't wired up to live TomTom calls from the browser (that would mean
# exposing your TomTom API key in public webpage code - not safe), we
# simulate a plausible "current speed" the same way generate_sample_data.py
# did, then run it through your real trained model. Swap in real current
# speeds here later if you want live data instead of simulated.
# ---------------------------------------------------------------
ROAD_LOCATIONS = {
    "Mumbai_Andheri":     {"lat": 19.1136, "lon": 72.8697, "free_flow_speed": 45},
    "Mumbai_Dadar":       {"lat": 19.0186, "lon": 72.8478, "free_flow_speed": 40},
    "Pune_Shivajinagar":  {"lat": 18.5304, "lon": 73.8567, "free_flow_speed": 40},
    "Pune_Hinjewadi":     {"lat": 18.5908, "lon": 73.7397, "free_flow_speed": 55},
}


@app.route("/locations", methods=["GET"])
def locations():
    ts = datetime.now()
    results = []

    for name, info in ROAD_LOCATIONS.items():
        free_flow = info["free_flow_speed"]
        # Random slowdown between 5% and 70% to simulate live traffic
        slowdown = random.uniform(0.05, 0.70)
        current_speed = round(free_flow * (1 - slowdown), 1)

        row = pd.DataFrame([{
            "current_speed": current_speed,
            "free_flow_speed": free_flow,
            "hour": ts.hour,
            "weekday": ts.weekday(),
            "location_encoded": location_encoder.transform([name])[0],
        }])[FEATURES]

        congestion = model.predict(row)[0]

        results.append({
            "location": name,
            "lat": info["lat"],
            "lon": info["lon"],
            "current_speed": current_speed,
            "free_flow_speed": free_flow,
            "congestion": congestion
        })

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True)
