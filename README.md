# Maharashtra Traffic Predictor

A machine learning project that predicts real-time traffic congestion
(High / Medium / Low) for roads in Mumbai and Pune, served through a
REST API and shown on an interactive map.

## Problem

Drivers don't know how congested a road is until they're already stuck
in it. Most free traffic tools show current speed, but don't classify
how bad it actually is in a simple way.

## Solution

This project collects live traffic data (speed vs free-flow speed) from
the TomTom Traffic API, trains a Random Forest classifier to label
congestion as High, Medium, or Low, and serves predictions through a
Flask API. A Leaflet.js map displays each road color-coded by its
current predicted congestion level.

## Tech stack

- **Data collection:** Python, TomTom Traffic API, `requests`
- **Machine learning:** pandas, scikit-learn (Random Forest), joblib
- **Backend API:** Flask, Flask-CORS
- **Frontend:** HTML, CSS, JavaScript, Leaflet.js
- **Deployment:** Render (free tier)

## How it works

1. `fetch_traffic.py` / `collect_more_data.py` pull live speed data for
   a set of roads and save it to `traffic_data.csv`.
2. `train_model.py` loads that data, labels each row by congestion
   level, trains a Random Forest classifier, and saves it as
   `traffic_model.joblib`.
3. `app.py` loads the trained model and exposes:
   - `GET /health` - simple uptime check
   - `POST /predict` - predict congestion for one road, given its
     current speed and free-flow speed
   - `GET /locations` - predictions for every known road at once,
     used by the map page
4. `index.html` calls `/locations` and plots each road on a map,
   colored red (High), orange (Medium), or green (Low).

## Screenshot

*(Add a screenshot of your map page here once it's running - drag and
drop an image into this README on GitHub, or use
`![map screenshot](screenshot.png)` if you save one in this folder.)*

## How to run it locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Generate practice data, or use your own traffic_data.csv
python generate_sample_data.py

# 3. Train the model
python train_model.py

# 4. Start the API
python app.py

# 5. Open index.html in your browser (just double-click it)
```

The API runs at `http://127.0.0.1:5000` and the map page will fetch
predictions from it automatically.

## Future improvements

- Use real collected data instead of simulated speeds in `/locations`
- Add more roads and cities
- Show historical congestion trends, not just current state
- Replace point markers with actual road-segment polylines
