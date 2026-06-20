"""
train_model.py
----------------
Week 2: ML Model

Covers all of the Week 2 roadmap tasks:
  2b. Load & explore the CSV
  2c. Create the congestion target label
  2d. Train a Random Forest classifier
  2e. Evaluate it and save it for later use in Week 3's Flask API

Run:
    pip install pandas scikit-learn matplotlib joblib
    python train_model.py

Outputs:
    speed_distribution.png   - a chart of how speeds are spread out
    confusion_matrix.png     - shows where the model gets confused
    traffic_model.joblib     - the trained model (used by Flask in Week 3)
    location_encoder.joblib  - needed to convert location names <-> numbers
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
import joblib

# Change this to "traffic_data.csv" (your real file) once you've collected
# enough rows with collect_more_data.py - everything else stays the same.
DATA_FILE = "sample_traffic_data.csv"

# ---------------------------------------------------------------
# 2b. Load & explore the data
# ---------------------------------------------------------------
df = pd.read_csv(DATA_FILE)

print("Shape (rows, columns):", df.shape)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nFirst 5 rows:\n", df.head())

plt.figure(figsize=(7, 4))
df["current_speed"].hist(bins=30, color="#3C3489")
plt.title("Distribution of current_speed")
plt.xlabel("Speed (km/h)")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig("speed_distribution.png")
plt.close()
print("\nSaved speed_distribution.png")

# ---------------------------------------------------------------
# 2c. Create the target label
# ---------------------------------------------------------------
# We label by RATIO of current speed to free-flow speed rather than a fixed
# number, so it's fair across both a fast highway and a slow city street.
def label_congestion(row):
    ratio = row["current_speed"] / row["free_flow_speed"]
    if ratio < 0.5:
        return "High"
    elif ratio < 0.8:
        return "Medium"
    else:
        return "Low"

df["congestion"] = df.apply(label_congestion, axis=1)
print("\nLabel counts:\n", df["congestion"].value_counts())

# Pull useful features out of the timestamp - a model can't use raw text dates
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.weekday  # 0=Monday ... 6=Sunday

# Turn location names into numbers the model can work with
location_encoder = LabelEncoder()
df["location_encoded"] = location_encoder.fit_transform(df["location"])
joblib.dump(location_encoder, "location_encoder.joblib")

# ---------------------------------------------------------------
# 2d. Train a Random Forest classifier
# ---------------------------------------------------------------
FEATURES = ["current_speed", "free_flow_speed", "hour", "weekday", "location_encoded"]
X = df[FEATURES]
y = df["congestion"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------------
# 2e. Evaluate & save the model
# ---------------------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap="Greens")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()
print("Saved confusion_matrix.png")

joblib.dump(model, "traffic_model.joblib")
print("\nSaved traffic_model.joblib - this is what Week 3's Flask API will load")

# Which features mattered most? Useful to know / mention in your README.
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature importance:\n", importances)
