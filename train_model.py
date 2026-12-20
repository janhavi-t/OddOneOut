
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Generate fictional transaction data for initial training
rng = np.random.default_rng(42)

amounts = rng.lognormal(mean=6, sigma=1, size=2000)
hours = rng.integers(7, 23, size=2000)
location_mismatch = rng.choice(
    [0, 1], size=2000, p=[0.97, 0.03]
)

X = np.column_stack([
    amounts,
    hours,
    location_mismatch
])

# Create the anomaly detection pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("detector", IsolationForest(
        contamination=0.05,
        random_state=42
    ))
])

# Train the model
model.fit(X)

# Save the trained model
joblib.dump(model, "models/anomaly_model.joblib")

print("Model trained and saved successfully!")
print("Training records:", len(X))
