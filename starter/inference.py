import pandas as pd
import joblib
from ml.data import process_data
from ml.model import inference

# Load the trained model and encoders
model = joblib.load("model/trained_model.pkl")
encoder = joblib.load("model/encoder.pkl")
lb = joblib.load("model/lb.pkl")

# Define categorical features (same as in train_model.py)
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Example input (single row)
sample = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

data = pd.DataFrame([sample])

# Process the data (use existing encoders)
X, _, _, _ = process_data(
    data,
    categorical_features=cat_features,
    label=None,
    training=False,
    encoder=encoder,
    lb=lb,
)

# Run inference
pred = inference(model, X)

# Decode prediction
prediction_label = lb.inverse_transform(pred)[0]

print(f"✅ Prediction result: {prediction_label}")
