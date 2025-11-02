import pandas as pd
from ml.data import process_data


from ml.model import train_model, inference, compute_model_metrics

from sklearn.model_selection import train_test_split
import joblib

def main():
    # ✅ Load the CLEANED file instead of the raw one
    data = pd.read_csv("data/census_clean.csv")

    # ✅ Just in case — strip any stray spaces
    data.columns = data.columns.str.strip()

    print("Columns:", data.columns.tolist())
    print(f"✅ Loaded data: {data.shape[0]} rows, {data.shape[1]} columns")

    train, test = train_test_split(data, test_size=0.20, random_state=42)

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

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label="salary", training=True
    )

    X_test, y_test, _, _ = process_data(
        test, categorical_features=cat_features, label="salary", training=False, encoder=encoder, lb=lb
    )

    model = train_model(X_train, y_train)

    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)

    print(f"✅ Metrics: precision={precision:.3f}, recall={recall:.3f}, fbeta={fbeta:.3f}")

    joblib.dump(model, "model/trained_model.pkl")
    print("✅ Model saved successfully at model/trained_model.pkl")
